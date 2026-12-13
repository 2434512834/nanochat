"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --core-metric-every=-1 --total-batch-size=512 --num-iterations=20
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import time
import math
import argparse
from dataclasses import asdict
from contextlib import contextmanager, nullcontext
from functools import partial

import wandb
import torch
import torch.distributed as dist
from torch._dynamo.callback import on_compile_end, on_compile_start

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.dataloader import (
    DEFAULT_DATA_SHUFFLE_SEED,
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.dataset import add_dataset_path_argument
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import (
    load_checkpoint_with_tokenizer,
    load_optimizer_checkpoint,
    model_config_from_checkpoint,
    save_checkpoint,
    tokenizer_sha256,
)
from nanochat.loss_eval import evaluate_bpb
from nanochat.training_stats import CompileTimer, TrainingStepWindow
from nanochat.engine import Engine
from nanochat.flash_attention import add_attention_backend_argument
from scripts.base_eval import evaluate_core
print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
GQA_KV_HEADS = {"gqa-2": 2, "gqa-4": 4}
DEFAULT_TRAIN_ATTENTION = "gqa-2"
parser = argparse.ArgumentParser(description="Pretrain base model")
add_dataset_path_argument(parser)
add_attention_backend_argument(parser)
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--timing-warmup-steps", type=int, default=11, help="training steps excluded from timing after each launch or resume")
parser.add_argument("--profile-compile", action="store_true", help="log PyTorch compilation and CUDA graph capture time by phase")
parser.add_argument("--data-shuffle-seed", type=int, default=None, help="Base train data shuffle seed (default: 42 for new runs; checkpoint value on resume)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
# Model architecture
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--attention", choices=("mha", *GQA_KV_HEADS), help=f"attention type (default: {DEFAULT_TRAIN_ATTENTION} for new runs, checkpoint architecture on resume)")
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers: L=full, S=half context (e.g. 'SSL')")
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
args = parser.parse_args()
if args.timing_warmup_steps < 0:
    parser.error("--timing-warmup-steps must be nonnegative")
# -----------------------------------------------------------------------------
# Compute init

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = partial(torch.cuda.synchronize, device) if device_type == "cuda" else lambda: None
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

resuming = args.resume_from_step != -1
timing_mode = "resume" if resuming else "fresh"
distributed = is_ddp_initialized() and ddp_world_size > 1
phase_seconds = {}


@contextmanager
def measure_phase(name):
    synchronize()
    started = time.perf_counter()
    yield
    synchronize()
    elapsed = time.perf_counter() - started
    phase_seconds[name] = phase_seconds.get(name, 0.0) + elapsed


def max_across_ranks(values):
    if not distributed:
        return values
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


def report_timings(step, phases):
    timings = dict(zip(phases, max_across_ranks(list(phases.values()))))
    details = " | ".join(f"{name}: {seconds:.3f}s" for name, seconds in timings.items())
    print0(f"Timing ({timing_mode}, step {step}): {details}")
    metrics = {f"timing/{timing_mode}/{name}_s": seconds for name, seconds in timings.items()}
    wandb_run.log({"step": step, **metrics})


# PyTorch invokes these callbacks for the outermost compiler or graph capture event.
compile_timer = CompileTimer()
on_compile_start(compile_timer.start)
on_compile_end(compile_timer.stop)


# -----------------------------------------------------------------------------
# Resolve the tokenizer before constructing the model or restoring training state.
base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    with measure_phase("checkpoint_load"):
        model_data, _, meta_data, tokenizer = load_checkpoint_with_tokenizer(
            checkpoint_dir, args.resume_from_step, device,
        )
    tokenizer_verified = meta_data["tokenizer_verified"]
else:
    tokenizer = get_tokenizer()
    tokenizer_verified = True
    fingerprint = tokenizer_sha256(tokenizer)
    if distributed:
        fingerprints = [None] * ddp_world_size
        dist.all_gather_object(fingerprints, fingerprint)
        if len(set(fingerprints)) != 1:
            raise ValueError("Training ranks loaded different tokenizers.")

# Keep the data permutation independent from the model's global RNG state.
# A checkpoint must provide the seed for every rank so the same data stream can be replayed.
saved_shuffle_states = None
if resuming:
    saved_data = meta_data.get("dataloader")
    saved_shuffle_states = saved_data.get("states") if isinstance(saved_data, dict) else None
    if not isinstance(saved_shuffle_states, list) or len(saved_shuffle_states) != ddp_world_size:
        raise ValueError("Checkpoint is missing the per-rank shuffled dataloader states for this world_size.")
    saved_seeds = set()
    for rank, state in enumerate(saved_shuffle_states):
        config = state.get("config") if isinstance(state, dict) else None
        if not isinstance(state, dict) or state.get("version") != 2 or not isinstance(config, dict):
            raise ValueError(f"Checkpoint has no supported shuffled dataloader state for rank {rank}.")
        seed = config.get("shuffle_seed")
        if type(seed) is not int:
            raise ValueError(f"Checkpoint has no data shuffle seed for rank {rank}.")
        saved_seeds.add(seed)
    if len(saved_seeds) != 1:
        raise ValueError("Checkpoint ranks disagree on the data shuffle seed.")
    saved_seed = saved_seeds.pop()
    if args.data_shuffle_seed is not None and args.data_shuffle_seed != saved_seed:
        parser.error(f"--data-shuffle-seed={args.data_shuffle_seed} conflicts with checkpoint seed {saved_seed}.")
    args.data_shuffle_seed = saved_seed
else:
    args.data_shuffle_seed = DEFAULT_DATA_SHUFFLE_SEED if args.data_shuffle_seed is None else args.data_shuffle_seed

token_bytes = get_token_bytes(device=device, tokenizer=tokenizer)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model

def build_model_meta(depth, attention):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    num_kv_heads = GQA_KV_HEADS.get(attention, num_heads)
    if not 0 < num_kv_heads <= num_heads or num_heads % num_kv_heads != 0:
        parser.error(
            f"--attention={attention} uses {num_kv_heads} KV heads, which must divide {num_heads} query heads. "
            "Select --attention=mha or adjust --depth, --aspect-ratio, or --head-dim."
        )
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_kv_heads, n_embd=model_dim,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta

if resuming:
    model_config = model_config_from_checkpoint(meta_data)
    if args.attention is not None:
        requested_kv_heads = GQA_KV_HEADS.get(args.attention, model_config.n_head)
        if requested_kv_heads != model_config.n_kv_head:
            parser.error(
                f"--attention={args.attention} conflicts with the checkpoint's {model_config.n_kv_head} KV heads. "
                "Omit --attention to resume with the saved architecture."
            )
    # Use the restored architecture for data shapes and the d12 reference model.
    saved_user_config = meta_data.get("user_config", {})
    args.aspect_ratio = saved_user_config.get("aspect_ratio", args.aspect_ratio)
    args.depth = model_config.n_layer
    args.head_dim = model_config.n_embd // model_config.n_head
    args.max_seq_len = model_config.sequence_len
    args.window_pattern = model_config.window_pattern
    if args.attention is None:
        args.attention = saved_user_config.get("attention")
    with measure_phase("model_init"), torch.device("meta"):
        model = GPT(model_config)
    with measure_phase("checkpoint_load"):
        model.load_state_dict(model_data, strict=True, assign=True)
        del model_data
    with measure_phase("model_init"):
        model.init_rotary_embeddings()
else:
    args.attention = args.attention or DEFAULT_TRAIN_ATTENTION
    with measure_phase("model_init"):
        model = build_model_meta(args.depth, args.attention)
        model.to_empty(device=device)
        model.init_weights()

backend = model.configure_attention_backend(device, args.attention_backend)
print0(f"Attention backend: {backend}")
if backend == "sdpa" and device.type == "cuda" and "S" in model.config.window_pattern.upper():
    print0("SDPA uses an explicit mask for sliding-window attention, which may reduce training throughput.")

model_config_kwargs = asdict(model.config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
user_config = vars(args).copy()  # for logging
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat", name=args.run, config=user_config)

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """
    import torch.nn as nn

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
model = torch.compile(model, dynamic=False) # the inputs to model will never change shape so dynamic=False is safe

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the optimal training horizon in tokens
# The compute-optimal models satisfy the Tokens:Params ratio of --target-param-data-ratio (derived experimentally via scaling laws analysis).
# We've already initialized the model so we have Params. Optimal Tokens is now simply target-param-data-ratio * Params
def get_scaling_params(m):
    # As for which params to use exactly, transformer matrices + lm_head gives cleanest scaling laws (see dev/LOG.md Jan 27, 2026)
    params_counts = m.num_scaling_params()
    scaling_params = params_counts['transformer_matrices'] + params_counts['lm_head']
    return scaling_params
num_scaling_params = get_scaling_params(model)
target_tokens = int(args.target_param_data_ratio * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12, this is where a lot of hyperparameters are tuned and then transfered to higher depths (muP style)
d12_ref = build_model_meta(12, "mha") # creates the model on meta device
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref) # compute-optimal d12 training horizon in tokens (measured empirically)
B_REF = 2**19 # optimal batch size at d12 ~= 524,288 tokens (measured empirically)

# 2) Now that we have the token horizon, we can calculate the optimal batch size
# We follow the Power Lines paper (Bopt ∝ D^0.383), ref: https://arxiv.org/abs/2505.13738
# The optimal batch size grows as approximately D^0.383, so e.g. if D doubles from d12 to d24, B should grow by 2^0.383 ≈ 1.3x.
total_batch_size = args.total_batch_size # user-provided override is possible
if total_batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size)) # clamp to nearest power of 2 for efficiency
    print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

# 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF # B/B_ref
if batch_ratio != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
    batch_lr_scale = batch_ratio ** 0.5 # η ∝ √(B/B_ref)
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

# 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
# We adopt the T_epoch framework from https://arxiv.org/abs/2405.13698
# Central idea of the paper is that T_epoch = B/(η·λ·D) should remain constant.
# Above, we used learning rate scaling η ∝ √(B/B_ref). So it's a matter of ~10 lines of math to derive that to keep T_epoch constant, we need:
# λ = λ_ref · √(B/B_ref) · (D_ref/D)
# Note that these papers study AdamW, *not* Muon. We are blindly following AdamW theory for scaling hoping it ~works for Muon too.
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
if weight_decay_scaled != args.weight_decay:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    # Muon hyperparameters
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)

if resuming:
    with measure_phase("optimizer_restore"):
        optimizer_data = load_optimizer_checkpoint(meta_data["checkpoint_dir"], meta_data["step"], device, ddp_rank)
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
dataloader_resume_state_dict = None
if resuming:
    if meta_data["total_batch_size"] != total_batch_size:
        raise ValueError("Cannot restore the training data order with a different total_batch_size.")
    dataloader_resume_state_dict = saved_shuffle_states[ddp_rank]
with measure_phase("data_init"):
    train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device,
        resume_state_dict=dataloader_resume_state_dict, data_dir=args.dataset_path,
        shuffle_seed=args.data_shuffle_seed,
    )
    x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data
    if distributed:
        manifest_signatures = [None] * ddp_world_size
        loader_config = dataloader_state_dict["config"]
        data_identity = (loader_config["dataset_signature"], loader_config["manifest_signature"])
        dist.all_gather_object(manifest_signatures, data_identity)
        if len(set(manifest_signatures)) != 1:
            raise ValueError("Training ranks have different datasets or data manifests.")
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device,
    data_dir=args.dataset_path,
)

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: either it is given, or from target flops, or from target data:param ratio (in that order)
assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    # Override num_iterations to a specific value if given
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    # Calculate the number of iterations from the target flops (used in scaling laws analysis, e.g. runs/scaling_laws.sh)
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    # Calculate the number of iterations from the target param data ratio (the most common use case)
    num_iterations = target_tokens // total_batch_size
    print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
else:
    raise ValueError("No training horizon specified")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

# Learning rate schedule (linear warmup, constant, linear warmdown)
def get_lr_multiplier(it):
    warmup_iters = args.warmup_steps
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
def get_muon_momentum(it):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
def get_weight_decay(it):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Training loop

# Loop state (variables updated by the training loop)
if not resuming:
    step = 0
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # cumulative measured training time across launches
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

first_step = step
first_timing_report = first_step + args.timing_warmup_steps + 1
training_window = TrainingStepWindow(args.timing_warmup_steps)
steady_steps = 0
steady_seconds = 0.0
report_timings(step, phase_seconds)

# Go!
while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    save_now = step != args.resume_from_step and (
        last_step or (step > 0 and args.save_every > 0 and step % args.save_every == 0)
    )
    eval_now = args.eval_every > 0 and (last_step or step % args.eval_every == 0)
    flops_so_far = num_flops_per_token * total_batch_size * step

    # Reduce timings at reporting and checkpoint boundaries, outside the training step.
    if step == first_timing_report or step % 100 == 0 or eval_now or save_now:
        window_steps, window_seconds = training_window.summarize(max_across_ranks)
        if window_steps:
            total_training_time += window_seconds
            steady_steps += window_steps
            steady_seconds += window_seconds
            throughput = window_steps * total_batch_size / window_seconds
            print0(f"Step {step:05d} | Steady-state throughput: {throughput:,.0f} tok/s | steps: {window_steps}")
            wandb_run.log({
                "step": step,
                "train/steady_tok_per_sec": throughput,
                "train/steady_window_steps": window_steps,
            })

    # once in a while: evaluate the val bpb (all ranks participate)
    if eval_now:
        first_validation = "first_validation" not in phase_seconds
        compile_before_validation = compile_timer.seconds
        with measure_phase("first_validation") if first_validation else nullcontext():
            model.eval()
            val_loader = build_val_loader()
            eval_steps = args.eval_tokens // world_tokens_per_fwdbwd
            with disable_fp8(model):
                val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
            model.train()
        if first_validation:
            timings = {"first_validation": phase_seconds["first_validation"]}
            if args.profile_compile:
                timings["first_validation_compile"] = compile_timer.seconds - compile_before_validation
            report_timings(step, timings)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })

    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        model.eval()
        with disable_fp8(orig_model):
            results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "core_metric": results["core_metric"],
            "centered_results": results["centered_results"],
        })
        model.train()

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and master_process and (last_step or (step > 0 and step % args.sample_every == 0)):
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend=tokenizer.get_bos_token_id())
            with disable_fp8(orig_model):
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            print0(tokenizer.decode(sample[0]))
        model.train()

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    if save_now:
        # x and y are already prefetched. Each rank saves the state that replays its current batch.
        if ddp_world_size > 1:
            dataloader_states = [None] * ddp_world_size if master_process else None
            dist.gather_object(dataloader_state_dict, dataloader_states, dst=0)
        else:
            dataloader_states = [dataloader_state_dict]
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            optimizer.state_dict(), # optimizer state
            { # metadata saved as json
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": model_config_kwargs,
                "user_config": user_config, # inputs to the training script
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader": {
                    "states": dataloader_states,
                },
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                },
            },
            rank=ddp_rank,
            tokenizer=tokenizer,
            tokenizer_verified=tokenizer_verified,
        )

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    first_step_of_run = step == first_step
    synchronize()
    compile_before_step = compile_timer.seconds
    t0 = time.perf_counter()
    for micro_step in range(grad_accum_steps):
        loss = model(x, y)
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
    # step the optimizer
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        scaler.unscale_(optimizer)
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
    synchronize()
    dt = time.perf_counter() - t0
    step_compile_seconds = compile_timer.seconds - compile_before_step
    training_window.record_step(dt, compiled=step_compile_seconds > 0)
    if first_step_of_run:
        timings = {"first_train_step": dt}
        if args.profile_compile:
            timings["first_train_step_compile"] = step_compile_seconds
        report_timings(step, timings)
    # -------------------------------------------------------------------------

    # logging (CPU action only)
    ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * step / num_iterations
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if steady_steps:
        remaining_steps = num_iterations - step - 1
        eta_seconds = remaining_steps * steady_seconds / steady_steps
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    read_epoch = dataloader_state_dict["epoch"] # last refilled document, not every document in the packed batch
    read_position = f"{read_epoch} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | read epoch: {read_position} | total time: {total_training_time/60:.2f}m{eta_str}")
    if step % 100 == 0:
        log_data = {
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/read_epoch": read_epoch,
        }
        wandb_run.log(log_data)

    # state update
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

# print a few more stats
summary = {"step": step, "total_training_time": total_training_time}
if steady_steps:
    throughput = steady_steps * total_batch_size / steady_seconds
    print0(f"Run steady-state throughput: {throughput:,.0f} tok/s | steps: {steady_steps}")
    summary["train/run_steady_tok_per_sec"] = throughput
    summary["train/run_steady_steps"] = steady_steps
else:
    print0(f"Run steady-state throughput: insufficient samples ({args.timing_warmup_steps} warmup steps)")
if args.profile_compile:
    report_timings(step, {"compile_total": compile_timer.seconds})
if device_type == "cuda":
    allocated, reserved = max_across_ranks([
        torch.cuda.max_memory_allocated(device),
        torch.cuda.max_memory_reserved(device),
    ])
    mib = 1024 ** 2
    print0(f"Peak CUDA memory | allocated: {allocated / mib:.2f}MiB | reserved: {reserved / mib:.2f}MiB")
    summary["memory/peak_allocated_mib"] = allocated / mib
    summary["memory/peak_reserved_mib"] = reserved / mib
print0(f"Cumulative measured training time: {total_training_time/60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
wandb_run.log(summary)

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
