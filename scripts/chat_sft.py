"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.chat_sft

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --device-batch-size=16
"""

import gc
import argparse
import math
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
from collections import Counter
from bisect import bisect_right
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
import wandb
import torch
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import load_model, load_optimizer_checkpoint, save_checkpoint, tokenizer_sha256
from nanochat.loss_eval import evaluate_sft_metrics
from nanochat.run_identity import RunRecorder, local_device_topology
import torch.distributed as dist
from nanochat.flash_attention import ATTENTION_BACKENDS, BACKEND_ENV, add_attention_backend_argument
from nanochat.training_config import accumulation_plan, validate_distributed_launch, validate_sft_context_length
from nanochat.engine import Engine
from nanochat.context_policy import resolve_context_policy
from scripts.chat_eval import run_chat_eval

from tasks.common import TaskMixture
from tasks.gsm8k import GSM8K
from tasks.lccc import LCCC
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk
from scripts.chat_sft_core import (
    ConversationPacker, OversizedConversationError, capture_training_rng,
    effective_token_scale, lr_multiplier, record_sft_event, resolve_sft_value, restore_training_rng,
    supervision_labels, validate_resume_metadata,
)
from scripts.chat_sft_offline import require_sft_offline_resources

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
add_attention_backend_argument(parser)
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
parser.add_argument("--resume-step", type=int, default=None, help="resume an SFT checkpoint at this committed step")
parser.add_argument("--save-every", type=int, default=0, help="save a resumable SFT checkpoint every N updates (0=end only)")
parser.add_argument("--load-optimizer", type=int, choices=(0, 1), default=1, help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)")
# Training horizon
parser.add_argument("--num-iterations", type=int, default=-1, help="number of optimization steps (-1 = full epoch)")
parser.add_argument("--max-fp16-retries", type=int, default=3, help="maximum whole-window retries after FP16 overflow")
parser.add_argument("--max-empty-windows-per-update", type=int, default=64,
                    help="maximum consecutive globally empty candidate windows")
parser.add_argument("--isolate-conversations", type=int, choices=(0, 1), default=0,
                    help="isolate packed conversations in attention and smear (1=yes)")
parser.add_argument("--reset-conversation-positions", type=int, choices=(0, 1), default=0,
                    help="reset packed conversation RoPE positions (requires --isolate-conversations=1)")
# Batch sizes (default: inherit from pretrained checkpoint)
parser.add_argument("--max-seq-len", type=int, default=None, help="max context length (default: inherit from pretrain)")
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain)")
parser.add_argument("--total-batch-size", type=int, default=None, help="total batch size in tokens (default: inherit from pretrain)")
# Optimization (default: inherit from pretrained checkpoint)
parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)")
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
# Evaluation
parser.add_argument("--eval-every", type=int, default=200, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=40*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--sft-test-tokens", type=int, default=0, help="evaluate final assistant BPB on local LCCC test tokens (0 = disable)")
parser.add_argument("--chatcore-every", type=int, default=200, help="evaluate ChatCORE metric every N steps (-1 = disable)")
parser.add_argument("--chatcore-max-cat", type=int, default=-1, help="max problems per categorical task for ChatCORE")
parser.add_argument("--chatcore-max-sample", type=int, default=24, help="max problems per generative task for ChatCORE")
# Data mixture
parser.add_argument("--sft-dataset-path", help="Use local LCCC Parquet train/ and val/ shards with a turns column")
parser.add_argument("--reject-cross-split-duplicates", action="store_true",
                    help="require a local converted manifest and reject normalized exact duplicates across splits")
parser.add_argument("--mmlu-epochs", type=int, default=3, help="number of epochs of MMLU in training mixture (teaches Multiple Choice)")
parser.add_argument("--gsm8k-epochs", type=int, default=4, help="number of epochs of GSM8K in training mixture (teaches Math and Tool Use)")
parser.add_argument("--sft-shuffle-seed", type=int, default=42, help="seed for reproducible fixed-step SFT epoch permutations")
parser.add_argument("--sft-packing-policy", choices=("best_fit", "epoch_first"), default=None,
                    help="packing policy (new fixed-step runs default to epoch_first)")
parser.add_argument("--max-sft-chars", type=int, default=100000, help="reject a conversation above this many source characters before tokenization")
args = parser.parse_args()
if args.sft_test_tokens < 0 or (args.sft_test_tokens and not args.sft_dataset_path):
    parser.error("--sft-test-tokens requires --sft-dataset-path and a nonnegative token count")
if args.num_iterations == 0 or args.num_iterations < -1 or args.max_fp16_retries < 0:
    parser.error("--num-iterations must be -1 or positive, and --max-fp16-retries must be nonnegative")
if args.max_empty_windows_per_update < 1:
    parser.error("--max-empty-windows-per-update must be positive")
if args.save_every < 0 or (args.resume_step is not None and (args.resume_step < 0 or args.model_step is not None)):
    parser.error("--save-every must be nonnegative; --resume-step requires a nonnegative step and no --model-step")
if not 0 <= args.warmup_ratio <= 1 or not 0 <= args.warmdown_ratio <= 1 or args.warmup_ratio + args.warmdown_ratio > 1:
    parser.error("SFT warmup/warmdown ratios must be nonnegative and sum to at most one")
if args.init_lr_frac < 0 or args.final_lr_frac < 0:
    parser.error("SFT learning-rate fractions must be nonnegative")
if args.mmlu_epochs < 0 or args.gsm8k_epochs < 0:
    parser.error("SFT task repeat counts must be nonnegative")
if args.max_sft_chars < 1:
    parser.error("--max-sft-chars must be positive")
if args.reject_cross_split_duplicates and not args.sft_dataset_path:
    parser.error("--reject-cross-split-duplicates requires --sft-dataset-path")
if args.reset_conversation_positions and not args.isolate_conversations:
    parser.error("--reset-conversation-positions=1 requires --isolate-conversations=1")
if args.model_step is not None and args.model_step < 0:
    parser.error("--model-step must be nonnegative")
for option in ("max_seq_len", "device_batch_size", "total_batch_size"):
    value = getattr(args, option)
    if value is not None and value <= 0:
        parser.error(f"--{option.replace('_', '-')} must be positive")
for option in ("embedding_lr", "unembedding_lr", "matrix_lr"):
    value = getattr(args, option)
    if value is not None and (not math.isfinite(value) or value < 0):
        parser.error(f"--{option.replace('_', '-')} must be nonnegative and finite")
if args.eval_tokens <= 0:
    parser.error("--eval-tokens must be positive")
for option in ("warmup_ratio", "warmdown_ratio", "init_lr_frac", "final_lr_frac"):
    if not math.isfinite(getattr(args, option)):
        parser.error(f"--{option.replace('_', '-')} must be finite")
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# Compute init
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
if device_type not in ("cuda", "cpu", "mps"):
    parser.error("--device-type must be cuda, cpu, or mps")
try:
    validate_distributed_launch(os.environ, device_type)
except ValueError as error:
    parser.error(str(error))
requested_backend = args.attention_backend or os.environ.get(BACKEND_ENV, "auto")
if requested_backend not in ATTENTION_BACKENDS:
    parser.error(f"attention backend must be one of {', '.join(ATTENTION_BACKENDS)}")
if requested_backend not in ("auto", "sdpa") and device_type != "cuda":
    parser.error(f"attention backend {requested_backend} requires CUDA")
if requested_backend in ("fa2", "fa2-torch", "fa3") and COMPUTE_DTYPE not in (torch.bfloat16, torch.float16):
    parser.error(f"attention backend {requested_backend} requires BF16 or FP16 compute dtype")
if requested_backend == "fa3" and COMPUTE_DTYPE != torch.bfloat16:
    parser.error("attention backend fa3 requires BF16 compute dtype")
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
offline_base_dir = os.environ.get("NANOCHAT_BASE_DIR") or str(Path.home() / ".cache" / "nanochat")
require_sft_offline_resources(
    rank=ddp_rank, world_size=ddp_world_size, ddp=ddp,
    base_dir=offline_base_dir,
    source="sft" if args.resume_step is not None else "base",
    model_tag=args.model_tag,
    step=args.resume_step if args.resume_step is not None else args.model_step,
    load_optimizer=bool(args.load_optimizer),
    dataset_path=args.sft_dataset_path,
    need_test_split=bool(args.sft_test_tokens),
    mmlu_epochs=args.mmlu_epochs,
    gsm8k_epochs=args.gsm8k_epochs,
    chatcore_enabled=args.chatcore_every > 0,
    attention_backend=requested_backend,
)
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-sft", name=args.run, config=user_config)

# Load the model and tokenizer
resuming = args.resume_step is not None
model, tokenizer, meta = load_model(
    "sft" if resuming else "base", device, phase="train", model_tag=args.model_tag,
    step=args.resume_step if resuming else args.model_step,
    attention_backend=args.attention_backend,
)
model.context_policy = resolve_context_policy(model.config)

# Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value = override)
pretrain_user_config = meta.get("user_config", {})
pretrain_total_batch_size = meta.get("training_schedule", {}).get(
    "total_batch_size", meta.get("total_batch_size", pretrain_user_config.get("total_batch_size")),
)
saved_sft_state = meta.get("sft_resume") if resuming else None
if resuming and (not isinstance(saved_sft_state, dict) or
                 not isinstance(saved_sft_state.get("config"), dict)):
    raise ValueError("SFT checkpoint is missing effective resume configuration")
saved_sft_config = saved_sft_state["config"] if resuming else {}
if resuming:
    saved_sft_config.setdefault("sft_packing_policy", "best_fit")
    saved_sft_config.setdefault("max_empty_windows_per_update", 64)
if args.sft_packing_policy is None:
    args.sft_packing_policy = (
        saved_sft_config.get("sft_packing_policy", "best_fit") if resuming
        else "epoch_first" if args.num_iterations > 0 else "best_fit"
    )
if resuming:
    # Checkpoints created before this optional leakage gate used False.
    saved_sft_config.setdefault("reject_cross_split_duplicates", False)
for name, fallback, source in [
    ("max_seq_len",       2048,  {"max_seq_len": meta.get("model_config", {}).get("sequence_len")}),
    ("device_batch_size", 32,    pretrain_user_config),
    ("total_batch_size",  524288, {"total_batch_size": pretrain_total_batch_size}),
    ("embedding_lr",      0.3,   pretrain_user_config),
    ("unembedding_lr",    0.004, pretrain_user_config),
    ("matrix_lr",         0.02,  pretrain_user_config),
]:
    arg_val = getattr(args, name)
    pretrain_val = (saved_sft_config if resuming else source).get(name)
    if arg_val is None:
        resolved = resolve_sft_value(
            arg_val, fallback, source.get(name),
            saved_sft_config if resuming else None, name,
        )
        setattr(args, name, resolved)
        print0(f"Inherited {name}={resolved} from pretrained checkpoint")
    elif pretrain_val is not None and arg_val != pretrain_val:
        print0(f"NOTE: --{name.replace('_', '-')}={arg_val} overrides pretrained value of {pretrain_val}")
    else:
        print0(f"Using {name}={arg_val}")

try:
    validate_sft_context_length(args.max_seq_len, model.config.sequence_len)
except ValueError as error:
    parser.error(str(error))
for option in ("max_seq_len", "device_batch_size", "total_batch_size"):
    if getattr(args, option) <= 0:
        parser.error(f"effective --{option.replace('_', '-')} must be positive")
for option in ("embedding_lr", "unembedding_lr", "matrix_lr"):
    value = getattr(args, option)
    if not math.isfinite(value) or value < 0:
        parser.error(f"effective --{option.replace('_', '-')} must be nonnegative and finite")
try:
    tokens_per_fwdbwd, world_tokens_per_fwdbwd, grad_accum_steps = accumulation_plan(
        args.total_batch_size, args.device_batch_size, args.max_seq_len, ddp_world_size,
    )
except ValueError as error:
    parser.error(str(error))
val_eval_steps = args.eval_tokens // world_tokens_per_fwdbwd
test_eval_steps = args.sft_test_tokens // world_tokens_per_fwdbwd
if val_eval_steps == 0:
    parser.error(f"--eval-tokens must cover at least one global batch ({world_tokens_per_fwdbwd} tokens)")
if args.sft_test_tokens and test_eval_steps == 0:
    parser.error(f"--sft-test-tokens must cover at least one batch ({world_tokens_per_fwdbwd} tokens)")
user_config = vars(args).copy()  # include inherited, effective training values in checkpoint metadata
if not use_dummy_wandb:
    wandb_run.config.update(user_config, allow_val_change=True)

orig_model = model
model = torch.compile(model, dynamic=False)
depth = model.config.n_layer
num_flops_per_token = model.estimate_flops()
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
token_bytes = get_token_bytes(device=device, tokenizer=tokenizer)
assistant_end_id = tokenizer.encode_special("<|assistant_end|>")

# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
# Note that pretraining ramps weight_decay to zero by end of pretraining, so SFT continues with zero
optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr, embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr, weight_decay=0.0)

# Optionally warm-start optimizer from pretrained checkpoint (momentum buffers etc.)
# Note: load_state_dict overwrites param_group metadata (LRs, betas, etc.) with the
# pretrained values. Since pretraining warmdown brings LRs to ~0, we must save and
# restore our fresh SFT LRs after loading.
base_dir = get_base_dir()
if resuming or args.load_optimizer:
    optimizer_data = load_optimizer_checkpoint(
        meta["checkpoint_dir"], meta["step"], device, rank=ddp_rank, required=resuming,
    )
    if optimizer_data is not None:
        if not resuming:
            base_lrs = [group["lr"] for group in optimizer.param_groups]
            sft_weight_decays = [group["weight_decay"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        if resuming:
            print0(f"Restored SFT optimizer from committed step {args.resume_step}")
        else:
            for group, base_lr, sft_weight_decay in zip(optimizer.param_groups, base_lrs, sft_weight_decays):
                group["lr"] = base_lr
                group["weight_decay"] = sft_weight_decay
            print0("Loaded optimizer state from pretrained checkpoint (momentum buffers only, SFT LRs and weight decay restored)")
    else:
        print0("WARNING: optimizer checkpoint not found, starting with fresh optimizer (slightly worse)")

# GradScaler for fp16 training (bf16/fp32 don't need it)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# Override the initial learning rate as a fraction of the base learning rate
if not resuming:
    for group in optimizer.param_groups:
        group["lr"] = group["lr"] * args.init_lr_frac
        group["initial_lr"] = group["lr"]
else:
    if not all("initial_lr" in group for group in optimizer.param_groups):
        raise ValueError("SFT resume optimizer is missing its initial learning rates")

# SFT data mixture and DataLoader
if args.sft_dataset_path:
    train_dataset = LCCC(args.sft_dataset_path, "train")
    val_dataset = LCCC(args.sft_dataset_path, "val")
    print0(f"Local LCCC SFT: {len(train_dataset):,} train rows, {len(val_dataset):,} validation rows")
else:
    train_dataset = TaskMixture([
        SmolTalk(split="train"), # 460K rows of general conversations
        *[MMLU(subset="all", split="auxiliary_train") for _ in range(args.mmlu_epochs)], # 100K rows per epoch
        *[GSM8K(subset="main", split="train") for _ in range(args.gsm8k_epochs)], # 8K rows per epoch
    ])
    print0(f"Training mixture: {len(train_dataset):,} rows (MMLU x{args.mmlu_epochs}, GSM8K x{args.gsm8k_epochs})")
    val_dataset = TaskMixture([
        SmolTalk(split="test"), # 24K rows in test set
        MMLU(subset="all", split="test", stop=5200), # 14K rows in test set, use only 5.2K to match the train ratios
        GSM8K(subset="main", split="test", stop=420), # 1.32K rows in test set, use only 420 to match the train ratios
    ]) # total: 24K + 5.2K + 0.42K ~= 29.6K rows
datasets = {"train": train_dataset, "val": val_dataset}
if test_eval_steps:
    datasets["test"] = LCCC(args.sft_dataset_path, "test")

def training_data_fingerprint():
    """Hash train and active evaluation shards plus their manifests."""
    if args.sft_dataset_path:
        paths = [Path(path) for path in {
            path for dataset in datasets.values() for path, _ in dataset._groups
        }]
        root = Path(args.sft_dataset_path).resolve()
        if args.reject_cross_split_duplicates:
            from data.parquet.quality import verify_manifest
            verify_manifest(root, reject_cross_split=True)
    else:
        root = (Path(base_dir) / "task_data").resolve()
        source_dirs = [root / "HuggingFaceTB--smol-smoltalk" / "default" / "train"]
        if args.mmlu_epochs:
            source_dirs.append(root / "cais--mmlu" / "all" / "auxiliary_train")
        if args.gsm8k_epochs:
            source_dirs.append(root / "openai--gsm8k" / "main" / "train")
        source_dirs.extend([
            root / "HuggingFaceTB--smol-smoltalk" / "default" / "test",
            root / "cais--mmlu" / "all" / "test",
            root / "openai--gsm8k" / "main" / "test",
        ])
        paths = [path for directory in source_dirs
                 for path in (*directory.glob("*.parquet"), directory / "manifest.json")]
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError("SFT source shards or manifests are missing; cannot bind resume state to data")
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative_name = str(path.resolve().relative_to(root)).encode("utf-8")
        digest.update(len(relative_name).to_bytes(4, "big"))
        digest.update(relative_name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()

# A full content digest costs one sequential read of the source shards. Rank 0
# computes it once; every rank validates the same digest before resume or save.
fingerprint_status = [None]
if ddp_rank == 0:
    try:
        fingerprint_status[0] = (training_data_fingerprint(), None)
    except Exception as error:
        fingerprint_status[0] = (None, str(error))
if ddp:
    dist.broadcast_object_list(fingerprint_status, src=0)
data_fingerprint, fingerprint_error = fingerprint_status[0]
if fingerprint_error:
    raise ValueError(f"Could not fingerprint SFT training data: {fingerprint_error}")

resume_config = {
    name: getattr(args, name) for name in (
        "max_seq_len", "device_batch_size", "total_batch_size",
        "num_iterations", "embedding_lr", "unembedding_lr", "matrix_lr",
        "init_lr_frac", "warmup_ratio", "warmdown_ratio", "final_lr_frac",
        "sft_dataset_path", "mmlu_epochs", "gsm8k_epochs",
        "isolate_conversations", "reset_conversation_positions",
        "attention_backend", "sft_shuffle_seed", "max_sft_chars",
        "sft_packing_policy", "max_empty_windows_per_update",
        "reject_cross_split_duplicates",
        "eval_tokens", "sft_test_tokens", "eval_every",
        "chatcore_every", "chatcore_max_cat", "chatcore_max_sample",
    )
}
resume_config["world_size"] = ddp_world_size
resume_config["compute_dtype"] = str(COMPUTE_DTYPE)
resume_meta = meta.get("sft_resume") if resuming else None
if not resuming or resume_meta.get("format_version") == 3:
    # v2 checkpoints predate these fields; preserve their original resume contract.
    resume_config["device_type"] = device_type
    resume_config["actual_attention_backend"] = orig_model.attention_backend
optimizer_group_policy = [
    {
        "kind": group["kind"],
        "state_dtype": group.get("state_dtype", "param") if group["kind"] == "adamw" else None,
        "initial_lr": group["initial_lr"],
        "weight_decay": group["weight_decay"],
    }
    for group in optimizer.param_groups
]
if resuming:
    rank_states = validate_resume_metadata(
        resume_meta, meta["step"], data_fingerprint, resume_config,
        ddp_world_size, scaler is not None, optimizer_group_policy, device=device,
    )
    if resume_meta["format_version"] == 2:
        print0("WARNING: SFT v2 checkpoint has no saved RNG; exact resumed trajectory is unverified")
        # A newly written v3 checkpoint must carry the complete current config.
        resume_config["device_type"] = device_type
        resume_config["actual_attention_backend"] = orig_model.attention_backend
    elif not resume_meta["rng_lineage_verified"]:
        print0("WARNING: SFT checkpoint descends from an RNG-unverified v2 resume")
rng_lineage_verified = not resuming or (
    resume_meta["format_version"] == 3 and resume_meta["rng_lineage_verified"]
)
resume_rng_pending = resuming and resume_meta["format_version"] == 3

# A logical SFT epoch is the task mixture's index range [0, len(dataset)).
# Full-epoch mode uses r, r+world_size, ...; repeating mode shuffles each
# epoch first and then gives disjoint permutation slices to the ranks.
def build_packer(split, buffer_size=100, repeat=None, packing_policy=None):
    dataset = datasets[split]
    capacity = args.max_seq_len + 1
    assistant_end = assistant_end_id
    def render(conversation):
        source_chars = 0
        for message in conversation["messages"]:
            content = message["content"]
            source_chars += len(content) if isinstance(content, str) else sum(len(part["text"]) for part in content)
            if source_chars > args.max_sft_chars:
                raise OversizedConversationError("SFT conversation exceeds character cap")
        # Keep only complete assistant replies and account for every dropped
        # token after the last complete reply that fits this context.
        ids, mask = tokenizer.render_conversation(conversation, max_tokens=None)
        for end in range(min(len(ids), capacity), 0, -1):
            if ids[end - 1] == assistant_end:
                return ids[:end], mask[:end], len(ids) - end
        return None
    def source_info(index):
        if isinstance(dataset, TaskMixture):
            task_index, source_index = dataset.index_map[index]
            return {
                "task": type(dataset.tasks[task_index]).__name__,
                "task_instance": task_index,
                "source_index": source_index,
            }
        if isinstance(dataset, LCCC):
            group = bisect_right(dataset._group_ends, index)
            path, row_group = dataset._groups[group]
            start = dataset._group_ends[group - 1] if group else 0
            return {
                "path": str(path),
                "row_group": row_group,
                "row_in_group": index - start,
            }
        return {"logical_index": index}
    return ConversationPacker(
        dataset, render, tokenizer.get_bos_token_id(), capacity,
        args.device_batch_size, rank=ddp_rank, world_size=ddp_world_size,
        buffer_size=buffer_size,
        repeat=(split == "train" and args.num_iterations > 0) if repeat is None else repeat,
        seed=args.sft_shuffle_seed,
        source_info=source_info,
        packing_policy=packing_policy or (args.sft_packing_policy if split == "train" else "best_fit"),
    )


def packed_to_tensors(packed):
    use_cuda = device_type == "cuda"
    batch = torch.tensor(packed.rows, dtype=torch.long, pin_memory=use_cuda)
    inputs = batch[:, :-1].to(device=device, dtype=torch.int32, non_blocking=use_cuda).contiguous()
    targets = batch[:, 1:].to(device=device, dtype=torch.int64, non_blocking=use_cuda).contiguous()
    masks = torch.tensor(packed.masks, dtype=torch.bool, pin_memory=use_cuda)
    masks = masks[:, 1:].to(device=device, non_blocking=use_cuda)
    targets[~masks] = -1
    if args.isolate_conversations:
        document_ids = torch.tensor(packed.document_ids, dtype=torch.int32, pin_memory=use_cuda)
        document_ids = document_ids[:, :-1].to(device=device, non_blocking=use_cuda).contiguous()
    else:
        document_ids = None
    exposures = tuple(zip(packed.epoch_ids, packed.item_ids, packed.item_target_counts))
    return inputs, targets, exposures, document_ids


train_packer = build_packer("train")
if resuming:
    train_packer.load_state_dict(rank_states[ddp_rank]["packer"])
    if scaler is not None:
        scaler.load_state_dict(resume_meta["scaler_state"])
train_loader = (packed_to_tensors(batch) for batch in train_packer)
if args.num_iterations > 0:
    # In repeating mode a rank with no usable conversation would otherwise
    # fail alone during a later collective. Validate every rank first.
    preflight_error = None
    preflight_has_data = False
    try:
        preflight_has_data = bool(next(build_packer("train", repeat=False, packing_policy="best_fit")).item_ids)
    except StopIteration:
        pass  # the dataset can have fewer items than ranks
    except Exception as error:
        preflight_error = f"rank {ddp_rank}: {error}"
    preflight_results = [(preflight_has_data, preflight_error)] if not ddp else [None] * ddp_world_size
    if ddp:
        dist.all_gather_object(preflight_results, (preflight_has_data, preflight_error))
    preflight_errors = [error for _, error in preflight_results if error]
    if preflight_errors:
        raise ValueError("SFT fixed-step source has unusable rank partitions: " +
                         "; ".join(preflight_errors))
    if not any(has_data for has_data, _ in preflight_results):
        raise ValueError("SFT fixed-step source has no usable training data on any rank")

def empty_batch():
    shape = (args.device_batch_size, args.max_seq_len)
    inputs = torch.full(shape, tokenizer.get_bos_token_id(), dtype=torch.int32, device=device)
    targets = torch.full(shape, -1, dtype=torch.int64, device=device)
    docs = torch.full(shape, -1, dtype=torch.int32, device=device) if args.isolate_conversations else None
    return inputs, targets, (), docs

def evaluation_batches(split):
    # The requested step budget may exceed a rank's finite split. Masked
    # placeholders keep collectives aligned without evaluating samples twice.
    for packed in build_packer(split, repeat=False):
        yield packed_to_tensors(packed)
    while True:
        yield empty_batch()

def build_val_loader():
    return evaluation_batches("val")
def build_test_loader():
    return evaluation_batches("test")
last_step = False
current_epoch = 1
progress = 0.0

# Learning rate schedule (linear warmup, constant, linear warmdown)
# Same shape as base_train but uses progress (0→1) instead of absolute step counts,
# because SFT doesn't always know num_iterations in advance (dataset-driven stopping).
def get_lr_multiplier(progress):
    return lr_multiplier(progress, args.warmup_ratio, args.warmdown_ratio, args.final_lr_frac)

# Momentum scheduler for Muon optimizer
def get_muon_momentum(it):
    frac = min(it / 300, 1)
    momentum = (1 - frac) * 0.85 + frac * 0.95
    return momentum

# -----------------------------------------------------------------------------
# Training loop
min_val_bpb = float("inf")
last_val_bpb = None
last_val_metrics = None
smooth_train_loss = 0 # EMA of training loss
ema_beta = 0.9 # EMA decay factor
total_training_time = 0 # total wall-clock time of training
step = 0
epoch_exhausted = False
committed_examples = 0
committed_targets = 0
skipped_empty_windows = 0
skipped_packer_input_tokens = 0
skipped_packer_padding_input_tokens = 0
skipped_packer_padding_tokens = 0
skipped_packer_batches = 0
processed_input_tokens = 0
rejected_examples = 0
backward_counts = Counter()
committed_counts = Counter()
task_target_counts = Counter()
source_target_counts = Counter()
last_saved_step = -1
if resuming:
    backward_counts = Counter({int(k): v for k, v in rank_states[ddp_rank]["backward_counts"].items()})
    committed_counts = Counter({int(k): v for k, v in rank_states[ddp_rank]["committed_counts"].items()})
    task_target_counts = Counter(rank_states[ddp_rank]["task_target_counts"])
    source_target_counts = Counter(rank_states[ddp_rank]["source_target_counts"])
    step = resume_meta["step"]
    if step != meta["step"]:
        raise ValueError("SFT checkpoint step and loader state disagree")
    committed_examples = resume_meta["committed_examples"]
    committed_targets = resume_meta["committed_targets"]
    processed_input_tokens = resume_meta["processed_input_tokens"]
    skipped_empty_windows = resume_meta["skipped_empty_windows"]
    skipped_packer_input_tokens = rank_states[ddp_rank].get("skipped_packer_input_tokens", 0)
    skipped_packer_padding_input_tokens = rank_states[ddp_rank].get("skipped_packer_padding_input_tokens", 0)
    skipped_packer_padding_tokens = rank_states[ddp_rank].get("skipped_packer_padding_tokens", 0)
    skipped_packer_batches = rank_states[ddp_rank].get("skipped_packer_batches", 0)
    epoch_exhausted = resume_meta["epoch_exhausted"]
    smooth_train_loss = resume_meta["smooth_train_loss"]
    total_training_time = resume_meta["total_training_time"]
    min_val_bpb = resume_meta["min_val_bpb"] if resume_meta["min_val_bpb"] is not None else float("inf")
    last_val_bpb = resume_meta["last_val_bpb"]
    last_val_metrics = resume_meta.get("last_val_metrics")
    last_saved_step = step

output_dirname = args.model_tag if args.model_tag else f"d{depth}"
checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", output_dirname)
try:
    local_topology_status = (local_device_topology(ddp_rank, ddp_local_rank, device), None)
except Exception as error:
    local_topology_status = (None, f"{type(error).__name__}: {error}")
topology_status = [None] * ddp_world_size
if ddp:
    dist.all_gather_object(topology_status, local_topology_status)
else:
    topology_status[0] = local_topology_status
topology_errors = [f"rank {rank}: {error}" for rank, (_, error) in enumerate(topology_status) if error]
if topology_errors:
    raise RuntimeError("Cannot inspect SFT device topology: " + "; ".join(topology_errors))
topology = [entry for entry, _ in topology_status]
run_recorder = None
run_identity_status = [None]
if master_process:
    try:
        prior_identity = meta.get("run_identity") if resuming else None
        prior_run_id = prior_identity.get("run_id") if isinstance(prior_identity, dict) else None
        run_recorder = RunRecorder(
            checkpoint_dir, "sft", source_root=Path(__file__).resolve().parents[1],
            run_id=prior_run_id,
            effective_config={
                "device_type": device_type, "world_size": ddp_world_size,
                "device_batch_size": args.device_batch_size,
                "total_batch_size": args.total_batch_size, "max_seq_len": args.max_seq_len,
                "compute_dtype": str(COMPUTE_DTYPE),
                "attention_backend": orig_model.attention_backend,
                "num_iterations": args.num_iterations, "train_context_len": args.max_seq_len,
                "model_tag": output_dirname,
            },
            data_fingerprints={"sft_source": data_fingerprint},
            tokenizer_sha256=tokenizer_sha256(tokenizer),
            source_checkpoint={
                "checkpoint_dir": meta["checkpoint_dir"], "step": meta["step"],
                "checkpoint_id": meta.get("checkpoint_id"),
            },
            topology=topology,
        )
        if resuming:
            run_recorder.log(
                "resumed", step=step, source_checkpoint=meta.get("checkpoint_id"),
                rng_lineage_verified=rng_lineage_verified,
            )
        run_identity_status[0] = ({"run_id": run_recorder.run_id,
                                   "attempt_id": run_recorder.attempt_id}, None)
    except Exception as error:
        if run_recorder is not None:
            try:
                run_recorder.close()
            except Exception:
                pass  # report the initialization failure to every rank
        run_identity_status[0] = (None, f"{type(error).__name__}: {error}")
if ddp:
    dist.broadcast_object_list(run_identity_status, src=0)
run_identity, run_identity_error = run_identity_status[0]
if run_identity_error:
    raise RuntimeError(f"Cannot initialize SFT run record: {run_identity_error}")


def record_run_event(event, *, step, **fields):
    record_sft_event(run_recorder, event, step=step, master_process=master_process, ddp=ddp, **fields)


def supervised_source_labels(logical_index):
    """Use the logical mixture component and physical source for token accounting."""
    return supervision_labels(train_packer.source_info(logical_index))


while True:
    if args.num_iterations > 0:
        last_step = step >= args.num_iterations
    else:
        last_step = epoch_exhausted
    flops_so_far = num_flops_per_token * processed_input_tokens

    # The finite epoch stream is exhausted by all ranks in the same collective.
    if last_step and args.num_iterations == -1 and committed_targets == 0:
        raise ValueError("SFT epoch has no effective supervised tokens across all ranks")
    if last_step and args.num_iterations == -1:
        expected_local = len(range(ddp_rank, len(train_dataset), ddp_world_size))
        local_rejected = sum(train_packer.rejected.values())
        expected_ids = range(ddp_rank, len(train_dataset), ddp_world_size)
        bad_identity = (
            any(train_packer.read_counts[index] != 1 for index in expected_ids)
            or train_packer.packed_counts != committed_counts
            or train_packer.emitted != sum(committed_counts.values())
        )
        coverage = torch.tensor(
            [int(train_packer.fetched != expected_local or
                 train_packer.emitted + local_rejected != expected_local or bad_identity),
             local_rejected],
            dtype=torch.int64, device=device,
        )
        if ddp:
            bad = coverage[:1].clone()
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            coverage[0] = bad[0]
            dist.all_reduce(coverage[1:], op=dist.ReduceOp.SUM)
        rejected_examples = int(coverage[1].item())
        if coverage[0].item() or committed_examples + rejected_examples != len(train_dataset):
            raise RuntimeError("SFT epoch ended without accounting for every logical example")

    # once in a while: evaluate the val bpb (all ranks participate)
    if last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        val_metrics = evaluate_sft_metrics(
            model, val_loader, val_eval_steps, token_bytes, assistant_end_id,
            reset_document_positions=bool(args.reset_conversation_positions),
        )
        val_bpb = val_metrics["bpb"]
        last_val_bpb = val_bpb
        last_val_metrics = val_metrics
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        stop_accuracy = val_metrics["assistant_end_accuracy"]
        stop_text = f"{stop_accuracy:.4f}" if stop_accuracy is not None else "n/a"
        print0(f"  target CE: {val_metrics['target_ce']:.4f} | assistant_end accuracy: {stop_text} ({val_metrics['assistant_end_count']} targets)")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
            "val/target_ce": val_metrics["target_ce"],
            "val/assistant_end_accuracy": stop_accuracy,
            "val/assistant_end_count": val_metrics["assistant_end_count"],
        })
        model.train()

    # once in a while: estimate the ChatCORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    chatcore_results = {}
    if args.chatcore_every > 0 and (last_step or (step > 0 and step % args.chatcore_every == 0)):
        model.eval()
        engine = Engine(orig_model, tokenizer)
        all_tasks = ['ARC-Easy', 'ARC-Challenge', 'MMLU', 'GSM8K', 'HumanEval']
        categorical_tasks = {'ARC-Easy', 'ARC-Challenge', 'MMLU'}
        baseline_accuracies = {
            'ARC-Easy': 0.25, 'ARC-Challenge': 0.25, 'MMLU': 0.25,
            'GSM8K': 0.0, 'HumanEval': 0.0,
        }
        task_results = {}
        for task_name in all_tasks:
            limit = args.chatcore_max_cat if task_name in categorical_tasks else args.chatcore_max_sample
            max_problems = None if limit < 0 else limit  # -1 means no limit
            acc = run_chat_eval(task_name, orig_model, tokenizer, engine,
                                batch_size=args.device_batch_size, max_problems=max_problems)
            task_results[task_name] = acc
            print0(f"  {task_name}: {100*acc:.2f}%")
        # Compute ChatCORE metrics (mean centered accuracy, ranges from 0=random to 1=perfect)
        def centered_mean(tasks):
            return sum((task_results[t] - baseline_accuracies[t]) / (1.0 - baseline_accuracies[t]) for t in tasks) / len(tasks)
        chatcore = centered_mean(all_tasks)
        chatcore_cat = centered_mean(categorical_tasks)
        print0(f"Step {step:05d} | ChatCORE: {chatcore:.4f} | ChatCORE_cat: {chatcore_cat:.4f}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "chatcore_metric": chatcore,
            "chatcore_cat": chatcore_cat,
            **{f"chatcore/{task_name}": acc for task_name, acc in task_results.items()},
        })
        model.train()

    # Save only at committed update boundaries. There is no prefetched training
    # batch outside a window, so loader state identifies the exact next example.
    checkpoint_due = (last_step or (
        args.save_every > 0 and step > 0 and step % args.save_every == 0
    )) and step != last_saved_step
    if checkpoint_due:
        test_metrics = {}
        if last_step and test_eval_steps:
            model.eval()
            test_loader = build_test_loader()
            test_sft_metrics = evaluate_sft_metrics(
                model, test_loader, test_eval_steps, token_bytes, assistant_end_id,
                reset_document_positions=bool(args.reset_conversation_positions),
            )
            test_bpb = test_sft_metrics["bpb"]
            print0(f"Step {step:05d} | LCCC test assistant bpb: {test_bpb:.4f}")
            wandb_run.log({
                "step": step,
                "test/bpb": test_bpb,
                "test/target_ce": test_sft_metrics["target_ce"],
                "test/assistant_end_accuracy": test_sft_metrics["assistant_end_accuracy"],
                "test/assistant_end_count": test_sft_metrics["assistant_end_count"],
            })
            test_metrics["test_bpb"] = test_bpb
            test_metrics["test_sft_metrics"] = test_sft_metrics
        local_state = {
            "rank": ddp_rank,
            "packer": train_packer.state_dict(),
            "rng": capture_training_rng(device),
            "backward_counts": dict(backward_counts),
            "committed_counts": dict(committed_counts),
            "task_target_counts": dict(task_target_counts),
            "source_target_counts": dict(source_target_counts),
            "skipped_packer_input_tokens": skipped_packer_input_tokens,
            "skipped_packer_padding_input_tokens": skipped_packer_padding_input_tokens,
            "skipped_packer_padding_tokens": skipped_packer_padding_tokens,
            "skipped_packer_batches": skipped_packer_batches,
        }
        rank_states = [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(rank_states, local_state)
        else:
            rank_states[0] = local_state
        rejected_seen = sum(sum(state["packer"]["rejected"].values()) for state in rank_states)
        rejected_reasons = Counter()
        for state in rank_states:
            rejected_reasons.update(state["packer"]["rejected"])
        token_summary = {
            name: sum(state["packer"][name] for state in rank_states)
            for name in (
                "input_tokens", "padding_tokens", "padding_input_tokens",
                "supervised_targets", "cropped_tokens", "emitted_batches",
            )
        }
        token_summary["cropped_tokens_seen"] = token_summary.pop("cropped_tokens")
        token_summary["processed_input_slots"] = processed_input_tokens
        skipped_input = sum(state["skipped_packer_input_tokens"] for state in rank_states)
        skipped_padding_input = sum(state["skipped_packer_padding_input_tokens"] for state in rank_states)
        token_summary["skipped_packer_input_tokens"] = skipped_input
        token_summary["skipped_packer_padding_input_tokens"] = skipped_padding_input
        token_summary["skipped_packer_padding_tokens"] = sum(state["skipped_packer_padding_tokens"] for state in rank_states)
        token_summary["skipped_packer_batches"] = sum(state["skipped_packer_batches"] for state in rank_states)
        token_summary["dummy_input_slots"] = (
            processed_input_tokens - (token_summary["input_tokens"] - skipped_input)
            - (token_summary["padding_input_tokens"] - skipped_padding_input)
        )
        if token_summary["dummy_input_slots"] < 0:
            raise RuntimeError("SFT trained input slots disagree with packer and skipped-window counts")
        if token_summary["supervised_targets"] != committed_targets:
            raise RuntimeError("SFT packed targets and committed target count disagree")
        def exposure_summary(key):
            counts = Counter()
            for state in rank_states:
                source = state["packer"][key] if key in ("read_counts", "packed_counts") else state[key]
                counts.update({int(index): value for index, value in source.items()})
            return {
                "total": sum(counts.values()),
                "unique_logical_items": len(counts),
                "repeat_exposures": sum(value - 1 for value in counts.values()),
            }
        exposure_counts = {
            "read": exposure_summary("read_counts"),
            "packed": exposure_summary("packed_counts"),
            "backward_attempts": exposure_summary("backward_counts"),
            "committed_updates": exposure_summary("committed_counts"),
        }
        global_task_targets = Counter()
        global_source_targets = Counter()
        for state in rank_states:
            global_task_targets.update(state["task_target_counts"])
            global_source_targets.update(state["source_target_counts"])
        if sum(global_task_targets.values()) != committed_targets or sum(global_source_targets.values()) != committed_targets:
            raise RuntimeError("SFT task/source supervised-token totals disagree with committed targets")
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step,
                "val_bpb": last_val_bpb,
                "val_sft_metrics": last_val_metrics,
                "sft_eval_protocol": {
                    "val_steps": val_eval_steps,
                    "test_steps": test_eval_steps,
                    "assistant_end_id": assistant_end_id,
                    "reset_conversation_positions": bool(args.reset_conversation_positions),
                    "finite_once_then_masked": True,
                },
                "sft_coverage": {
                    "committed_examples": committed_examples,
                    "rejected_seen": rejected_seen,
                    "rejected_examples": rejected_examples if last_step else None,
                    "effective_targets": committed_targets,
                    "skipped_empty_windows": skipped_empty_windows,
                    "conversation_isolation": bool(args.isolate_conversations),
                    "reset_conversation_positions": bool(args.reset_conversation_positions),
                },
                "sft_exposures": exposure_counts,
                "sft_task_supervised_tokens": dict(global_task_targets),
                "sft_source_supervised_tokens": dict(global_source_targets),
                "sft_tokens": token_summary,
                "sft_rejected_reasons": dict(rejected_reasons),
                "sft_resume": {
                    "format_version": 3,
                    "step": step,
                    "data_fingerprint": data_fingerprint,
                    "config": resume_config,
                    "optimizer_groups": optimizer_group_policy,
                    "rank_states": rank_states,
                    "rng_lineage_verified": rng_lineage_verified,
                    "scaler_state": scaler.state_dict() if scaler is not None else None,
                    "committed_examples": committed_examples,
                    "committed_targets": committed_targets,
                    "processed_input_tokens": processed_input_tokens,
                    "skipped_empty_windows": skipped_empty_windows,
                    "epoch_exhausted": epoch_exhausted,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                    "min_val_bpb": min_val_bpb if min_val_bpb < float("inf") else None,
                    "last_val_bpb": last_val_bpb,
                    "last_val_metrics": last_val_metrics,
                },
                **test_metrics,
                "model_config": asdict(model.config),
                "model_init_seed": meta.get("model_init_seed", pretrain_user_config.get("model_seed")),
                "source_checkpoint_id": meta.get("checkpoint_id"),
                "run_identity": run_identity,
                "context_policy": {
                    "train_context_len": model.config.sequence_len,
                    "validated_context_len": None,
                },
                "user_config": user_config, # inputs to the training script
            },
            rank=ddp_rank,
            tokenizer=tokenizer,
            tokenizer_verified=meta["tokenizer_verified"],
        )
        record_run_event(
            "checkpoint", step=step, checkpoint_dir=checkpoint_dir,
            final=bool(last_step), committed_examples=committed_examples,
            committed_targets=committed_targets,
        )
        # Saving must not shift the next training window's RNG sequence.
        restore_training_rng(local_state["rng"], device)
        last_saved_step = step

    if last_step:
        break

    if resume_rng_pending:
        # Model/optimizer/data initialization and repeated step evaluation can
        # consume RNG. Restore only now, before the first real resumed window.
        restore_training_rng(rank_states[ddp_rank]["rng"], device)
        resume_rng_pending = False

    # -------------------------------------------------------------------------
    # One update consumes one globally agreed accumulation window. In full-epoch
    # mode an exhausted rank contributes a fully masked batch while other ranks
    # finish their own unique logical examples.
    synchronize()
    t0 = time.time()
    empty_attempts = 0
    while True:
        packer_before = (
            train_packer.input_tokens, train_packer.padding_input_tokens,
            train_packer.padding_tokens, train_packer.emitted_batches,
        )
        window = []
        for _ in range(grad_accum_steps):
            loader_error = None
            try:
                batch = next(train_loader, None)
            except Exception as error:
                batch = None
                loader_error = f"rank {ddp_rank}: {error}"
            loader_status = torch.tensor(
                [int(batch is not None), int(loader_error is not None)],
                dtype=torch.int32, device=device,
            )
            if ddp:
                dist.all_reduce(loader_status, op=dist.ReduceOp.MAX)
            if loader_status[1].item():
                loader_errors = [loader_error] if not ddp else [None] * ddp_world_size
                if ddp:
                    dist.all_gather_object(loader_errors, loader_error)
                raise RuntimeError("SFT data source failed: " +
                                   "; ".join(error for error in loader_errors if error))
            if args.num_iterations == -1:
                if not loader_status[0].item():
                    epoch_exhausted = True
                    break
                if batch is None:
                    batch = empty_batch()
            elif batch is None:
                batch = empty_batch()
            window.append(batch)
        if not window:
            break

        local_targets = sum(int((y != -1).sum().item()) for _, y, _, _ in window)
        local_item_targets = sum(
            targets for _, _, exposures, _ in window for _, _, targets in exposures
        )
        target_mismatch = torch.tensor(int(local_item_targets != local_targets), dtype=torch.int32, device=device)
        if ddp:
            dist.all_reduce(target_mismatch, op=dist.ReduceOp.MAX)
        if target_mismatch.item():
            raise RuntimeError("SFT logical-item supervision counts disagree with final targets")
        local_examples = sum(len(exposures) for _, _, exposures, _ in window)
        counts = torch.tensor([local_targets, local_examples], dtype=torch.int64, device=device)
        if ddp:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        global_targets, global_examples = (int(v) for v in counts.tolist())
        if global_targets:
            break
        skipped_empty_windows += 1
        packer_after = (
            train_packer.input_tokens, train_packer.padding_input_tokens,
            train_packer.padding_tokens, train_packer.emitted_batches,
        )
        skipped_packer_input_tokens += packer_after[0] - packer_before[0]
        skipped_packer_padding_input_tokens += packer_after[1] - packer_before[1]
        skipped_packer_padding_tokens += packer_after[2] - packer_before[2]
        skipped_packer_batches += packer_after[3] - packer_before[3]
        if args.num_iterations == -1:
            break
        empty_attempts += 1
        if empty_attempts >= args.max_empty_windows_per_update:
            raise RuntimeError(
                f"No effective global SFT window within {empty_attempts} candidate windows "
                f"at committed step {step}; rank {ddp_rank} epoch={train_packer.epoch} "
                f"position={train_packer.epoch_position} rejected={dict(train_packer.rejected)}"
            )
    if not window or not global_targets:
        continue

    # The custom optimizer averages gradients across ranks. Scaling each local
    # loss sum by world_size / global_targets gives every valid target equal weight.
    # Do not also divide by the configured accumulation length: the last window
    # can be shorter than that length.
    lrm = get_lr_multiplier(
        step / args.num_iterations if args.num_iterations > 0
        else committed_examples / len(train_dataset)
    )
    muon_momentum = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = muon_momentum

    for attempt in range(args.max_fp16_retries + 1):
        model.zero_grad(set_to_none=True)
        local_loss_sum = torch.zeros((), device=device)
        for x, y, exposures, docs in window:
            loss_sum = model(
                x, y, loss_reduction="sum", document_ids=docs,
                reset_document_positions=bool(args.reset_conversation_positions),
            )
            local_loss_sum += loss_sum.detach()
            loss = loss_sum * effective_token_scale(ddp_world_size, global_targets)
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            backward_counts.update(index for _, index, _ in exposures)
        if scaler is not None:
            scaler.unscale_(optimizer)
            overflow = False
            for found_inf in scaler._found_inf_per_device(optimizer).values():
                if ddp:
                    dist.all_reduce(found_inf, op=dist.ReduceOp.MAX)
                overflow |= bool(found_inf.item())
            if overflow:
                scaler.update()  # all ranks lower the same scale
                if attempt == args.max_fp16_retries:
                    model.zero_grad(set_to_none=True)
                    raise RuntimeError("FP16 overflow persisted after whole-window SFT retries")
                continue
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        break

    # Only the successful update advances coverage, schedule and loss logging.
    loss_total = local_loss_sum.clone()
    if ddp:
        dist.all_reduce(loss_total, op=dist.ReduceOp.SUM)
    train_loss = loss_total / global_targets
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    step += 1
    committed_examples += global_examples
    committed_targets += global_targets
    for _, _, exposures, _ in window:
        committed_counts.update(index for _, index, _ in exposures)
        for _, logical_index, item_targets in exposures:
            task, source = supervised_source_labels(logical_index)
            task_target_counts[task] += item_targets
            source_target_counts[source] += item_targets
    current_epoch = train_packer.epoch + 1
    progress = (
        min(step / args.num_iterations, 1.0) if args.num_iterations > 0
        else min(committed_examples / len(train_dataset), 1.0)
    )
    actual_input_tokens = len(window) * world_tokens_per_fwdbwd
    processed_input_tokens += actual_input_tokens

    record_run_event(
        "update", step=step, valid_targets=global_targets,
        loss_nats_sum=loss_total.item(), loss_target_count=global_targets,
        committed_examples=committed_examples,
        committed_targets=committed_targets,
        processed_input_tokens=processed_input_tokens,
        skipped_empty_windows=skipped_empty_windows,
    )

    # logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss.item() # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**step) # debias the EMA
    pct_done = 100 * progress
    tok_per_sec = int(global_targets / dt)
    flops_per_sec = num_flops_per_token * actual_input_tokens / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | supervised tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | rank0 epoch: {current_epoch} | total time: {total_training_time/60:.2f}m")
    if step % 10 == 0:
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": current_epoch,
        })

    # The garbage collector spends ~500ms scanning for cycles quite frequently.
    # We manually manage it to avoid these pauses during training.
    if step == 1:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # freeze all currently surviving objects and exclude them from GC
        gc.disable() # disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very long runs

# print a few more stats
local_audit = torch.tensor([
    train_packer.input_tokens,
    train_packer.padding_tokens,
    train_packer.padding_input_tokens,
    train_packer.cropped_tokens,
    train_packer.supervised_targets,
    sum(train_packer.rejected.values()),
    train_packer.fetched,
    train_packer.emitted,
    sum(backward_counts.values()),
    sum(committed_counts.values()),
], dtype=torch.int64, device=device)
if ddp:
    dist.all_reduce(local_audit, op=dist.ReduceOp.SUM)
audit_values = [int(value) for value in local_audit.tolist()]
print0(
    "SFT audit | real input tokens: {:,} | PAD tokens: {:,} "
    "(input PAD {:,}) | rendered cropped tokens: {:,} | supervised targets: {:,} "
    "| rejected reads: {:,} | logical reads/packed/backward/committed: "
    "{:,}/{:,}/{:,}/{:,}".format(*audit_values)
)
local_reasons = dict(train_packer.rejected)
all_reasons = [local_reasons] if not ddp else [None] * ddp_world_size
if ddp:
    dist.all_gather_object(all_reasons, local_reasons)
reason_summary = Counter()
for reasons in all_reasons:
    reason_summary.update(reasons)
print0(f"SFT rejected by reason: {dict(reason_summary)}")
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")
record_run_event(
    "finished", step=step, status="complete", committed_examples=committed_examples,
    committed_targets=committed_targets, processed_input_tokens=processed_input_tokens,
)
close_status = [None]
if master_process:
    try:
        run_recorder.close()
    except Exception as error:
        close_status[0] = f"{type(error).__name__}: {error}"
if ddp:
    dist.broadcast_object_list(close_status, src=0)
if close_status[0] is not None:
    raise RuntimeError(f"Cannot close SFT run record: {close_status[0]}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
