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
import copy
import hashlib
import json
import time
import math
import argparse
import sys
from pathlib import Path
from contextlib import contextmanager, nullcontext
from functools import partial

import wandb
import torch
import torch.distributed as dist
from torch._dynamo.callback import on_compile_end, on_compile_start

from nanochat.gpt import FFN_ACTIVATIONS, GPT, GPTConfig, Linear
from nanochat.model_config import bind_model_config
from nanochat.dataloader import (
    DEFAULT_DATA_SHUFFLE_SEED,
    assert_distributed_train_loader_consistent,
    raise_if_distributed_loader_error,
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.dataset import BASE_VALIDATION_PROTOCOL, add_dataset_path_argument, fingerprint_base_validation
from nanochat.common import (compute_init, compute_cleanup, print0, DummyWandb, print_banner,
                             get_base_dir, autodetect_device_type,
                             resolve_precision_policy, apply_precision_policy, is_ddp_initialized)
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import (
    finalize_base_checkpoint,
    load_checkpoint_with_tokenizer,
    load_optimizer_checkpoint,
    model_config_from_checkpoint,
    publish_checkpoint_labels,
    save_checkpoint,
    tokenizer_sha256,
)
from nanochat.loss_eval import evaluate_bpb
from nanochat.training_stats import CompileTimer, TrainingStepWindow
from nanochat.training_config import (
    BASE_REFERENCE_BATCH_SIZE, accumulation_plan, base_batch_lr_scale, head_layout,
    validate_distributed_launch,
)
from nanochat.cooperative_stop import (
    StopSignals, checkpoint_timer_due_on_primary, stop_requested_across_ranks,
)
from nanochat.run_identity import RunRecorder, local_device_topology
from nanochat.update_diagnostics import capture_update_probe, summarize_update_probe
from nanochat.runtime_consistency import validate_runtime_signature
from nanochat.offline import offline_enabled, preflight_offline
from scripts.optimization_profile import (BudgetGuard, TrainingPhaseProfiler,
                                          TrainingStepProfiler, write_phase_summary)
from nanochat.exposure_audit import ExposureAudit, rank_database_path
from nanochat.engine import Engine
from nanochat.context_policy import resolve_context_policy
from nanochat.hardware_metrics import (nominal_peaks, modeled_utilization_percent,
                                       training_memory_components)
from nanochat.flash_attention import ATTENTION_BACKENDS, BACKEND_ENV, add_attention_backend_argument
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
parser.add_argument("--train-profile-dir", type=str, default=None, help="write a live training-step profiler trace here, per rank")
parser.add_argument("--train-profile-steps", type=int, default=3, help="successful optimizer steps in the profiler trace after its warmup")
parser.add_argument("--gpu-budget-hours", type=float, default=None, help="optional total campaign GPU-hour cap, including prior runs and this launch")
parser.add_argument("--budget-spent-gpu-hours", type=float, default=None, help="GPU hours charged to prior campaign runs; on resume defaults to checkpoint ledger")
parser.add_argument("--budget-reserve-seconds", type=float, default=300.0, help="wall seconds reserved for final evaluation and checkpoint")
parser.add_argument("--budget-expected-step-seconds", type=float, default=0.0, help="conservative wall-time bound for a full optimizer step before calibration")
parser.add_argument("--model-seed", type=int, default=None, help="seed used for new model weight initialization (default: 42; restored from checkpoint on resume)")
parser.add_argument("--data-shuffle-seed", type=int, default=None, help="Base train data shuffle seed (default: 42 for new runs; checkpoint value on resume)")
parser.add_argument("--packing-buffer-size", type=int, default=None, help="Best-Fit document buffer size (default: 1000; checkpoint value on resume)")
parser.add_argument("--row-group-cache-mib", type=int, default=None, help="decoded Parquet row-group LRU capacity in MiB (default: 0; checkpoint value on resume)")
parser.add_argument("--token-cache-dir", action="append", default=None,
                    help="verified offline Token cache directory; repeat once per --dataset-path")
parser.add_argument("--bad-sample-policy", choices=("error", "skip"), default=None,
                    help="how to handle invalid Parquet text/tokenizer rows (default: error; checkpoint value on resume)")
parser.add_argument("--max-document-chars", type=int, default=None, help="optional character limit before tokenization")
parser.add_argument("--max-document-tokens", type=int, default=None, help="optional encoded document length limit")
parser.add_argument("--track-packed-refs", action=argparse.BooleanOptionalAction, default=None,
                    help="record physical document references and per-source supervised tokens in checkpoints")
parser.add_argument("--exposure-audit-dir", type=str, default=None,
                    help="optional per-rank SQLite directory for exact successful-update sample exposure audit")
parser.add_argument("--reject-cross-split-duplicates", action=argparse.BooleanOptionalAction, default=None,
                    help="fail when a verified dataset manifest reports exact normalized duplicates across splits")
parser.add_argument("--legacy-full-shard-sha256", action=argparse.BooleanOptionalAction, default=None,
                    help="bind unmanifested Parquet shards by full bytes (default: on for new runs, checkpoint policy on resume)")
parser.add_argument("--independent-documents", action=argparse.BooleanOptionalAction, default=None,
                    help="isolate packed documents in attention and Smear, and mask cross-document BOS targets (default: off; checkpoint policy on resume)")
parser.add_argument("--reset-document-positions", action=argparse.BooleanOptionalAction, default=None,
                    help="experimental: restart RoPE positions at each packed document (requires independent documents)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training on a supported CUDA GPU")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["tensorwise"], help="FP8 scaling recipe (only tensorwise is implemented)")
# Model architecture
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--attention", choices=("mha", *GQA_KV_HEADS), help=f"attention type (default: {DEFAULT_TRAIN_ATTENTION} for new runs, checkpoint architecture on resume)")
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument("--window-pattern", type=str, default="L", help="sliding window pattern tiled across layers: L=full, S=quarter context (e.g. 'SSL')")
parser.add_argument("--long-window", type=int, default=None, help="optional full attention window; must cover training sequence length")
parser.add_argument("--short-window", type=int, default=None, help="optional short attention window; defaults to a tiled quarter of the long window")
parser.add_argument("--ffn-expansion", type=float, default=None, help="FFN hidden width divided by model width (default: 4.0)")
parser.add_argument("--ffn-activation", choices=FFN_ACTIVATIONS, default=None,
                    help="FFN activation for fresh training (default: relu2); resumes use the saved architecture")
parser.add_argument("--ffn-hidden-dim", type=int, default=None, help="exact FFN hidden width; mutually exclusive with --ffn-expansion")
parser.add_argument("--ffn-align", type=int, default=None, help="round FFN hidden width up to this multiple (default: 128)")
parser.add_argument("--embedding-precision", choices=("A", "B", "C"), default=None,
                    help="A: low precision embedding weights/moments; B: low precision weights with FP32 moments; C: FP32 weights/moments")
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
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars and smear/backout parameters")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
parser.add_argument("--max-fp16-retries", type=int, default=3, help="maximum whole-window retries after FP16 overflow")
parser.add_argument("--max-grad-norm", type=float, default=None,
                    help="optional global norm clipping threshold after gradient reduction (default: monitor only)")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-final-only", action="store_true",
                    help="evaluate val bpb only at the final step when validation is enabled")
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
parser.add_argument("--save-every-seconds", type=float, default=0.0,
                    help="also save after this many wall seconds since the last published checkpoint (0=off)")
parser.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float16", "float32"), default=None,
                    help="compute dtype after binding the actual device (default: NANOCHAT_DTYPE or auto)")
parser.add_argument("--strict-fp32", action="store_true", help="disable TF32 when using float32")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
from nanochat.training_routes.recompute import memory_options, configure_memory
from nanochat.training_routes.decay import decay_fraction

memory_options(parser)
from nanochat.training_routes.architecture import architecture_options, DEFAULTS
architecture_options(parser)
parser.add_argument("--router-balance", type=float, default=0.0)
parser.add_argument("--router-z-loss", type=float, default=0.0)
parser.add_argument("--mtp-depth", type=int, default=0, help="Extra future token predictions")
parser.add_argument("--mtp-weight", type=float, default=0.1)
parser.add_argument("--lr-decay", choices=("linear", "cosine", "sqrt"), default="linear")
args = parser.parse_args()
def cli_supplied(name):
    option = "--" + name.replace("_", "-")
    return any(arg == option or arg.startswith(option + "=") for arg in sys.argv[1:])

if args.timing_warmup_steps < 0:
    parser.error("--timing-warmup-steps must be nonnegative")
if args.max_fp16_retries < 0:
    parser.error("--max-fp16-retries must be nonnegative")
if not math.isfinite(args.save_every_seconds) or args.save_every_seconds < 0:
    parser.error("--save-every-seconds must be finite and nonnegative")
if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
    parser.error("--max-grad-norm must be positive and finite")
if args.model_seed is not None and args.model_seed < 0:
    parser.error("--model-seed must be nonnegative")
if args.ffn_expansion is not None and (not math.isfinite(args.ffn_expansion) or args.ffn_expansion <= 0):
    parser.error("--ffn-expansion must be positive and finite")
if args.ffn_hidden_dim is not None and args.ffn_hidden_dim <= 0:
    parser.error("--ffn-hidden-dim must be positive")
if args.ffn_hidden_dim is not None and args.ffn_expansion is not None:
    parser.error("--ffn-hidden-dim and --ffn-expansion are mutually exclusive")
if args.ffn_align is not None and args.ffn_align <= 0:
    parser.error("--ffn-align must be positive")
if args.train_profile_steps < 1:
    parser.error("--train-profile-steps must be positive")
if args.train_profile_dir and args.timing_warmup_steps < 1:
    parser.error("--train-profile-dir requires at least one timing warmup step to exclude compilation")
if args.gpu_budget_hours is not None and (not math.isfinite(args.gpu_budget_hours) or args.gpu_budget_hours <= 0):
    parser.error("--gpu-budget-hours must be positive and finite")
if args.budget_spent_gpu_hours is not None and (not math.isfinite(args.budget_spent_gpu_hours) or args.budget_spent_gpu_hours < 0):
    parser.error("--budget-spent-gpu-hours must be nonnegative and finite")
if not math.isfinite(args.budget_reserve_seconds) or args.budget_reserve_seconds < 0:
    parser.error("--budget-reserve-seconds must be nonnegative and finite")
if not math.isfinite(args.budget_expected_step_seconds) or args.budget_expected_step_seconds < 0:
    parser.error("--budget-expected-step-seconds must be nonnegative and finite")
if args.budget_spent_gpu_hours is not None and args.gpu_budget_hours is None:
    parser.error("--budget-spent-gpu-hours requires --gpu-budget-hours")
if args.exposure_audit_dir and args.track_packed_refs is False:
    parser.error("--exposure-audit-dir requires tracking packed references")
for option in ("depth", "aspect_ratio", "head_dim", "device_batch_size"):
    if getattr(args, option) <= 0:
        parser.error(f"--{option.replace('_', '-')} must be positive")
if args.max_seq_len < 2:
    parser.error("--max-seq-len must be at least 2 for Base training")
if args.total_batch_size != -1 and args.total_batch_size <= 0:
    parser.error("--total-batch-size must be -1 (automatic) or positive")
if args.resume_from_step < -1:
    parser.error("--resume-from-step must be -1 or nonnegative")
if args.num_iterations != -1 and args.num_iterations <= 0:
    parser.error("--num-iterations must be -1 or positive")
if args.target_flops != -1 and (not math.isfinite(args.target_flops) or args.target_flops <= 0):
    parser.error("--target-flops must be -1 or positive and finite")
if args.target_param_data_ratio != -1 and (not math.isfinite(args.target_param_data_ratio) or args.target_param_data_ratio <= 0):
    parser.error("--target-param-data-ratio must be -1 or positive and finite")
if args.num_iterations == -1 and args.target_flops == -1 and args.target_param_data_ratio == -1:
    parser.error("specify a positive --num-iterations, --target-flops, or --target-param-data-ratio")
if args.warmup_steps < 0 or not math.isfinite(args.warmdown_ratio) or not 0 <= args.warmdown_ratio <= 1:
    parser.error("--warmup-steps must be nonnegative and --warmdown-ratio must be in [0, 1]")
if not math.isfinite(args.final_lr_frac) or args.final_lr_frac < 0:
    parser.error("--final-lr-frac must be nonnegative and finite")
for option in ("embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr", "weight_decay"):
    value = getattr(args, option)
    if not math.isfinite(value) or value < 0:
        parser.error(f"--{option.replace('_', '-')} must be nonnegative and finite")
if not args.window_pattern or any(letter not in "SL" for letter in args.window_pattern.upper()):
    parser.error("--window-pattern must be a nonempty sequence of S and L")
if args.long_window is not None and args.long_window <= 0:
    parser.error("--long-window must be positive")
if args.long_window is not None and args.resume_from_step == -1 and args.long_window < args.max_seq_len:
    parser.error("--long-window must cover --max-seq-len")
if args.short_window is not None and args.short_window <= 0:
    parser.error("--short-window must be positive")
if (args.short_window is not None and args.resume_from_step == -1
        and args.short_window > (args.long_window or args.max_seq_len)):
    parser.error("--short-window must be between 1 and the long window")
if args.resume_from_step == -1:
    try:
        head_layout(args.depth, args.aspect_ratio, args.head_dim,
                    GQA_KV_HEADS.get(args.attention or DEFAULT_TRAIN_ATTENTION))
    except ValueError as error:
        parser.error(str(error))
# -----------------------------------------------------------------------------
# Compute init

launch_started = time.monotonic()
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
if device_type not in ("cuda", "cpu", "mps"):
    parser.error("--device-type must be cuda, cpu, or mps")
if args.fp8 and device_type != "cuda":
    parser.error("--fp8 requires a CUDA device; the flag cannot be ignored")
requested_backend = args.attention_backend or os.environ.get(BACKEND_ENV, "auto")
if requested_backend not in ATTENTION_BACKENDS:
    parser.error(f"attention backend must be one of {', '.join(ATTENTION_BACKENDS)}")
if requested_backend not in ("auto", "sdpa") and device_type != "cuda":
    parser.error(f"attention backend {requested_backend} requires CUDA")
try:
    launch_world_size = validate_distributed_launch(os.environ, device_type)
except ValueError as error:
    parser.error(str(error))
def check_offline_resources():
    """Check the effective run configuration, including inherited resume options."""
    if not offline_enabled():
        return
    offline_base_dir = Path(get_base_dir())
    offline_checkpoint_dir = (offline_base_dir / "base_checkpoints"
                              / (args.model_tag or f"d{args.depth}"))
    offline_model_paths = []
    if args.resume_from_step >= 0:
        label = f"{args.resume_from_step:06d}"
        offline_model_paths = [offline_checkpoint_dir / f"meta_{label}.json",
                               offline_checkpoint_dir / f"model_{label}.pt"]
        offline_model_paths.extend(
            offline_checkpoint_dir / f"optim_{label}_rank{rank}.pt"
            for rank in range(launch_world_size)
        )
    offline_dataset_paths = args.dataset_path or (
        [os.environ["NANOCHAT_DATASET_DIR"]] if os.environ.get("NANOCHAT_DATASET_DIR") else []
    )
    missing = preflight_offline(
        dataset_paths=offline_dataset_paths,
        tokenizer_dir=None if args.resume_from_step >= 0 else offline_base_dir / "tokenizer",
        model_paths=offline_model_paths, core_eval=args.core_metric_every > 0,
        attention_backend=requested_backend, base_dir=offline_base_dir,
    )
    if not offline_dataset_paths:
        missing.append("dataset: specify --dataset-path or NANOCHAT_DATASET_DIR")
    if missing:
        parser.error("Offline resources are missing:\n" + "\n".join(missing))


if args.resume_from_step < 0:
    check_offline_resources()
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
try:
    precision = resolve_precision_policy(device, args.compute_dtype, strict_fp32=args.strict_fp32)
    apply_precision_policy(precision)
except (ValueError, RuntimeError) as error:
    parser.error(str(error))
if requested_backend in ("fa2", "fa2-torch", "fa3") and precision.dtype not in (torch.bfloat16, torch.float16):
    parser.error(f"attention backend {requested_backend} requires BF16 or FP16 compute dtype")
if requested_backend == "fa3" and precision.dtype != torch.bfloat16:
    parser.error("attention backend fa3 requires BF16 compute dtype")
stop_signals = StopSignals()
stop_signals.install()
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = partial(torch.cuda.synchronize, device) if device_type == "cuda" else lambda: None
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(device)
else:
    gpu_device_name = None
gpu_peaks = None
gpu_peak_flops = None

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
    # Historical checkpoints used periodic validation by default.
    saved_user_options = {"eval_final_only": False, "lr_decay": "linear", "recompute": "off",
                          "mtp_depth": 0, "mtp_weight": 0.1,
                          "router_balance": 0.0, "router_z_loss": 0.0,
                          "loss_chunk_size": 0, **meta_data.get("user_config", {})}
    frozen_options = (
        "router_balance", "router_z_loss",
        "lr_decay", "recompute", "loss_chunk_size", "mtp_depth", "mtp_weight",
        "depth", "aspect_ratio", "head_dim", "max_seq_len", "window_pattern",
        "device_batch_size", "target_flops", "target_param_data_ratio",
        "embedding_lr", "unembedding_lr", "weight_decay", "matrix_lr", "scalar_lr",
        "warmup_steps", "warmdown_ratio", "final_lr_frac", "fp8", "fp8_recipe",
        "eval_tokens", "eval_every", "eval_final_only", "core_metric_every", "core_metric_max_per_task",
        "sample_every", "save_every", "save_every_seconds", "max_fp16_retries", "max_grad_norm",
        "compute_dtype", "strict_fp32",
    )
    if meta_data.get("optimization_run", {}).get("budget") is not None:
        frozen_options += ("budget_reserve_seconds", "budget_expected_step_seconds")
    for option in frozen_options:
        if option in saved_user_options:
            saved_value = saved_user_options[option]
            if cli_supplied(option) and getattr(args, option) != saved_value:
                parser.error(f"--{option.replace('_', '-')} conflicts with the resumed training schedule")
            setattr(args, option, saved_value)
    if not cli_supplied("compute_dtype") and args.compute_dtype is None:
        args.compute_dtype = (
            meta_data.get("precision_policy", {}).get("compute_dtype")
            or meta_data.get("model_config", {}).get("compute_dtype")
        )
    if not cli_supplied("strict_fp32") and "strict_fp32" not in saved_user_options:
        args.strict_fp32 = bool(meta_data.get("precision_policy", {}).get("strict_fp32", False))
    try:
        precision = resolve_precision_policy(device, args.compute_dtype, strict_fp32=args.strict_fp32)
        apply_precision_policy(precision)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if requested_backend in ("fa2", "fa2-torch", "fa3") and precision.dtype not in (torch.bfloat16, torch.float16):
        parser.error(f"attention backend {requested_backend} requires BF16 or FP16 compute dtype")
    if requested_backend == "fa3" and precision.dtype != torch.bfloat16:
        parser.error("attention backend fa3 requires BF16 compute dtype")
    if args.fp8 and device_type != "cuda":
        parser.error("the resumed --fp8 training policy requires a CUDA device")
    if args.fp8_recipe != "tensorwise":
        parser.error("the resumed FP8 recipe must be tensorwise; rowwise is not implemented")
    saved_schedule = meta_data.get("training_schedule")
    if saved_schedule is not None:
        for option in ("num_iterations", "total_batch_size"):
            saved_value = saved_schedule[option]
            if cli_supplied(option) and getattr(args, option) != saved_value:
                parser.error(f"--{option.replace('_', '-')} conflicts with the checkpoint's frozen schedule")
            setattr(args, option, saved_value)
    saved_budget = meta_data.get("optimization_run", {}).get("budget")
    if saved_budget is not None:
        ledger_path = Path(checkpoint_dir) / "budget_ledger.json"
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if not math.isclose(ledger["total_gpu_seconds"], saved_budget["total_gpu_seconds"]):
                raise ValueError("Checkpoint and campaign budget ledger disagree on the GPU cap")
            saved_budget["used_gpu_seconds"] = max(saved_budget["used_gpu_seconds"], ledger["used_gpu_seconds"])
        saved_total_hours = saved_budget["total_gpu_seconds"] / 3600
        if args.gpu_budget_hours is not None and not math.isclose(args.gpu_budget_hours, saved_total_hours):
            parser.error("--gpu-budget-hours conflicts with the resumed campaign cap")
        args.gpu_budget_hours = saved_total_hours
        charged_hours = saved_budget["used_gpu_seconds"] / 3600
        if args.budget_spent_gpu_hours is not None and args.budget_spent_gpu_hours < charged_hours:
            parser.error("--budget-spent-gpu-hours cannot reduce the checkpoint's charged usage")
        args.budget_spent_gpu_hours = max(args.budget_spent_gpu_hours or 0.0, charged_hours)
else:
    tokenizer = get_tokenizer()
    tokenizer_verified = True
    fingerprint = tokenizer_sha256(tokenizer)
    if distributed:
        fingerprints = [None] * ddp_world_size
        dist.all_gather_object(fingerprints, fingerprint)
        if len(set(fingerprints)) != 1:
            raise ValueError("Training ranks loaded different tokenizers.")
print0(f"COMPUTE_DTYPE: {precision.dtype} ({precision.reason})")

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

if resuming:
    saved_user_config = meta_data.get("user_config", {})
    if args.dataset_path is None:
        args.dataset_path = saved_user_config.get("dataset_path")
    saved_token_caches = saved_user_config.get("token_cache_dir")
    if args.token_cache_dir is not None and args.token_cache_dir != saved_token_caches:
        parser.error("--token-cache-dir conflicts with the checkpoint data policy.")
    args.token_cache_dir = saved_token_caches
    check_offline_resources()
if args.token_cache_dir:
    data_directories = args.dataset_path or [os.environ.get("NANOCHAT_DATASET_DIR")]
    if not all(data_directories) or len(data_directories) != len(args.token_cache_dir):
        parser.error("Provide one --token-cache-dir for each dataset directory.")
    token_cache_bindings = list(zip(data_directories, args.token_cache_dir))
else:
    token_cache_bindings = None

if resuming:
    saved_buffer_sizes = {state["config"].get("buffer_size") for state in saved_shuffle_states}
    if len(saved_buffer_sizes) != 1 or None in saved_buffer_sizes:
        raise ValueError("Checkpoint ranks disagree on the packing buffer size.")
    saved_buffer_size = saved_buffer_sizes.pop()
    if args.packing_buffer_size is not None and args.packing_buffer_size != saved_buffer_size:
        parser.error("--packing-buffer-size conflicts with the checkpoint dataloader state.")
    args.packing_buffer_size = saved_buffer_size
else:
    args.packing_buffer_size = 1000 if args.packing_buffer_size is None else args.packing_buffer_size
if args.packing_buffer_size <= 0:
    parser.error("--packing-buffer-size must be positive")
if resuming:
    saved_cache_sizes = {state["config"].get("row_group_cache_bytes", 0) for state in saved_shuffle_states}
    if len(saved_cache_sizes) != 1:
        raise ValueError("Checkpoint ranks disagree on the row-group cache capacity.")
    saved_cache_bytes = saved_cache_sizes.pop()
    if args.row_group_cache_mib is not None and args.row_group_cache_mib * 1024**2 != saved_cache_bytes:
        parser.error("--row-group-cache-mib conflicts with the checkpoint dataloader state.")
    args.row_group_cache_bytes = saved_cache_bytes
else:
    args.row_group_cache_bytes = 0 if args.row_group_cache_mib is None else args.row_group_cache_mib * 1024**2
if args.row_group_cache_bytes < 0:
    parser.error("--row-group-cache-mib must be nonnegative")
for option, default in (("bad_sample_policy", "error"),
                        ("max_document_chars", None), ("max_document_tokens", None),
                        ("track_packed_refs", False), ("reject_cross_split_duplicates", False)):
    if resuming:
        saved_values = {state["config"].get(option, default) for state in saved_shuffle_states}
        if len(saved_values) != 1:
            raise ValueError(f"Checkpoint ranks disagree on {option}.")
        saved_value = saved_values.pop()
        requested = getattr(args, option)
        if requested is not None and requested != saved_value:
            parser.error(f"--{option.replace('_', '-')} conflicts with the checkpoint dataloader state.")
        setattr(args, option, saved_value)
    elif getattr(args, option) is None:
        setattr(args, option, default)
for option in ("max_document_chars", "max_document_tokens"):
    value = getattr(args, option)
    if value is not None and value <= 0:
        parser.error(f"--{option.replace('_', '-')} must be positive")
if token_cache_bindings and (args.row_group_cache_bytes or args.max_document_chars is not None):
    parser.error("Offline Token cache cannot be combined with Row Group decode cache or a character limit.")

# The packed-document objective is part of the training policy, not a property of
# the model architecture. Never silently switch it when continuing a run.
if resuming:
    saved_policy = meta_data.get("training_policy", {})
    saved_independent = bool(saved_policy.get(
        "independent_documents",
        meta_data.get("user_config", {}).get("independent_documents", False),
    ))
    if args.independent_documents is not None and args.independent_documents != saved_independent:
        parser.error("--independent-documents conflicts with the checkpoint training policy.")
    args.independent_documents = saved_independent
else:
    args.independent_documents = False if args.independent_documents is None else args.independent_documents
if resuming:
    saved_reset = bool(meta_data.get("training_policy", {}).get(
        "reset_document_positions", meta_data.get("user_config", {}).get("reset_document_positions", False)
    ))
    if args.reset_document_positions is not None and args.reset_document_positions != saved_reset:
        parser.error("--reset-document-positions conflicts with the checkpoint training policy.")
    args.reset_document_positions = saved_reset
else:
    args.reset_document_positions = False if args.reset_document_positions is None else args.reset_document_positions
if args.reset_document_positions and not args.independent_documents:
    parser.error("--reset-document-positions requires --independent-documents")
if resuming:
    saved_audit_dir = meta_data.get("user_config", {}).get("exposure_audit_dir")
    if args.exposure_audit_dir is not None and args.exposure_audit_dir != saved_audit_dir:
        parser.error("--exposure-audit-dir conflicts with the checkpoint audit path.")
    args.exposure_audit_dir = saved_audit_dir
if args.exposure_audit_dir:
    if resuming and not args.track_packed_refs:
        parser.error("Checkpoint did not track packed references; cannot resume exact exposure audit.")
    args.track_packed_refs = True

token_bytes = get_token_bytes(device=device, tokenizer=tokenizer)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model

def build_model_meta(depth, attention, *, aspect_ratio=None):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    try:
        model_dim, num_heads, num_kv_heads = head_layout(
            depth, args.aspect_ratio if aspect_ratio is None else aspect_ratio,
            args.head_dim, GQA_KV_HEADS.get(attention),
        )
    except ValueError as error:
        parser.error(str(error))
    ffn_hidden_dim = (args.ffn_hidden_dim if args.ffn_hidden_dim is not None else
                      math.ceil(model_dim * args.ffn_expansion / args.ffn_align) * args.ffn_align)
    if ffn_hidden_dim % args.ffn_align:
        parser.error("--ffn-hidden-dim must be a multiple of --ffn-align")
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        **{key: getattr(args, key) for key in DEFAULTS},
        n_layer=depth, n_head=num_heads, n_kv_head=num_kv_heads, n_embd=model_dim,
        window_pattern=args.window_pattern,
        ffn_hidden_dim=ffn_hidden_dim, ffn_activation=args.ffn_activation, long_window=args.long_window,
        short_window=args.short_window, embedding_precision=args.embedding_precision,
        compute_dtype=precision.dtype_name,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta


def get_scaling_params(m):
    # The preflight uses only parameter shapes, so a meta model gives the same count.
    counts = m.num_scaling_params()
    return counts["transformer_matrices"] + counts["lm_head"]


def resolve_training_batch(m):
    scaling_params = get_scaling_params(m)
    target_tokens = int(args.target_param_data_ratio * scaling_params)
    # The scaling reference must satisfy Smear's minimum width even when the
    # requested model reaches it by using more layers with a smaller aspect ratio.
    reference_width = math.ceil(12 * args.aspect_ratio / args.head_dim) * args.head_dim
    reference_aspect = args.aspect_ratio if reference_width >= 24 else 2
    d12_ref = build_model_meta(12, "mha", aspect_ratio=reference_aspect)
    d_ref = args.target_param_data_ratio * get_scaling_params(d12_ref)
    b_ref = BASE_REFERENCE_BATCH_SIZE
    batch_size = args.total_batch_size
    if target_tokens == 0:
        parser.error("--target-param-data-ratio gives zero target tokens; increase the ratio")
    if batch_size == -1:
        # Power Lines scaling, rounded to the nearest power of two.
        batch_size_ratio = target_tokens / d_ref
        predicted_batch_size = b_ref * batch_size_ratio ** 0.383
        batch_size = 2 ** round(math.log2(predicted_batch_size))
        print0(f"Auto-computed optimal batch size: {batch_size:,} tokens")
    try:
        local_tokens, world_tokens, grad_steps = accumulation_plan(
            batch_size, args.device_batch_size, args.max_seq_len, ddp_world_size,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.eval_every > 0 and args.eval_tokens < world_tokens:
        parser.error(f"--eval-tokens must be at least {world_tokens} for the current batch and world size.")
    return scaling_params, target_tokens, d_ref, b_ref, batch_size, local_tokens, world_tokens, grad_steps


def resolve_training_horizon(m, batch_size, target_tokens):
    """Reject a rounded-down zero-step schedule before allocating fresh weights."""
    if args.num_iterations > 0:
        iterations = args.num_iterations
        label = "Using user-provided number of iterations"
    elif args.target_flops > 0:
        iterations = round(args.target_flops / (m.estimate_flops() * batch_size))
        label = "Calculated number of iterations from target FLOPs"
    else:
        iterations = target_tokens // batch_size
        label = "Calculated number of iterations from target data:param ratio"
    if iterations < 1:
        parser.error(
            "The requested training horizon yields zero optimizer steps; "
            "increase --target-flops or --target-param-data-ratio, or set --num-iterations."
        )
    return iterations, label

if resuming:
    model_config = model_config_from_checkpoint(meta_data)
    for key in DEFAULTS:
        if cli_supplied(key) and getattr(args, key) != getattr(model_config, key):
            parser.error(f"{key} conflicts with the checkpoint architecture")
        setattr(args, key, getattr(model_config, key))
    if model_config.compute_dtype not in (None, precision.dtype_name):
        parser.error("checkpoint compute dtype conflicts with this training launch")
    model_config.compute_dtype = precision.dtype_name
    saved_precision = meta_data.get("precision_policy")
    if isinstance(saved_precision, dict) and (
        saved_precision.get("strict_fp32") != precision.strict_fp32
        or saved_precision.get("tf32_enabled") != precision.tf32_enabled
    ):
        parser.error("checkpoint FP32/TF32 policy conflicts with this training launch")
    saved_user_config = meta_data.get("user_config", {})
    if args.ffn_hidden_dim is not None and args.ffn_hidden_dim != model_config.ffn_hidden_dim:
        parser.error("--ffn-hidden-dim conflicts with the checkpoint architecture")
    args.ffn_hidden_dim = model_config.ffn_hidden_dim if saved_user_config.get("ffn_hidden_dim") is not None else None
    for option, saved_value in (
        ("model_seed", saved_user_config.get("model_seed", 42)),
        ("embedding_precision", model_config.embedding_precision),
        ("ffn_activation", model_config.ffn_activation),
        ("long_window", model_config.long_window),
        ("short_window", model_config.short_window),
        ("ffn_expansion", saved_user_config.get("ffn_expansion", 4.0)),
        ("ffn_align", saved_user_config.get("ffn_align", 128)),
    ):
        requested = getattr(args, option)
        if requested is not None and requested != saved_value:
            parser.error(f"--{option.replace('_', '-')}={requested} conflicts with checkpoint value {saved_value}.")
        setattr(args, option, saved_value)
    if args.attention is not None:
        requested_kv_heads = GQA_KV_HEADS.get(args.attention, model_config.n_head)
        if requested_kv_heads != model_config.n_kv_head:
            parser.error(
                f"--attention={args.attention} conflicts with the checkpoint's {model_config.n_kv_head} KV heads. "
                "Omit --attention to resume with the saved architecture."
            )
    # Use the restored architecture for data shapes and the d12 reference model.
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
    args.ffn_activation = args.ffn_activation or "relu2"
    args.model_seed = 42 if args.model_seed is None else args.model_seed
    args.embedding_precision = args.embedding_precision or "A"
    if args.ffn_hidden_dim is None:
        args.ffn_expansion = 4.0 if args.ffn_expansion is None else args.ffn_expansion
    args.ffn_align = 128 if args.ffn_align is None else args.ffn_align

    # Data order has its own seed. Only model initialization uses this seed.
    torch.manual_seed(args.model_seed)
    if device_type == "cuda":
        torch.cuda.manual_seed_all(args.model_seed)
    with measure_phase("model_init"):
        model = build_model_meta(args.depth, args.attention)
    (num_scaling_params, target_tokens, D_REF, B_REF, total_batch_size,
     tokens_per_fwdbwd, world_tokens_per_fwdbwd, grad_accum_steps) = resolve_training_batch(model)
    num_iterations, horizon_label = resolve_training_horizon(model, total_batch_size, target_tokens)
    num_flops_per_token = model.estimate_flops()
    with measure_phase("model_init"):
        model.to_empty(device=device)
        model.init_weights()

if resuming:
    (num_scaling_params, target_tokens, D_REF, B_REF, total_batch_size,
     tokens_per_fwdbwd, world_tokens_per_fwdbwd, grad_accum_steps) = resolve_training_batch(model)
    num_iterations, horizon_label = resolve_training_horizon(model, total_batch_size, target_tokens)
    num_flops_per_token = model.estimate_flops()

backend = model.configure_attention_backend(device, args.attention_backend)
model.context_policy = resolve_context_policy(model.config)
if resuming:
    saved_training_policy = meta_data.get("training_policy", {})
    if saved_training_policy.get("compute_dtype") not in (None, str(precision.dtype)):
        raise ValueError("Checkpoint compute dtype differs from this training launch")
    if saved_training_policy.get("attention_backend") not in (None, backend):
        raise ValueError("Checkpoint attention backend differs from this training launch")
print0(f"Attention backend: {backend}")
if args.independent_documents:
    print0("Independent packed documents enabled: segmented attention uses SDPA; measure throughput for this policy.")
if backend == "sdpa" and device.type == "cuda" and "S" in model.config.window_pattern.upper():
    print0("SDPA uses an explicit mask for sliding-window attention, which may reduce training throughput.")

model_config_binding = bind_model_config(model.config)
model_config_kwargs = model_config_binding["model_config"]
if args.experts and args.fp8:
    parser.error("Sparse expert dispatch does not support FP8 padding yet")
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
user_config = vars(args).copy()  # for logging
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat", name=args.run, config=user_config)

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
fp8_preflight_report = None
if args.fp8:
    if device_type == "cuda":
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
        from nanochat.fp8 import preflight_float8_training
        fp8_preflight_report = preflight_float8_training(model, device, model.compute_dtype)
        print0(f"FP8 preflight checked {len(fp8_preflight_report['checked_shapes'])} unique shapes")

validate_runtime_signature({
    "compute_dtype": str(precision.dtype),
    "strict_fp32": precision.strict_fp32,
    "tf32_enabled": precision.tf32_enabled,
    "attention_backend": backend,
    "fp8_recipe": args.fp8_recipe if args.fp8 else None,
}, world_size=ddp_world_size, label="Base runtime")
if device_type == "cuda":
    gpu_peaks = nominal_peaks(gpu_device_name, precision.dtype)
    if args.fp8:
        gpu_peaks = {**gpu_peaks, "peak_flops_per_sec": None,
                     "compute_peak_source": None,
                     "compute_peak_unavailable_reason":
                         "mixed FP8/BF16 training has no matching nominal compute peak"}
    gpu_peak_flops = gpu_peaks["peak_flops_per_sec"]
    print0(f"GPU: {gpu_device_name} | matching nominal compute peak: "
           f"{gpu_peak_flops:.2e}" if gpu_peak_flops is not None
           else f"GPU: {gpu_device_name} | matching nominal compute peak: N/A")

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
configure_memory(model, args)
if not 0 <= args.mtp_depth < args.max_seq_len or not math.isfinite(args.mtp_weight) or args.mtp_weight < 0:
    parser.error("MTP depth must be below context length and weight finite and nonnegative")
mtp_options = (dict(mtp_depth=args.mtp_depth, mtp_weight=args.mtp_weight,
                    mtp_bos=tokenizer.get_bos_token_id()) if args.mtp_depth else {})
if args.router_balance or args.router_z_loss:
    if not args.experts or any(not math.isfinite(w) or w < 0 for w in (args.router_balance, args.router_z_loss)):
        parser.error("Router penalties require experts and finite nonnegative weights")
    mtp_options.update(router_balance=args.router_balance, router_z_loss=args.router_z_loss)
model = torch.compile(model, dynamic=False)

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# The batch and accumulation plan were resolved from model shapes before
# allocating fresh model weights on the GPU. Continue the scaling law policy.
# Knowing the batch size, we can now calculate a learning rate correction.
batch_lr_scale = base_batch_lr_scale(total_batch_size)
if batch_lr_scale != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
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
optimizer.set_gradient_policy(args.max_grad_norm)
optimizer_group_initial_lrs = [group["initial_lr"] for group in optimizer.param_groups]
optimizer_lr_policy = (
    meta_data.get("optimizer_lr_policy", {"version": 1, "smear_lr": 0.2}) if resuming
    else {"version": 2, "smear_scalar_lr_ratio": 0.4}
)
print0("[BASE] Initial LR by optimizer group: " + ", ".join(
    f"{index}/{group['kind']}={group['initial_lr']:.8g}"
    for index, group in enumerate(optimizer.param_groups)
))

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if precision.dtype == torch.float16 else None
max_window_retries = args.max_fp16_retries if scaler is not None else 0
if scaler is not None:
    print0("GradScaler enabled for fp16 training")
    if resuming:
        saved_scaler = meta_data.get("amp_scaler")
        if saved_scaler is None:
            raise ValueError("FP16 resume requires a checkpoint with GradScaler state for exact continuation.")
        scaler.load_state_dict(saved_scaler)

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
dataloader_resume_state_dict = None
if resuming:
    if meta_data["total_batch_size"] != total_batch_size:
        raise ValueError("Cannot restore the training data order with a different total_batch_size.")
    dataloader_resume_state_dict = saved_shuffle_states[ddp_rank]
phase_profiler = None
with measure_phase("data_init"):
    def make_train_loader(resume_state):
        return tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device,
            resume_state_dict=resume_state, data_dir=args.dataset_path,
            shuffle_seed=args.data_shuffle_seed, independent_documents=args.independent_documents,
            buffer_size=args.packing_buffer_size, row_group_cache_bytes=args.row_group_cache_bytes,
            bad_sample_policy=args.bad_sample_policy, max_document_chars=args.max_document_chars,
            max_document_tokens=args.max_document_tokens, track_packed_refs=args.track_packed_refs,
            token_cache_bindings=token_cache_bindings,
            reject_cross_split_duplicates=args.reject_cross_split_duplicates,
            legacy_full_shard_sha256=args.legacy_full_shard_sha256,
            profile_phases=bool(args.train_profile_dir),
        )

    train_loader = make_train_loader(dataloader_resume_state_dict)
    def next_train_batch():
        span = phase_profiler.start("data_pack_h2d", step + 1) if phase_profiler else None
        with (torch.profiler.record_function("nanochat.data.next_batch")
              if args.train_profile_dir else nullcontext()):
            batch = next(train_loader)
        if span is not None:
            phase_profiler.finish(span)
        if args.independent_documents:
            x, y, state, document_ids = batch
        else:
            x, y, state = batch
            document_ids = None
        return x, y, state, document_ids

    initialization_error = None
    try:
        x, y, dataloader_state_dict, document_ids = next_train_batch() # kick off first batch
    except Exception as error:
        initialization_error = f"{type(error).__name__}: {error}"
    raise_if_distributed_loader_error(initialization_error, "Base dataloader initialization failed")
    if distributed:
        assert_distributed_train_loader_consistent(dataloader_state_dict)
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device,
    report_eval_stats=True,
    data_dir=args.dataset_path, independent_documents=args.independent_documents,
    buffer_size=args.packing_buffer_size,
    bad_sample_policy=args.bad_sample_policy, max_document_chars=args.max_document_chars,
    max_document_tokens=args.max_document_tokens,
    token_cache_bindings=token_cache_bindings,
    reject_cross_split_duplicates=args.reject_cross_split_duplicates,
    legacy_full_shard_sha256=args.legacy_full_shard_sha256,
)

validation_status = [None]
if master_process:
    try:
        validation_status[0] = (fingerprint_base_validation(
            args.dataset_path, checkpoint_metadata=meta_data if resuming else None,
        ), None)
    except Exception as error:
        validation_status[0] = (None, f"{type(error).__name__}: {error}")
if distributed:
    dist.broadcast_object_list(validation_status, src=0)
validation_data_fingerprint, validation_error = validation_status[0]
if validation_error:
    raise ValueError(f"Cannot fingerprint Base validation data: {validation_error}")
if resuming and meta_data.get("validation_data_fingerprint") is None:
    print0("Resuming an older Base checkpoint without a validation-data fingerprint.")

exposure_audit = None
if args.exposure_audit_dir:
    shared_loader_config = dict(dataloader_state_dict["config"])
    shared_loader_config.pop("rank", None)
    audit_identity = {
        "format_version": 2,
        "dataloader": shared_loader_config,
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "model_config": model_config_kwargs,
        "total_batch_size": total_batch_size,
        "reset_document_positions": args.reset_document_positions,
    }
    audit_fingerprint = hashlib.sha256(
        json.dumps(audit_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    audit_error = None
    try:
        exposure_audit = ExposureAudit(
            rank_database_path(args.exposure_audit_dir, ddp_rank), rank=ddp_rank,
            run_fingerprint=audit_fingerprint,
            resume_step=args.resume_from_step if resuming else None,
        )
    except Exception as error:
        audit_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
    if distributed:
        audit_errors = [None] * ddp_world_size
        dist.all_gather_object(audit_errors, audit_error)
        if any(audit_errors):
            if exposure_audit is not None:
                exposure_audit.close()
            raise RuntimeError(f"Exposure audit initialization failed: {audit_errors}")
    elif audit_error:
        raise RuntimeError(f"Exposure audit initialization failed: {audit_error}")
    if resuming:
        audit_summary = exposure_audit.summary()
        local_step_mismatch = audit_summary["successful_steps"] != args.resume_from_step
        mismatch = torch.tensor(int(local_step_mismatch), dtype=torch.int32, device=device)
        supervised_count = torch.tensor(audit_summary["supervised_tokens"], dtype=torch.int64, device=device)
        if distributed:
            dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
            dist.all_reduce(supervised_count, op=dist.ReduceOp.SUM)
        expected_supervised = meta_data.get("loop_state", {}).get("cumulative_data_metrics", {}).get("supervised_tokens")
        if mismatch.item() or expected_supervised != int(supervised_count.item()):
            raise ValueError("Exposure audit rows do not match the resumed checkpoint's successful updates.")

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# The horizon was resolved from model shapes before allocating fresh weights.
print0(f"{horizon_label}: {num_iterations:,}")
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
        progress = decay_fraction(args.lr_decay, (num_iterations - it) / warmdown_iters)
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
validation_protocol = BASE_VALIDATION_PROTOCOL
legacy_validation = resuming and meta_data.get("validation_protocol") != validation_protocol
# Preserve the old metric's identity if interrupted before the first v2
# validation. The first v2 score then replaces the old best protocol.
checkpoint_validation_protocol = meta_data.get("validation_protocol") if legacy_validation else validation_protocol
checkpoint_validation_fingerprint = (meta_data.get("validation_data_fingerprint") if legacy_validation
                                     else validation_data_fingerprint)
validation_details = meta_data.get("validation_details") if resuming else None
if not resuming:
    step = 0
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # cumulative measured training time across launches
    total_overflows = 0
    cumulative_data_metrics = {}
    source_supervised_tokens = {}
    domain_supervised_tokens = {}
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = float("inf") if legacy_validation else loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]
    total_overflows = loop_state.get("total_overflows", 0)
    cumulative_data_metrics = loop_state.get("cumulative_data_metrics", {})
    source_supervised_tokens = loop_state.get("source_supervised_tokens", {})
    domain_supervised_tokens = loop_state.get("domain_supervised_tokens", {})

# Gradient accumulation was validated before optimizer and data initialization.
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
DATA_METRIC_NAMES = (
    "documents_read", "documents_accepted", "documents_packed", "documents_cropped",
    "cropped_tokens", "input_tokens", "supervised_tokens", "boundary_targets_masked",
    "input_bos_tokens", "target_bos_tokens", "padding_tokens", "rejected_rows_during_batch",
)

first_step = step
resume_terminal_work = bool(
    resuming and step == num_iterations
    and meta_data.get("optimization_run", {}).get("status") in ("signal_stopped", "budget_stopped")
    and not meta_data.get("optimization_run", {}).get("terminal_work_complete", False)
)
final_evaluation_complete = bool(
    resuming and meta_data.get("optimization_run", {}).get("final_evaluation_complete", False)
)
last_checkpoint_saved_step = step if resuming else None
last_checkpoint_saved_at = time.monotonic()
if resuming and step < num_iterations and meta_data.get("best_validation_metric") is not None:
    # The checkpoint can commit before the atomic label update is published.
    publish_checkpoint_labels(checkpoint_dir, step, best_metric=meta_data["best_validation_metric"])
if resuming and args.save_every_seconds > 0:
    saved_wall_time = meta_data.get("checkpoint_saved_wall_time")
    if isinstance(saved_wall_time, (int, float)) and math.isfinite(saved_wall_time):
        elapsed_since_save = max(0.0, time.time() - saved_wall_time)
        last_checkpoint_saved_at -= min(args.save_every_seconds, elapsed_since_save)
first_timing_report = first_step + args.timing_warmup_steps + 1
training_window = TrainingStepWindow(args.timing_warmup_steps)
steady_steps = 0
steady_seconds = 0.0
max_observed_step_seconds = args.budget_expected_step_seconds
memory_components = None
budget_guard = None
if args.gpu_budget_hours is not None:
    if args.budget_expected_step_seconds <= 0:
        parser.error("--gpu-budget-hours requires a positive --budget-expected-step-seconds from a local preflight")
    charged_seconds = (args.budget_spent_gpu_hours or 0.0) * 3600
    charged_seconds += (time.monotonic() - launch_started) * ddp_world_size
    if charged_seconds >= args.gpu_budget_hours * 3600:
        raise RuntimeError("GPU campaign budget was exhausted during initialization; no new training step was started")
    budget_guard = BudgetGuard(
        args.gpu_budget_hours * 3600, spent_gpu_seconds=charged_seconds,
        gpu_count=ddp_world_size, reserve_seconds=args.budget_reserve_seconds,
    )

local_topology = local_device_topology(ddp_rank, ddp_local_rank, device)
topology = [None] * ddp_world_size
if distributed:
    dist.all_gather_object(topology, local_topology)
else:
    topology[0] = local_topology
run_recorder = None
run_identity_status = [None]
if master_process:
    try:
        prior_run_id = meta_data.get("run_identity", {}).get("run_id") if resuming else None
        train_config_digest = hashlib.sha256(json.dumps(
            dataloader_state_dict["config"], sort_keys=True, default=str,
        ).encode("utf-8")).hexdigest()
        run_recorder = RunRecorder(
            checkpoint_dir, "base", source_root=Path(__file__).resolve().parents[1],
            run_id=prior_run_id,
            effective_config={
                "device_type": device_type, "world_size": ddp_world_size,
                "device_batch_size": args.device_batch_size,
                "total_batch_size": total_batch_size, "max_seq_len": args.max_seq_len,
                "compute_dtype": str(precision.dtype), "fp8": bool(args.fp8),
                "fp8_recipe": args.fp8_recipe, "attention_backend": backend,
                "num_iterations": num_iterations, "train_context_len": model.config.sequence_len,
                "model_tag": output_dirname,
            },
            data_fingerprints={"train_config_sha256": train_config_digest,
                               "validation": validation_data_fingerprint,
                               "campaign_dataset_sha256": os.environ.get("NANOCHAT_DATASET_SHA256")},
            tokenizer_sha256=tokenizer_sha256(tokenizer),
            source_checkpoint={"step": args.resume_from_step,
                               "checkpoint_id": meta_data.get("checkpoint_id")}
            if resuming else None,
            topology=topology,
        )
        if resuming:
            run_recorder.log("resumed", step=step,
                             source_checkpoint=meta_data.get("checkpoint_id"))
        run_identity_status[0] = ({"run_id": run_recorder.run_id,
                                   "attempt_id": run_recorder.attempt_id}, None)
    except Exception as error:
        run_identity_status[0] = (None, f"{type(error).__name__}: {error}")
if distributed:
    dist.broadcast_object_list(run_identity_status, src=0)
run_identity, run_identity_error = run_identity_status[0]
if run_identity_error:
    raise RuntimeError(f"Cannot initialize Base run record: {run_identity_error}")


def log_run_event(event, *, step, **fields):
    error_status = [None]
    if master_process:
        try:
            run_recorder.log(event, step=step, **fields)
        except Exception as error:
            error_status[0] = f"{type(error).__name__}: {error}"
    if distributed:
        dist.broadcast_object_list(error_status, src=0)
    if error_status[0]:
        raise RuntimeError(f"Base run record write failed: {error_status[0]}")

def budget_snapshot(status, *, reserve_save=False):
    if budget_guard is None:
        return None
    snapshot = budget_guard.snapshot(completed_steps=step, budget_stopped=status == "budget_stopped")
    snapshot["schedule_complete"] = status == "complete"
    if reserve_save:
        # Charge the entire save allowance before the write. A crash during
        # checkpoint publication cannot cause the next launch to undercount it.
        snapshot["used_gpu_seconds"] = min(
            snapshot["total_gpu_seconds"],
            snapshot["used_gpu_seconds"] + args.budget_reserve_seconds * ddp_world_size,
        )
        snapshot["remaining_gpu_seconds"] = max(
            0.0, snapshot["total_gpu_seconds"] - snapshot["used_gpu_seconds"]
        )
    return snapshot


def _persist_budget_ledger_master(status, *, reserve_save=False):
    snapshot = budget_snapshot(status, reserve_save=reserve_save)
    if snapshot is None:
        return
    ledger_path = Path(checkpoint_dir) / "budget_ledger.json"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path = ledger_path.with_suffix(".json.tmp")
    staged_path.write_text(json.dumps({
        **snapshot,
        "status": status,
        "eligible_for_full_schedule_ranking": status == "complete",
    }, indent=2) + "\n", encoding="utf-8")
    os.replace(staged_path, ledger_path)


def persist_budget_ledger(status, *, reserve_save=False):
    if budget_guard is None:
        return
    error_status = [None]
    if master_process:
        try:
            _persist_budget_ledger_master(status, reserve_save=reserve_save)
        except Exception as error:
            error_status[0] = f"{type(error).__name__}: {error}"
    if distributed:
        dist.broadcast_object_list(error_status, src=0)
    if error_status[0]:
        raise RuntimeError(f"Base budget ledger write failed: {error_status[0]}")
train_profiler = (
    TrainingStepProfiler(Path(args.train_profile_dir) / f"rank{ddp_rank}",
                         active_steps=args.train_profile_steps, use_cuda=device_type == "cuda")
    if args.train_profile_dir else None
)
phase_profiler = (
    TrainingPhaseProfiler(Path(args.train_profile_dir) / f"rank{ddp_rank}",
                          rank=ddp_rank, attempt_id=run_identity["attempt_id"],
                          device=device, max_train_step=first_step + args.train_profile_steps)
    if args.train_profile_dir else None
)
profile_started = False
profile_closed = False
report_timings(step, phase_seconds)

# Restore per-rank PyTorch RNG after model, optimizer, and data initialization.
# The data loader has its own saved shuffle state; this covers model operations
# that use the global CPU/CUDA generators after a checkpoint is resumed.
if resuming:
    saved_rng_states = meta_data.get("loop_state", {}).get("torch_rng_states")
    if saved_rng_states is not None:
        if len(saved_rng_states) != ddp_world_size:
            raise ValueError("Checkpoint RNG rank count differs from the current world size.")
        rank_rng = saved_rng_states[ddp_rank]
        torch.set_rng_state(torch.tensor(rank_rng["cpu"], dtype=torch.uint8))
        if device_type == "cuda":
            if rank_rng.get("cuda") is None:
                raise ValueError("Checkpoint is missing CUDA RNG state for this rank.")
            torch.cuda.set_rng_state(torch.tensor(rank_rng["cuda"], dtype=torch.uint8), device)
    else:
        print0("Checkpoint has no global PyTorch RNG snapshot; continuation is not an exact RNG replay.")

# Go!
while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    signal_stopped = stop_requested_across_ranks(
        stop_signals.requested, device=device, distributed=distributed,
    )
    budget_stopped = False
    if budget_guard is not None:
        expected_seconds = 0.0 if last_step else max_observed_step_seconds
        stop_choice = [not budget_guard.can_start_step(expected_seconds) if master_process else None]
        if distributed:
            dist.broadcast_object_list(stop_choice, src=0)
        budget_stopped = bool(stop_choice[0])
    save_now = step != last_checkpoint_saved_step and not (signal_stopped and step == first_step) and (
        last_step or budget_stopped or signal_stopped
        or (step > 0 and args.save_every > 0 and step % args.save_every == 0)
        or (step > 0 and args.save_every_seconds > 0 and checkpoint_timer_due_on_primary(
            time.monotonic() - last_checkpoint_saved_at, args.save_every_seconds,
            device=device, distributed=distributed,
        ))
    )
    run_status = "signal_stopped" if signal_stopped else (
        "budget_stopped" if budget_stopped else ("complete" if last_step else "in_progress")
    )
    # A budget abort publishes the last completed update first. Scheduled
    # quality work is skipped because the hard campaign cap takes priority.
    # The checkpoint was written after all evaluations at this step. Repeating
    # them on resume could consume RNG and break continuation.
    already_evaluated = resuming and step == first_step and not resume_terminal_work
    eval_now = (args.eval_every > 0 and not (budget_stopped or signal_stopped or already_evaluated)
                and (last_step or (not args.eval_final_only and step % args.eval_every == 0)))
    val_improved = False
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
        validation_span = phase_profiler.start("eval_validation", step) if phase_profiler else None
        if args.train_profile_dir:
            synchronize()
            validation_started = time.perf_counter()
        first_validation = "first_validation" not in phase_seconds
        compile_before_validation = compile_timer.seconds
        with measure_phase("first_validation") if first_validation else nullcontext():
            model.eval()
            val_loader = build_val_loader()
            eval_steps = args.eval_tokens // world_tokens_per_fwdbwd
            try:
                with disable_fp8(model):
                    validation_details = evaluate_bpb(
                        model, val_loader, eval_steps, token_bytes,
                        reset_document_positions=args.reset_document_positions, return_details=True,
                    )
                val_bpb = validation_details["bpb"]
                checkpoint_validation_protocol = validation_protocol
                checkpoint_validation_fingerprint = validation_data_fingerprint
            finally:
                val_loader.close()
                model.train()
        if validation_span is not None:
            phase_profiler.finish(validation_span)
        if args.train_profile_dir:
            synchronize()
            report_timings(step, {"validation": time.perf_counter() - validation_started})
        if first_validation:
            timings = {"first_validation": phase_seconds["first_validation"]}
            if args.profile_compile:
                timings["first_validation_compile"] = compile_timer.seconds - compile_before_validation
            report_timings(step, timings)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f} | "
               f"Unique documents: {validation_details['unique_documents']} | "
               f"Scored bytes: {validation_details['scored_bytes']}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
            val_improved = True
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        if last_step:
            final_evaluation_complete = True

    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and not budget_stopped and not signal_stopped and not already_evaluated and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        core_span = phase_profiler.start("eval_core", step) if phase_profiler else None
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
        if core_span is not None:
            phase_profiler.finish(core_span)

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and master_process and not budget_stopped and not signal_stopped and not already_evaluated and (last_step or (step > 0 and step % args.sample_every == 0)):
        sample_span = phase_profiler.start("eval_sample", step) if phase_profiler else None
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
        if sample_span is not None:
            phase_profiler.finish(sample_span)

    # An eligible new best must be retained at the exact evaluated weights.
    if val_improved and step != last_checkpoint_saved_step:
        save_now = True
    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    if save_now:
        save_span = phase_profiler.start("checkpoint_save", step) if phase_profiler else None
        best_validation_metric = {
            "name": "val_bpb", "value": val_bpb, "direction": "min",
            "protocol": {
                "validation_protocol": validation_protocol,
                "validation_data_fingerprint": validation_data_fingerprint,
                "eval_steps": args.eval_tokens // world_tokens_per_fwdbwd,
                "reset_document_positions": args.reset_document_positions,
                "tokenizer_sha256": tokenizer_sha256(tokenizer),
            },
        } if val_improved else None
        # x and y are already prefetched. Each rank saves the state that replays its current batch.
        if ddp_world_size > 1:
            dataloader_states = [None] * ddp_world_size if master_process else None
            dist.gather_object(dataloader_state_dict, dataloader_states, dst=0)
        else:
            dataloader_states = [dataloader_state_dict]
        local_rng_state = {
            "cpu": torch.get_rng_state().tolist(),
            "cuda": torch.cuda.get_rng_state(device).tolist() if device_type == "cuda" else None,
        }
        if distributed:
            torch_rng_states = [None] * ddp_world_size if master_process else None
            dist.gather_object(local_rng_state, torch_rng_states, dst=0)
        else:
            torch_rng_states = [local_rng_state]
        persist_budget_ledger(run_status, reserve_save=True)
        if args.train_profile_dir:
            synchronize()
            checkpoint_save_started = time.perf_counter()
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            optimizer.state_dict(), # optimizer state
            { # metadata saved as json
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "validation_data_fingerprint": checkpoint_validation_fingerprint,
                "validation_protocol": checkpoint_validation_protocol,
                "validation_details": validation_details,
                "best_validation_metric": best_validation_metric,
                "campaign_dataset_sha256": os.environ.get("NANOCHAT_DATASET_SHA256"),
                **model_config_binding,
                "precision_policy": precision.as_dict(),
                "hardware_peaks": gpu_peaks,
                "model_init_seed": args.model_seed,
                "base_lr_scale": batch_lr_scale,
                "optimizer_group_initial_lrs": optimizer_group_initial_lrs,
                "optimizer_lr_policy": optimizer_lr_policy,
                "context_policy": {
                    "train_context_len": model.config.sequence_len,
                    "validated_context_len": None,
                },
                "training_schedule": {
                    "num_iterations": num_iterations,
                    "total_batch_size": total_batch_size,
                    "grad_accum_steps": grad_accum_steps,
                    "warmup_steps": args.warmup_steps,
                    "warmdown_ratio": args.warmdown_ratio,
                    "final_lr_frac": args.final_lr_frac,
                    "weight_decay_scaled": weight_decay_scaled,
                    "model_seed": args.model_seed,
                    "data_shuffle_seed": args.data_shuffle_seed,
                },
                "optimization_run": {
                    "status": run_status,
                    "eligible_for_full_schedule_ranking": bool(last_step and eval_now and val_bpb is not None),
                    "final_evaluation_complete": bool(last_step and eval_now and val_bpb is not None),
                    "terminal_work_complete": bool(last_step and not budget_stopped and not signal_stopped),
                    "budget": (
                        budget_snapshot(run_status, reserve_save=True)
                        if budget_guard is not None else None
                    ),
                },
                "user_config": user_config, # inputs to the training script
                "run_identity": run_identity,
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "training_policy": {
                    "compute_dtype": str(precision.dtype),
                    "precision": precision.as_dict(),
                    "fp8_preflight": fp8_preflight_report,
                    "attention_backend": backend,
                    "max_grad_norm": args.max_grad_norm,
                    "independent_documents": args.independent_documents,
                    "reset_document_positions": args.reset_document_positions,
                    "target_weighting": "global_valid_token",
                    "exposure_audit": bool(exposure_audit),
                },
                "amp_scaler": scaler.state_dict() if scaler is not None else None,
                "dataloader": {
                    "states": dataloader_states,
                },
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                    "total_overflows": total_overflows,
                    "cumulative_data_metrics": cumulative_data_metrics,
                    "source_supervised_tokens": source_supervised_tokens,
                    "domain_supervised_tokens": domain_supervised_tokens,
                    "torch_rng_states": torch_rng_states,
                },
            },
            rank=ddp_rank,
            tokenizer=tokenizer,
            tokenizer_verified=tokenizer_verified,
        )
        publish_checkpoint_labels(
            checkpoint_dir, step,
            best_metric=best_validation_metric,
            replace_best_protocol=legacy_validation,
            final=bool(last_step and not budget_stopped and not signal_stopped),
        )
        if save_span is not None:
            phase_profiler.finish(save_span)
        if args.train_profile_dir:
            synchronize()
            report_timings(step, {"checkpoint_save": time.perf_counter() - checkpoint_save_started})
        last_checkpoint_saved_step = step
        last_checkpoint_saved_at = time.monotonic()
        log_run_event("checkpoint", step=step, checkpoint_dir=checkpoint_dir,
                      status=run_status)
        persist_budget_ledger(run_status)

    # A terminal update may have been saved before its quality work ran. Finish
    # only its metadata; the published model/optimizer files and ID stay intact.
    if last_step and resuming and not save_now and not budget_stopped and not signal_stopped:
        finalization_span = phase_profiler.start("checkpoint_finalize", step) if phase_profiler else None
        if resume_terminal_work:
            local_rng_state = {
                "cpu": torch.get_rng_state().tolist(),
                "cuda": torch.cuda.get_rng_state(device).tolist() if device_type == "cuda" else None,
            }
            if distributed:
                final_rng_states = [None] * ddp_world_size if master_process else None
                dist.gather_object(local_rng_state, final_rng_states, dst=0)
            else:
                final_rng_states = [local_rng_state]
            finalize_base_checkpoint(
                checkpoint_dir, step, checkpoint_id=meta_data["checkpoint_id"],
                evaluation={
                    "val_bpb": val_bpb,
                    "validation_data_fingerprint": checkpoint_validation_fingerprint,
                    "validation_protocol": checkpoint_validation_protocol,
                    "validation_details": validation_details,
                },
                loop_updates={"min_val_bpb": min_val_bpb, "torch_rng_states": final_rng_states},
                final_evaluation_complete=final_evaluation_complete,
                budget=budget_snapshot(run_status) if budget_guard is not None else None,
                finalized_by=run_identity,
            )
        publish_checkpoint_labels(
            checkpoint_dir, step,
            best_metric={
                "name": "val_bpb", "value": val_bpb, "direction": "min",
                "protocol": {
                    "validation_protocol": validation_protocol,
                    "validation_data_fingerprint": validation_data_fingerprint,
                    "eval_steps": args.eval_tokens // world_tokens_per_fwdbwd,
                    "reset_document_positions": args.reset_document_positions,
                    "tokenizer_sha256": tokenizer_sha256(tokenizer),
                },
            } if val_improved or (final_evaluation_complete and not legacy_validation) else None,
            replace_best_protocol=legacy_validation, final=True,
        )
        if finalization_span is not None:
            phase_profiler.finish(finalization_span)
        if resume_terminal_work:
            log_run_event("checkpoint_finalized", step=step, checkpoint_dir=checkpoint_dir)
            persist_budget_ledger(run_status)

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step or budget_stopped or signal_stopped:
        break

    # Evaluation and periodic checkpointing can consume the reserve. Recheck
    # after those operations before starting any new accumulation window.
    if budget_guard is not None:
        stop_choice = [not budget_guard.can_start_step(max_observed_step_seconds) if master_process else None]
        if distributed:
            dist.broadcast_object_list(stop_choice, src=0)
        if stop_choice[0]:
            continue

    # A signal received during evaluation or saving is observed before the
    # next accumulation window. Every rank enters the same collective.
    if stop_requested_across_ranks(
        stop_signals.requested, device=device, distributed=distributed,
    ):
        continue

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    first_step_of_run = step == first_step
    if train_profiler is not None and not profile_started and step - first_step >= args.timing_warmup_steps:
        train_profiler.start()
        profile_started = True
    synchronize()
    compile_before_step = compile_timer.seconds
    t0 = time.perf_counter()
    if max_window_retries:
        window_start_state = copy.deepcopy(dataloader_state_dict)
        cpu_rng_before_window = torch.get_rng_state()
        cuda_rng_before_window = torch.cuda.get_rng_state(device) if device_type == "cuda" else None
    # Backpropagate a nominal per-token mean, then correct for ignored targets
    # over the complete accumulation window. The optimizer averages gradients
    # across ranks, so nominal_global / actual_global yields equal weight for
    # every valid target even when document boundaries make counts unequal.
    nominal_local_targets = grad_accum_steps * tokens_per_fwdbwd
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    window_audit_attempts = []
    for attempt in range(max_window_retries + 1):
        if attempt:
            # The state replays the first unconsumed batch of this window. This
            # also reconstructs its prefetched successor in the same order.
            reload_error = None
            try:
                train_loader.close()
                train_loader = make_train_loader(window_start_state)
                x, y, dataloader_state_dict, document_ids = next_train_batch()
            except Exception as error:
                reload_error = f"{type(error).__name__}: {error}"
            raise_if_distributed_loader_error(
                reload_error, f"Base dataloader retry failed at step {step}",
            )
            torch.set_rng_state(cpu_rng_before_window)
            if cuda_rng_before_window is not None:
                torch.cuda.set_rng_state(cuda_rng_before_window, device)
        model.zero_grad(set_to_none=True)
        window_nats = torch.zeros((), dtype=torch.float64, device=device)
        window_targets = torch.zeros((), dtype=torch.int64, device=device)
        window_data_metrics = {}
        window_loader_timing = {}
        window_source_tokens = {}
        window_domain_tokens = {}
        window_packed_refs_by_micro = []
        window_read_refs_by_micro = []
        window_loader_error = None
        for micro_step in range(grad_accum_steps):
            for name, value in dataloader_state_dict.get("profile_timing", {}).items():
                window_loader_timing[name] = window_loader_timing.get(name, 0.0) + value
            for name, value in dataloader_state_dict.get("batch_metrics", {}).items():
                if isinstance(value, int):
                    window_data_metrics[name] = window_data_metrics.get(name, 0) + value
            if args.track_packed_refs:
                packed_refs = dataloader_state_dict.get("packed_refs", ())
                if exposure_audit is not None:
                    window_packed_refs_by_micro.append(packed_refs)
                    window_read_refs_by_micro.append(dataloader_state_dict.get("read_refs", ()))
                for packed_ref in packed_refs:
                    source = packed_ref.get("source_id") or packed_ref["file"]
                    domain = packed_ref.get("domain") or "unlabeled"
                    window_source_tokens[source] = (
                        window_source_tokens.get(source, 0) + packed_ref["supervised_tokens"]
                    )
                    window_domain_tokens[domain] = (
                        window_domain_tokens.get(domain, 0) + packed_ref["supervised_tokens"]
                    )
            try:
                forward_span = phase_profiler.start("train_forward", step + 1) if phase_profiler else None
                with (torch.profiler.record_function("nanochat.train.forward")
                      if args.train_profile_dir else nullcontext()):
                    if document_ids is None:
                        loss_sum = model(x, y, loss_reduction="sum", **mtp_options)
                    else:
                        loss_sum = model(x, y, loss_reduction="sum", document_ids=document_ids,
                                         reset_document_positions=args.reset_document_positions, **mtp_options)
                if forward_span is not None:
                    phase_profiler.finish(forward_span)
                window_nats += loss_sum.detach().to(torch.float64)
                window_targets += (y != -1).sum()
                loss = loss_sum / nominal_local_targets
                backward_span = phase_profiler.start("train_backward", step + 1) if phase_profiler else None
                with (torch.profiler.record_function("nanochat.train.backward")
                      if args.train_profile_dir else nullcontext()):
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                if backward_span is not None:
                    phase_profiler.finish(backward_span)
            except Exception as error:
                window_loader_error = f"{type(error).__name__}: {error}"
                break
            try:
                x, y, dataloader_state_dict, document_ids = next_train_batch() # prefetch while the GPU is busy
            except Exception as error:
                window_loader_error = f"{type(error).__name__}: {error}"
                break
        raise_if_distributed_loader_error(
            window_loader_error, f"Base accumulation failed at step {step}",
        )
        if exposure_audit is not None:
            window_audit_attempts.append({
                "read_refs_by_microbatch": window_read_refs_by_micro,
                "packed_refs_by_microbatch": window_packed_refs_by_micro,
            })
        if distributed:
            dist.all_reduce(window_nats, op=dist.ReduceOp.SUM)
            dist.all_reduce(window_targets, op=dist.ReduceOp.SUM)
        valid_targets = int(window_targets.item())
        if valid_targets == 0:
            model.zero_grad(set_to_none=True)
            raise ValueError("Base training accumulation window has zero valid targets across all ranks.")
        metric_values = torch.tensor(
            [window_data_metrics.get(name, 0) for name in DATA_METRIC_NAMES],
            dtype=torch.int64, device=device,
        )
        if distributed:
            dist.all_reduce(metric_values, op=dist.ReduceOp.SUM)
        if int(metric_values[DATA_METRIC_NAMES.index("supervised_tokens")].item()) != valid_targets:
            raise ValueError("Dataloader supervised-token metrics disagree with final Base targets.")
        if args.track_packed_refs:
            local_maps = (window_source_tokens, window_domain_tokens)
            source_maps = [None] * ddp_world_size if distributed else [local_maps]
            if distributed:
                dist.all_gather_object(source_maps, local_maps)
            if sum(sum(source_map.values()) for source_map, _ in source_maps) != valid_targets:
                raise ValueError("Packed source token totals disagree with final Base targets.")
        valid_scale = (ddp_world_size * nominal_local_targets) / valid_targets
        if valid_scale != 1.0:
            for param in orig_model.parameters():
                if param.grad is not None:
                    param.grad.mul_(valid_scale)
        if scaler is not None:
            scaler.unscale_(optimizer)
        if scaler is not None:
            # The overflow decision must be identical on all ranks. A failed
            # attempt never advances the data or learning-rate progress.
            overflow = False
            for found_inf in scaler._found_inf_per_device(optimizer).values():
                if distributed:
                    dist.all_reduce(found_inf, op=dist.ReduceOp.MAX)
                overflow |= bool(found_inf.item())
            if overflow:
                total_overflows += 1
                scaler.update()
                if attempt == max_window_retries:
                    model.zero_grad(set_to_none=True)
                    raise RuntimeError("Base FP16 overflow persisted after whole-window retries.")
                continue
            update_probe = (capture_update_probe(optimizer) if (step + 1) % 100 == 0 else None)
            optimizer_span = phase_profiler.start("optimizer_and_communication", step + 1) if phase_profiler else None
            with (torch.profiler.record_function("nanochat.train.optimizer_and_communication")
                  if args.train_profile_dir else nullcontext()):
                scaler.step(optimizer)
            if optimizer_span is not None:
                phase_profiler.finish(optimizer_span)
            scaler.update()
        else:
            update_probe = (capture_update_probe(optimizer) if (step + 1) % 100 == 0 else None)
            optimizer_span = phase_profiler.start("optimizer_and_communication", step + 1) if phase_profiler else None
            with (torch.profiler.record_function("nanochat.train.optimizer_and_communication")
                  if args.train_profile_dir else nullcontext()):
                optimizer.step()
            if optimizer_span is not None:
                phase_profiler.finish(optimizer_span)
        update_probe_stats = summarize_update_probe(update_probe) if update_probe is not None else None
        if update_probe_stats is not None:
            bad_update = torch.tensor(int(not update_probe_stats["all_finite"]), device=device)
            if distributed:
                dist.all_reduce(bad_update, op=dist.ReduceOp.MAX)
            if bad_update.item():
                raise RuntimeError("Sampled parameter became nonfinite after update; restart from the previous checkpoint")
        fp8_scale_stats = None
        if args.fp8 and (step + 1) % 100 == 0:
            from nanochat.fp8 import tensorwise_scale_diagnostics
            fp8_scale_stats = []
            for name, module in orig_model.named_modules():
                if "Float8" not in type(module).__name__:
                    continue
                fp8_scale_stats.append({
                    "module": name,
                    **tensorwise_scale_diagnostics(module.weight, torch.float8_e4m3fn),
                })
                if len(fp8_scale_stats) == 2:
                    break
            bad_scale = torch.tensor(int(not fp8_scale_stats or any(
                item["input_nonfinite"] or item["nonfinite_quantized"] or
                not item["scale_finite_positive"] for item in fp8_scale_stats
            )), device=device)
            if distributed:
                dist.all_reduce(bad_scale, op=dist.ReduceOp.MAX)
            if bad_scale.item():
                raise RuntimeError("Sampled FP8 weight Scale is invalid after update; restart from the previous checkpoint")
        break
    if device_type == "cuda" and memory_components is None:
        memory_components = training_memory_components(orig_model, optimizer, device)
    model.zero_grad(set_to_none=True)
    if exposure_audit is not None:
        audit_step_error = None
        try:
            exposure_audit.record_step(
                step, window_packed_refs_by_micro, attempts=window_audit_attempts,
            )
        except Exception as error:
            audit_step_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
        if distributed:
            audit_step_errors = [None] * ddp_world_size
            dist.all_gather_object(audit_step_errors, audit_step_error)
            if any(audit_step_errors):
                raise RuntimeError(f"Exposure audit write failed: {audit_step_errors}")
        elif audit_step_error:
            raise RuntimeError(f"Exposure audit write failed: {audit_step_error}")
    for name, value in zip(DATA_METRIC_NAMES, metric_values.tolist()):
        cumulative_data_metrics[name] = cumulative_data_metrics.get(name, 0) + value
    if args.track_packed_refs:
        for source_map, domain_map in source_maps:
            for source, value in source_map.items():
                source_supervised_tokens[source] = source_supervised_tokens.get(source, 0) + value
            for domain, value in domain_map.items():
                domain_supervised_tokens[domain] = domain_supervised_tokens.get(domain, 0) + value
    train_loss_f = (window_nats / window_targets).item()
    synchronize()
    dt = time.perf_counter() - t0
    step_compile_seconds = compile_timer.seconds - compile_before_step
    if step_compile_seconds == 0 and step - first_step >= args.timing_warmup_steps:
        max_observed_step_seconds = max(max_observed_step_seconds, dt * 1.25)
    training_window.record_step(dt, compiled=step_compile_seconds > 0)
    if train_profiler is not None and profile_started and not profile_closed:
        train_profiler.step()
        if train_profiler.completed_steps >= args.train_profile_steps + 1:
            train_profiler.close()
            profile_closed = True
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
    supervised_tok_per_sec = int(valid_targets / dt)
    mfu = modeled_utilization_percent(
        num_flops_per_token * total_batch_size, dt,
        gpu_peak_flops * ddp_world_size if gpu_peak_flops is not None else None,
    )
    mfu_text = f"{mfu:.2f}" if mfu is not None else "N/A"
    if steady_steps:
        remaining_steps = num_iterations - step - 1
        eta_seconds = remaining_steps * steady_seconds / steady_steps
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    read_epoch = dataloader_state_dict["epoch"] # last refilled document, not every document in the packed batch
    read_position = f"{read_epoch} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    cache_stats = dataloader_state_dict.get("row_group_cache_stats", {})
    learning_rates = [group["lr"] for group in optimizer.param_groups]
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | input tok/sec: {tok_per_sec:,} | valid tok/sec: {supervised_tok_per_sec:,} | mfu: {mfu_text} | read epoch: {read_position} | total time: {total_training_time/60:.2f}m{eta_str}")
    if step == first_step or (step + 1) % 100 == 0 or step + 1 == num_iterations:
        print0(f"[BASE] Update {step + 1}/{num_iterations} | LR multiplier {lrm:.8g} | "
               f"Group LR {', '.join(f'{rate:.8g}' for rate in learning_rates)}")
    if (step + 1) % 100 == 0:
        log_data = {
            "step": step + 1,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/valid_targets": valid_targets,
            "train/valid_tok_per_sec": supervised_tok_per_sec,
            "train/fp16_overflows": total_overflows,
            "data/input_tokens": cumulative_data_metrics.get("input_tokens", 0),
            "data/supervised_tokens": cumulative_data_metrics.get("supervised_tokens", 0),
            "data/cropped_tokens": cumulative_data_metrics.get("cropped_tokens", 0),
            "data/documents_packed": cumulative_data_metrics.get("documents_packed", 0),
            "data/rejected_rows": cumulative_data_metrics.get("rejected_rows_during_batch", 0),
            "train/mfu": mfu,
            "train/read_epoch": read_epoch,
        }
        if optimizer.last_step_stats is not None:
            log_data.update({
                "train/global_grad_norm": optimizer.last_step_stats["global_grad_norm"],
                "train/grad_clip_coefficient": optimizer.last_step_stats["clip_coefficient"],
            })
        if update_probe_stats is not None:
            log_data["train/sample_update_ratios"] = {
                str(group["group_index"]): group["update_ratio"]
                for group in update_probe_stats["groups"]
            }
        if fp8_scale_stats is not None:
            log_data["train/fp8_weight_scale_samples"] = fp8_scale_stats
        if cache_stats:
            cache_values = torch.tensor(
                [cache_stats.get(name, 0) for name in ("hits", "misses", "evictions", "bytes")],
                dtype=torch.int64, device=device,
            )
            if distributed:
                dist.all_reduce(cache_values, op=dist.ReduceOp.SUM)
            cache_hits, cache_misses, cache_evictions, cache_bytes = cache_values.tolist()
            cache_lookups = cache_hits + cache_misses
            log_data.update({
                "data/row_group_cache_hits": cache_hits,
                "data/row_group_cache_misses": cache_misses,
                "data/row_group_cache_evictions": cache_evictions,
                "data/row_group_cache_hit_rate": cache_hits / cache_lookups if cache_lookups else 0.0,
                "data/row_group_cache_bytes": cache_bytes,
            })
        if args.track_packed_refs:
            log_data["data/domain_supervised_tokens"] = dict(domain_supervised_tokens)
        wandb_run.log(log_data)

    # state update
    step += 1
    log_run_event(
        "update", step=step, valid_targets=valid_targets,
        loss_nats_sum=window_nats.item(), loss_target_count=valid_targets,
        lr_multiplier=lrm, learning_rates=learning_rates,
        fp16_overflows=total_overflows,
        gradient_stats=optimizer.last_step_stats if step % 100 == 0 else None,
        parameter_update_probe=update_probe_stats,
        fp8_weight_scale_samples=fp8_scale_stats,
        step_seconds=dt, nominal_tokens=total_batch_size,
        loader_timing_s=window_loader_timing if args.train_profile_dir else None,
    )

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
if train_profiler is not None and not profile_closed:
    train_profiler.close()
    if not profile_started:
        print0("Training-step profile was not collected: the run ended before the warmup boundary.")
if phase_profiler is not None:
    if distributed:
        dist.barrier()
    profile_error = [None]
    if master_process:
        try:
            summary_path = write_phase_summary(
                args.train_profile_dir,
                [Path(args.train_profile_dir) / f"rank{rank}" /
                 f"phases-{run_identity['attempt_id']}.jsonl"
                 for rank in range(ddp_world_size)],
                attempt_id=run_identity["attempt_id"],
            )
            print0(f"Base phase profile: {summary_path}")
        except Exception as error:
            profile_error[0] = f"{type(error).__name__}: {error}"
    if distributed:
        dist.broadcast_object_list(profile_error, src=0)
    if profile_error[0]:
        raise RuntimeError(f"Base phase profile summary failed: {profile_error[0]}")
summary = {"step": step, "total_training_time": total_training_time}
summary["optimization_run/status"] = run_status
summary["optimization_run/eligible_for_full_schedule_ranking"] = run_status == "complete" and final_evaluation_complete
summary["optimization_run/final_evaluation_complete"] = final_evaluation_complete
if budget_guard is not None:
    summary["optimization_run/budget"] = {
        **budget_guard.snapshot(completed_steps=step, budget_stopped=budget_stopped),
        "schedule_complete": run_status == "complete",
    }
summary["train/fp16_overflows"] = total_overflows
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
    if memory_components is not None:
        keys = ("parameter_bytes", "gradient_bytes", "optimizer_state_bytes",
                "live_allocated_bytes", "other_live_allocated_bytes")
        maxima = max_across_ranks([memory_components[key] or 0 for key in keys])
        components = dict(zip(keys, [int(value) for value in maxima]))
        summary["memory/live_components_at_first_update_bytes"] = components
        summary["memory/live_components_are_per_rank_maxima"] = True
        print0("Live CUDA storage after first update (per-component rank maxima): "
               + ", ".join(f"{key}={components[key] / mib:.2f}MiB" for key in keys))
print0(f"Cumulative measured training time: {total_training_time/60:.2f}m")
if exposure_audit is not None:
    summary["data/exposure_audit"] = exposure_audit.summary()
    exposure_audit.close()
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
wandb_run.log(summary)
final_record_error = [None]
if master_process and budget_guard is not None:
    try:
        # A sidecar records an immediate abort on resume even when no new update
        # exists to publish at a new checkpoint step.
        record_dir = Path(checkpoint_dir) / "run_records"
        record_dir.mkdir(parents=True, exist_ok=True)
        record_name = f"run_{time.time_ns()}_{os.getpid()}.json"
        record_path = record_dir / record_name
        staged_path = record_dir / (record_name + ".tmp")
        staged_path.write_text(json.dumps({
            "step": step,
            "checkpoint_saved_this_launch": bool(save_now),
            "training_schedule": {"num_iterations": num_iterations, "total_batch_size": total_batch_size},
            "optimization_run": {
                "status": summary["optimization_run/status"],
                "eligible_for_full_schedule_ranking": summary["optimization_run/eligible_for_full_schedule_ranking"],
                "final_evaluation_complete": summary["optimization_run/final_evaluation_complete"],
                "budget": summary["optimization_run/budget"],
            },
        }, indent=2) + "\n", encoding="utf-8")
        os.replace(staged_path, record_path)
        _persist_budget_ledger_master(summary["optimization_run/status"])
    except Exception as error:
        final_record_error[0] = f"{type(error).__name__}: {error}"
if distributed:
    dist.broadcast_object_list(final_record_error, src=0)
if final_record_error[0]:
    raise RuntimeError(f"Base final run record write failed: {final_record_error[0]}")
log_run_event("finished", step=step, status=run_status,
              final_evaluation_complete=final_evaluation_complete,
              checkpoint_saved_this_launch=bool(save_now),
              attempt_updates=step - first_step,
              attempt_wall_seconds=time.monotonic() - launch_started,
              nominal_tokens=(step - first_step) * total_batch_size,
              parameter_counts=param_counts, scaling_parameters=num_scaling_params,
              total_batch_size=total_batch_size, model_width=orig_model.config.n_embd,
              validation_bpb=val_bpb if final_evaluation_complete else None,
              core_score=results.get("core_metric"))

# cleanup
wandb_run.finish() # wandb run finish
if run_recorder is not None:
    run_recorder.close()
stop_signals.restore()
compute_cleanup()
