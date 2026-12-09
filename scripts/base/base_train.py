"""
Train BASE from the project root. Supply an authenticated P0 audit for the
training data and an explicit training budget. Run python -m scripts.base.base_train
--help for CLI options and see README.md for complete commands.
"""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import argparse
from contextlib import ExitStack
import gc
import hashlib
import importlib.util
import json
import math
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
import wandb

from nanochat.runtime.async_checkpoint import AsyncCheckpointManager
from nanochat.runtime.training_random_state import (
    TRAINING_RANDOM_STATE_KEY,
    capture_training_random_state,
    restore_training_random_state,
)
from nanochat.runtime.base_resume import validate_base_resume_loop_state
from nanochat.data_loaders.base_data_mix import load_base_data_mix, summarize_packed_targets
from nanochat.runtime.checkpoint_manager import (
    BEST_DISTRIBUTED_POINTER_FILENAME,
    BEST_LEGACY_POINTER_FILENAME,
    CHECKPOINT_SHA256_KEY,
    RESOLVED_BEST_VERSION_KEY,
    checkpoint_family_directory,
    find_last_distributed_step,
    find_last_step,
    load_best_distributed_pointer,
    load_best_legacy_pointer,
    load_checkpoint,
    load_distributed_checkpoint,
    load_distributed_checkpoint_metadata,
    normalize_compiled_model_state_keys,
    preflight_training_checkpoint_dir,
    require_latest_resume_checkpoint,
    restore_optimizer_state,
    save_checkpoint,
    save_distributed_checkpoint,
    validate_checkpoint_model_structure,
    validate_fsdp2_optimizer,
    validate_tokenizer_fingerprint,
    write_best_distributed_pointer,
)
from nanochat.runtime.checkpoint_metadata import (
    normalize_gpt_config_dict,
    serialize_gpt_config,
)
from nanochat.common import (
    COMPUTE_DTYPE,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    is_ddp_initialized,
    print0,
)
from nanochat.data_quality.data_catalog import (
    governance_catalog_binding,
    load_verified_data_catalog_snapshot,
)
from nanochat.data_quality.data_integrity import (
    assert_exact_parquet_file_set,
    pin_audited_raw_parquet_files,
    stat_signature,
    verify_file_contract,
)
from nanochat.data_loaders.dataloader import (
    async_prefetch_stats,
    maybe_async_prefetch,
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.data_loaders.dataloader_checkpoint import (
    build_ranked_dataloader_state,
    select_ranked_dataloader_state,
)
from nanochat.data_loaders.dataset import list_parquet_files, select_parquet_paths
from chat.engine import Engine, fit_bos_sample
from nanochat.fingerprints import (
    build_training_data_stream_identity,
    validate_training_data_stream_identity,
)
from nanochat.model.flash_attention import attention_backend
from nanochat.runtime.training_runtime import compile_base_training_model
from nanochat.model.gpt import GPT
from nanochat.model.gpt_components import bf16_linear_autocast_step, enable_bf16_linear_autocast
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.gpt_optimizer import (
    adamw_decay_overrides, add_adamw_decay_arguments, build_adamw_optimizer,
    build_muon_optimizer, inherit_adamw_decay_overrides, optimizer_parameter_names,
)
from nanochat.runtime.training_runtime import (
    HARDWARE_PRESETS,
    add_training_attention_argument,
    apply_base_training_hardware_defaults,
    configure_training_attention,
    validate_training_attention,
)
from tasks.loss_eval import evaluate_bpb, token_bytes_to_tensor
from nanochat.memory_report import (
    estimate_training_memory,
    format_training_memory_report,
    resolve_memory_preflight_gib,
)
from nanochat.model.optimizer_config import normalize_muon_extensions
from tasks.p0_contract import load_verified_data_audit_snapshot
from nanochat.packing.packer_state import (
    COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM,
    EXACT_SNAPSHOT_MODE,
)
from nanochat.runtime.parallelism import (
    apply_fsdp2,
)
from nanochat.runtime.paths import get_base_dir
from nanochat.runtime.schedules import (
    BASE_TOKEN_CLOCK_SCHEMA,
    apply_lr_multiplier,
    bounded_warmup_steps,
    cosine_warmup_warmdown_multiplier,
    eval_steps_for_token_budget,
    format_step_value_schedule,
    linear_warmup_warmdown_multiplier,
    parse_step_value_schedule,
    schedule_value_at,
    scheduled_token_span,
    scheduled_value_sum,
    steps_for_token_budget,
    token_clock_muon_momentum,
    token_clock_warmup_warmdown_multiplier,
    warmdown_steps_for_horizon,
)
from nanochat.tokenizer.tokenizer import load_tokenizer_bundle
from nanochat.runtime.training_contract import (
    build_training_contract,
    validate_training_contract,
)
from nanochat.runtime.training_profile import (
    JsonlProfileWriter,
    TorchTraceProfiler,
    host_memory_snapshot,
    resolve_profile_path,
)
from nanochat.runtime.training_runtime import (
    GRADIENT_SYNC_MODES,
    average_gradients,
    clip_grad_norm_and_check_,
    nonfinite_grad_flag,
    optional_finite_float,
    reduce_mean_and_any,
    synchronize_training_step,
)
from nanochat.runtime.training_runtime import (
    require_finite_float as require_resume_counter_number,
)
from nanochat.runtime.training_runtime import (
    require_int as require_resume_counter_int,
)
from nanochat.runtime.training_stability import remaining_training_updates
from nanochat.runtime.training_validation import (
    require_positive_int,
    validate_early_stop,
    validate_finite_nonnegative_fields,
    validate_learning_rates,
    validate_loss_regularization,
    validate_memory_preflight,
)

# -----------------------------------------------------------------------------
# CLI arguments
COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
parser.add_argument(
    "--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)"
)
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument(
    "--seed", type=int, default=42, help="global training/model initialization seed"
)
parser.add_argument(
    "--hardware-preset",
    default="off",
    choices=HARDWARE_PRESETS,
    help="explicit GPU optimization preset; auto detects supported CUDA devices by name",
)
parser.add_argument(
    "--bf16-linear-autocast",
    action="store_true",
    help="experimentally cache FP32 Linear casts in BF16 CUDA training with full loss and no activation checkpointing",
)
parser.add_argument(
    "--distributed-backend",
    type=str,
    default="legacy",
    choices=["legacy", "fsdp2"],
    help="legacy keeps nanochat Muon/ZeRO-2 behavior; fsdp2 opts into PyTorch fully_shard + DCP",
)
parser.add_argument(
    "--compile",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="compile the model with torch.compile; CUDA hardware presets default to compile unless --no-compile is provided",
)
parser.add_argument(
    "--compile-mode",
    choices=COMPILE_MODES,
    default="default",
    help="torch.compile mode; reduce-overhead uses CUDA graphs when eligible",
)
parser.add_argument(
    "--compile-optimizer",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="compile Muon updates independently; by default follow --compile",
)
add_training_attention_argument(parser)
parser.add_argument(
    "--gradient-sync",
    choices=GRADIENT_SYNC_MODES,
    default="per_param",
    help="legacy/DDP replicated gradient averaging policy before clipping",
)
parser.add_argument(
    "--gradient-sync-bucket-mb",
    type=float,
    default=25.0,
    help="bucket size for --gradient-sync=bucketed",
)
# Model architecture
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument(
    "--kv-heads",
    type=int,
    default=0,
    help="key/value attention heads for GQA; 0 follows query heads",
)
parser.add_argument(
    "--gqa-group-size",
    type=int,
    default=0,
    help="GQA query-heads per KV head; 0 keeps the MHA baseline, try 2 for a new ablation",
)
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument(
    "--norm-eps",
    type=float,
    default=1e-6,
    help="RMSNorm epsilon (default: 1e-6; project dense style)",
)
parser.add_argument("--rope-theta", type=float, default=100000.0, help="RoPE frequency base")
parser.add_argument(
    "--rope-scaling",
    type=str,
    default="none",
    choices=["none", "linear"],
    help="long-context RoPE interpolation; linear scaling is opt-in",
)
parser.add_argument(
    "--rope-scale",
    type=float,
    default=1.0,
    help="position interpolation factor for --rope-scaling linear (for example 4.0 for 2K->8K)",
)
parser.add_argument(
    "--attention-pattern",
    type=str,
    default="full",
    choices=["full", "alternating_local_global", "local_global_tokens"],
    help=(
        "attention layout; local_global_tokens uses local windows plus global "
        "prefix tokens"
    ),
)
parser.add_argument(
    "--local-attention-window",
    type=int,
    default=0,
    help="causal local window size for local attention patterns",
)
parser.add_argument(
    "--global-attention-tokens",
    type=int,
    default=0,
    help="number of prefix tokens that remain visible outside the local window",
)
parser.add_argument(
    "--qk-norm",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="enable QK normalization in attention",
)
parser.add_argument(
    "--mlp-activation",
    type=str,
    default="swiglu",
    choices=["relu2", "gelu", "swiglu"],
    help="MLP activation; GELU and ReLU-squared remain explicit ablations",
)
parser.add_argument(
    "--mlp-hidden-mult",
    type=float,
    default=None,
    help="SwiGLU hidden width multiplier; omitted keeps the 8/3 dense baseline",
)
parser.add_argument(
    "--tie-embedding",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "share token embedding and lm_head weights; this architecture choice "
        "must be explicit for a new BASE run, requires standard AdamW, and is "
        "inherited on resume"
    ),
)
parser.add_argument(
    "--lm-head-bias",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="enable an additive bias on the final LM head",
)
parser.add_argument(
    "--qkv-fusion",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="use one GQA-aware QKV projection per attention block; changes checkpoint tensor layout",
)
parser.add_argument(
    "--residual-init",
    choices=["standard", "depth_scaled"],
    default="standard",
    help="residual projection initialization; depth_scaled uses 0.02/sqrt(2*n_layer) and requires a new training lineage",
)
# Training horizon. New runs must select one explicit budget; exact resume may
# inherit the already-persisted resolved horizon.
parser.add_argument(
    "--num-iterations",
    type=int,
    default=-1,
    help="explicit optimization steps; -1 is only valid when exact resume inherits the saved horizon",
)
parser.add_argument(
    "--target-flops",
    type=float,
    default=-1.0,
    help="calculate num_iterations to reach target_flops (-1 = disable)",
)
parser.add_argument(
    "--target-tokens-per-param",
    type=float,
    default=None,
    help=(
        "explicit heuristic token budget per active matmul parameter; no value is "
        "assumed because this does not establish a compute-optimal or quality-optimal horizon"
    ),
)
parser.add_argument(
    "--max-train-tokens",
    type=int,
    default=None,
    help="hard cap on global training token slots; run only complete optimizer updates",
)
# Optimization
parser.add_argument(
    "--device-batch-size",
    type=int,
    default=32,
    help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.",
)
parser.add_argument(
    "--total-batch-size", type=int, default=524288, help="total batch size in tokens"
)
parser.add_argument(
    "--batch-size-schedule",
    type=str,
    default="",
    help="optional STEP:TOKENS schedule for total batch tokens, e.g. 0:262144,2000:524288,6000:1048576",
)
parser.add_argument(
    "--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)"
)
parser.add_argument(
    "--unembedding-lr",
    type=float,
    default=0.008,
    help="learning rate for unembedding parameters (Adam)",
)
parser.add_argument(
    "--weight-decay", "--matrix-weight-decay",
    type=float,
    default=0.0,
    help="scheduled Muon matrix decay, or global decay with standard AdamW (default: 0)",
)
MUON_DECAY_FLAGS = (
    ("embedding_weight_decay", "--embedding-weight-decay", 0.001),
    ("unembedding_weight_decay", "--unembedding-weight-decay", 0.01),
    ("scalar_weight_decay", "--scalar-weight-decay", 0.0),
)
for decay_group, decay_flag, decay_default in MUON_DECAY_FLAGS:
    parser.add_argument(
        decay_flag, type=float, default=None,
        help=f"constant decay for the Muon optimizer's {decay_group} group (default: {decay_default:g})",
    )
parser.add_argument(
    "--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)"
)
parser.add_argument(
    "--optimizer-impl",
    type=str,
    default="muon",
    choices=["muon", "adamw"],
    help="optimizer implementation; FSDP2 requires standard torch AdamW",
)
parser.add_argument(
    "--experimental-muon-extensions",
    dest="experimental_muon_extensions",
    type=str,
    default="",
    help="comma-separated unvalidated Muon research extensions; requires a new lineage and controlled numerical/quality A/B",
)
parser.add_argument(
    "--adamw-lr",
    type=float,
    default=None,
    help="explicit global LR for standard AdamW; required with --optimizer-impl=adamw (not Muon-tuned)",
)
add_adamw_decay_arguments(parser)
parser.add_argument(
    "--adamw-fused",
    choices=["off", "on", "auto"],
    default="off",
    help="standard AdamW fused CUDA kernel policy; off preserves existing numerics, auto enables it only when supported",
)
parser.add_argument(
    "--grad-clip-norm",
    type=float,
    default=0.0,
    help="clip global grad norm before optimizer step; <=0 disables",
)
parser.add_argument(
    "--activation-checkpointing-mode",
    choices=["none", "full", "selective"],
    default="none",
    help="Transformer-block recomputation policy; selective uses an interval or explicit layers",
)
parser.add_argument(
    "--activation-checkpointing-interval",
    type=int,
    default=1,
    help="checkpoint every Nth layer when selective mode has no explicit layer list",
)
parser.add_argument(
    "--activation-checkpointing-layers",
    type=str,
    default="",
    help="comma-separated zero-based layer indices for selective activation checkpointing",
)
parser.add_argument(
    "--loss-impl",
    type=str,
    default="full",
    choices=["full", "chunked", "chunked_global", "liger_fused"],
    help=(
        "cross-entropy implementation; chunked_global is experimental and reduces "
        "per-token losses once after projection; liger_fused requires optional liger-kernel"
    ),
)
parser.add_argument(
    "--loss-chunk-size",
    type=int,
    default=1024,
    help="maximum token rows projected at once by --loss-impl=chunked",
)
parser.add_argument(
    "--label-smoothing",
    type=float,
    default=0.0,
    help="CE label smoothing epsilon; 0 preserves exact next-token training",
)
parser.add_argument(
    "--label-smoothing-warmup-steps",
    type=int,
    default=0,
    help="linearly warm label smoothing from 0 to --label-smoothing over this many optimizer updates; 0 disables",
)
parser.add_argument(
    "--z-loss-coeff",
    type=float,
    default=0.0,
    help="coefficient for logit z-loss regularization; 0 disables",
)
parser.add_argument(
    "--z-loss-warmdown-steps",
    type=int,
    default=0,
    help="linearly decay --z-loss-coeff to 0 over this many optimizer updates; 0 disables",
)
parser.add_argument(
    "--mask-document-boundary-targets",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="mask BOS targets in packed BASE batches so NTP does not learn cross-document transitions",
)
parser.add_argument(
    "--early-position-loss-weight",
    type=float,
    default=1.0,
    help="weight applied to early target positions selected by --early-position-loss-fraction; 1 disables",
)
parser.add_argument(
    "--early-position-loss-fraction",
    type=float,
    default=0.0,
    help="fraction of each sequence prefix to reweight with --early-position-loss-weight; 0 disables",
)
parser.add_argument(
    "--eos-loss-weight",
    type=float,
    default=1.0,
    help="loss weight for EOS targets (<|im_end|>); 1 disables",
)
parser.add_argument(
    "--max-token-loss-weight",
    type=float,
    default=0.0,
    help="clamp combined token loss weights to this maximum; 0 disables",
)
parser.add_argument(
    "--warmup-steps",
    type=int,
    default=40,
    help="number of LR warmup steps when --warmup-ratio is omitted",
)
parser.add_argument(
    "--warmup-ratio",
    type=float,
    default=None,
    help="scale LR warmup with the resolved training horizon; overrides --warmup-steps",
)
parser.add_argument(
    "--muon-momentum-warmup-steps",
    type=int,
    default=400,
    help="Muon momentum warmup steps when --muon-momentum-warmup-ratio is omitted",
)
parser.add_argument(
    "--muon-momentum-warmup-ratio",
    type=float,
    default=None,
    help="scale Muon momentum warmup with the resolved training horizon",
)
parser.add_argument(
    "--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown"
)
parser.add_argument(
    "--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR"
)
parser.add_argument(
    "--lr-schedule",
    choices=["linear_wsd", "cosine_wsd"],
    default="linear_wsd",
    help="warmup-stable-decay curve; cosine_wsd changes only the terminal decay shape",
)
parser.add_argument(
    "--lr-schedule-clock",
    choices=["steps", "tokens"],
    default="steps",
    help="advance LR and Muon momentum schedules by optimizer steps or planned training tokens",
)
parser.add_argument(
    "--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)"
)
parser.add_argument(
    "--resume-latest",
    action="store_true",
    help=(
        "resume the newest committed checkpoint across legacy numeric, FSDP2, "
        "and authenticated versioned-best formats without falling back to an older step"
    ),
)
parser.add_argument(
    "--resume-best",
    action="store_true",
    help=(
        "resume the authenticated best commit: a legacy versioned-best generation "
        "or the immutable numeric FSDP2 checkpoint selected by best_checkpoint.json"
    ),
)
# Evaluation
parser.add_argument(
    "--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)"
)
parser.add_argument(
    "--eval-tokens",
    type=int,
    default=524288,
    help="tokens per recurring validation pass; use base_eval for a larger final evaluation",
)
parser.add_argument(
    "--eval-at-start",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run validation before the first optimizer update; disable on short compiled runs to avoid compiling a redundant no-grad graph",
)
parser.add_argument(
    "--core-metric-every",
    type=int,
    default=-1,
    help="evaluate CORE metric every N steps (-1 = disable)",
)
parser.add_argument(
    "--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric"
)
parser.add_argument(
    "--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)"
)
parser.add_argument(
    "--final-core-metric",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="also run CORE at the terminal step when --core-metric-every is positive",
)
parser.add_argument(
    "--final-sample",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="sample at the terminal training step; pipeline disables this when base_eval follows",
)
parser.add_argument(
    "--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)"
)
parser.add_argument(
    "--async-checkpoint",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="stage FSDP2 checkpoints to CPU and write one checkpoint in the background",
)
parser.add_argument(
    "--save-best-checkpoint",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="publish an authenticated best pointer to an immutable checkpoint generation when validation improves",
)
parser.add_argument(
    "--early-stop-patience",
    type=int,
    default=-1,
    help="stop after this many consecutive validation checks without meaningful bpb improvement (-1 disables)",
)
parser.add_argument(
    "--early-stop-min-delta",
    type=float,
    default=0.0,
    help="minimum validation bpb improvement required to reset early-stop patience",
)
parser.add_argument(
    "--loss-spike-ratio",
    type=float,
    default=0.0,
    help="stop/warn when a finite raw loss exceeds this multiple of previous EMA; 0 disables",
)
parser.add_argument(
    "--loss-spike-min-loss",
    type=float,
    default=0.0,
    help="absolute lower bound for --loss-spike-ratio detection",
)
parser.add_argument(
    "--loss-spike-action",
    choices=["warn", "stop"],
    default="warn",
    help="record a spike or stop before its optimizer update",
)
# Output
parser.add_argument(
    "--model-tag", type=str, default=None, help="override model tag for checkpoint directory name"
)
parser.add_argument(
    "--profile-jsonl",
    type=str,
    default="",
    help="write JSONL training profile to this path; 'auto' writes under NANOCHAT_BASE_DIR/profiles",
)
parser.add_argument(
    "--profile-every", type=int, default=10, help="write training profile every N steps"
)
parser.add_argument(
    "--profile-batch-fingerprint",
    action="store_true",
    help="SHA256 the ordered token batches for real resume-order comparison; intended for short P0 diagnostics",
)
parser.add_argument(
    "--trace-dir",
    type=str,
    default="",
    help="write a bounded PyTorch operator trace; 'auto' writes below NANOCHAT_BASE_DIR/profiles/traces",
)
parser.add_argument(
    "--trace-start-step",
    type=int,
    default=0,
    help="training updates to skip before the operator trace warmup",
)
parser.add_argument(
    "--trace-warmup-steps", type=int, default=1, help="operator trace warmup updates"
)
parser.add_argument(
    "--trace-active-steps", type=int, default=3, help="operator trace updates to capture"
)
parser.add_argument(
    "--trace-record-shapes",
    action="store_true",
    help="record tensor shapes in the bounded operator trace",
)
parser.add_argument(
    "--trace-with-stack",
    action="store_true",
    help="record Python stacks in the bounded operator trace (higher overhead)",
)
parser.add_argument(
    "--profile-host-memory",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="sample /proc host memory only on JSONL profile steps",
)
parser.add_argument(
    "--profile-layer-grad-norms",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="sample per-layer/embedding gradient and parameter norms only on JSONL profile steps",
)
parser.add_argument(
    "--async-dataloader",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="prepare future train batches in a background thread",
)
parser.add_argument(
    "--dataloader-prefetch",
    type=int,
    default=2,
    help="number of train batches to prefetch when --async-dataloader is enabled",
)
parser.add_argument(
    "--dataloader-cuda-stream",
    action="store_true",
    help="experimentally run async prefetch copies on a separate CUDA stream on one GPU",
)
parser.add_argument(
    "--training-timing-sync",
    choices=("device", "consumer"),
    default="device",
    help="with dedicated CUDA prefetch, optionally fence only the training consumer stream",
)
parser.add_argument(
    "--fp16-overflow-action", choices=("stop", "skip"), default="stop",
    help="on single-GPU FP16, optionally drop a finite-loss batch whose scaled gradients overflow",
)
parser.add_argument(
    "--dataloader-tokenizer-threads",
    type=int,
    default=4,
    help="CPU threads used by each raw-text tokenizer batch",
)
parser.add_argument(
    "--dataloader-tokenizer-batch-size",
    type=int,
    default=128,
    help="documents encoded together by the raw-text tokenizer",
)
parser.add_argument(
    "--crop-policy",
    type=str,
    default="carry_remainder",
    choices=["shortest", "carry_remainder"],
    help="BOS best-fit overflow behavior; default retains suffixes and inserts a fragment BOS",
)
parser.add_argument(
    "--data-dir",
    type=str,
    required=True,
    help="raw-text parquet directory used for both train and validation splits",
)
parser.add_argument(
    "--data-mix-config",
    type=str,
    default="",
    help="optional authenticated weighted shard mixture JSON under the audited data root",
)
parser.add_argument(
    "--data-audit-report",
    type=str,
    default="",
    help="successful P0 data audit whose content/tokenizer fingerprints are bound into checkpoints",
)
parser.add_argument(
    "--data-catalog",
    type=str,
    default="",
    help="optional frozen, training-eligible governance catalog bound into this lineage",
)
parser.add_argument(
    "--data-catalog-root",
    type=str,
    default="",
    help="non-symlink root containing every source and benchmark referenced by --data-catalog",
)
parser.add_argument(
    "--allow-unaudited-data",
    action="store_true",
    help="explicit diagnostic override for BASE training without a verified data audit",
)
parser.add_argument(
    "--memory-preflight-gib",
    type=float,
    default=None,
    help="per-rank memory budget; omitted auto-detects 95%% of CUDA memory, 0 only reports",
)
parser.add_argument(
    "--memory-activation-multiplier",
    type=float,
    default=12.0,
    help="conservative saved-activation multiplier for memory preflight",
)
parser.add_argument(
    "--memory-runtime-overhead-gib",
    type=float,
    default=1.0,
    help="allocator/compiler/NCCL reserve per rank",
)
def main(resources):
    args = parser.parse_args()
    if not args.data_dir:
        parser.error("--data-dir must be non-empty")
    cli_flags = {token.split("=", 1)[0] for token in sys.argv[1:] if token.startswith("--")}
    activation_checkpointing_cli_flags = frozenset(
        {
            "--activation-checkpointing-mode",
            "--activation-checkpointing-interval",
            "--activation-checkpointing-layers",
        }
    )
    activation_checkpointing_explicit = bool(activation_checkpointing_cli_flags.intersection(cli_flags))

    try:
        parsed_activation_checkpointing_layers = tuple(
            int(item.strip())
            for item in args.activation_checkpointing_layers.split(",")
            if item.strip()
        )
    except ValueError:
        parser.error("--activation-checkpointing-layers must be comma-separated integers")
    if len(set(parsed_activation_checkpointing_layers)) != len(parsed_activation_checkpointing_layers):
        parser.error("--activation-checkpointing-layers must not contain duplicates")
    args.activation_checkpointing_layers = tuple(sorted(parsed_activation_checkpointing_layers))
    if args.activation_checkpointing_interval < 1:
        parser.error("--activation-checkpointing-interval must be a positive integer")
    if args.activation_checkpointing_mode != "selective" and args.activation_checkpointing_layers:
        parser.error(
            "--activation-checkpointing-layers requires --activation-checkpointing-mode=selective"
        )
    if (
        args.activation_checkpointing_mode != "selective"
        and "--activation-checkpointing-interval" in cli_flags
    ):
        parser.error(
            "--activation-checkpointing-interval requires --activation-checkpointing-mode=selective"
        )
    args.activation_checkpointing = args.activation_checkpointing_mode != "none"
    provisional_device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    configure_training_attention(args, parser, device_type=provisional_device_type, resources=resources)
    if COMPUTE_DTYPE == torch.float16 and provisional_device_type != "cuda":
        parser.error("float16 BASE training requires CUDA; use float32 on CPU/MPS")
    hardware_defaults = apply_base_training_hardware_defaults(
        args,
        cli_flags=cli_flags,
        device_type=provisional_device_type,
    )
    if args.dataloader_cuda_stream and (
        provisional_device_type != "cuda" or not args.async_dataloader
    ):
        parser.error("--dataloader-cuda-stream requires CUDA and --async-dataloader")
    if args.training_timing_sync == "consumer" and (
        not args.dataloader_cuda_stream or args.distributed_backend == "fsdp2"
    ):
        parser.error("--training-timing-sync=consumer requires non-FSDP2 --dataloader-cuda-stream")

    if not args.data_audit_report and not args.allow_unaudited_data:
        parser.error(
            "--data-audit-report is required for BASE training; "
            "use --allow-unaudited-data only for an explicit diagnostic run"
        )
    if args.data_mix_config and not args.data_audit_report:
        parser.error("--data-mix-config requires an authenticated --data-audit-report")
    if bool(args.data_catalog) != bool(args.data_catalog_root):
        parser.error("--data-catalog and --data-catalog-root must be provided together")
    if args.data_catalog and not args.data_audit_report:
        parser.error(
            "--data-catalog requires --data-audit-report so BASE can bind the frozen "
            "JSONL governance catalog to the authenticated Parquet corpus"
        )


    def cli_option_was_provided(*names):
        return any(name in cli_flags for name in names)


    fsdp2_enabled = args.distributed_backend == "fsdp2"
    if args.fp16_overflow_action == "skip" and (
        COMPUTE_DTYPE != torch.float16 or provisional_device_type != "cuda" or fsdp2_enabled
    ):
        parser.error("--fp16-overflow-action=skip requires single-GPU FP16 BASE without FSDP2")
    resume_selectors = (
        int(args.resume_from_step != -1) + int(args.resume_latest) + int(args.resume_best)
    )
    if resume_selectors > 1:
        parser.error("--resume-from-step, --resume-latest, and --resume-best are mutually exclusive")
    resuming = resume_selectors == 1
    optimizer_impl_explicit = cli_option_was_provided("--optimizer-impl")
    adamw_lr_explicit = cli_option_was_provided("--adamw-lr")
    adamw_fused_explicit = cli_option_was_provided("--adamw-fused")
    embedding_policy_flags = (
        "--tie-embedding",
        "--no-tie-embedding",
    )
    if not resuming and not cli_option_was_provided(*embedding_policy_flags):
        parser.error(
            "a new BASE run must choose its embedding architecture explicitly: "
            "use --no-tie-embedding for the Muon baseline, or --tie-embedding "
            "with --optimizer-impl=adamw and an explicit --adamw-lr for a tied "
            "research lineage"
        )
    if fsdp2_enabled and args.optimizer_impl != "adamw" and (not resuming or optimizer_impl_explicit):
        parser.error("--distributed-backend=fsdp2 requires --optimizer-impl=adamw")
    if args.async_checkpoint and not fsdp2_enabled:
        parser.error("--async-checkpoint requires --distributed-backend=fsdp2")
    if args.optimizer_impl == "adamw" and (not resuming or adamw_lr_explicit) and (
        args.adamw_lr is None or not math.isfinite(args.adamw_lr) or args.adamw_lr <= 0
    ):
        parser.error(
            "--optimizer-impl=adamw requires an explicit positive --adamw-lr (for example 3e-4)"
        )
    if args.optimizer_impl == "adamw" and not resuming:
        irrelevant_muon_flags = sorted(
            {"--embedding-lr", "--unembedding-lr", "--matrix-lr"}.intersection(cli_flags)
        )
        if irrelevant_muon_flags:
            parser.error(
                "--optimizer-impl=adamw does not accept Muon-only learning-rate flags: "
                + ", ".join(irrelevant_muon_flags)
            )
    if (
        args.optimizer_impl == "muon"
        and args.adamw_lr is not None
        and (not resuming or optimizer_impl_explicit)
    ):
        parser.error("--adamw-lr is only valid with --optimizer-impl=adamw")
    if (
        args.optimizer_impl != "adamw"
        and args.adamw_fused != "off"
        and (not resuming or optimizer_impl_explicit)
    ):
        parser.error("--adamw-fused is only valid with --optimizer-impl=adamw")
    if args.qkv_fusion and args.optimizer_impl != "adamw" and not resuming:
        parser.error(
            "--qkv-fusion currently requires --optimizer-impl=adamw because fusing "
            "Q/K/V changes Muon's matrix-wise orthogonalization trajectory"
        )
    if not resuming and args.tie_embedding and args.optimizer_impl == "muon":
        parser.error(
            "--tie-embedding is not supported with --optimizer-impl=muon because "
            "the shared input/output matrix has conflicting learning-rate semantics "
            "and has no validated shared-matrix LR policy; use --optimizer-impl=adamw with an "
            "explicit --adamw-lr, or use --no-tie-embedding"
        )
    if args.loss_impl == "liger_fused":
        if fsdp2_enabled:
            parser.error(
                "--loss-impl=liger_fused is not yet safe with FSDP2 because the "
                "fused kernel consumes the LM-head weight outside its module forward"
            )
        if args.lm_head_bias:
            parser.error("--loss-impl=liger_fused requires --no-lm-head-bias")
        if importlib.util.find_spec("liger_kernel") is None:
            parser.error("--loss-impl=liger_fused requires the optional package 'liger-kernel'")
    for option, value, minimum in (
        ("--profile-every", args.profile_every, 1),
        ("--trace-start-step", args.trace_start_step, 0),
        ("--trace-warmup-steps", args.trace_warmup_steps, 0),
        ("--trace-active-steps", args.trace_active_steps, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            parser.error(f"{option} must be an integer >= {minimum}")
    try:
        require_positive_int(args.dataloader_prefetch, "--dataloader-prefetch")
        require_positive_int(
            args.dataloader_tokenizer_threads,
            "--dataloader-tokenizer-threads",
        )
        require_positive_int(
            args.dataloader_tokenizer_batch_size,
            "--dataloader-tokenizer-batch-size",
        )
    except ValueError as exc:
        parser.error(str(exc))
    for option, value in (
        ("--depth", args.depth),
        ("--aspect-ratio", args.aspect_ratio),
        ("--head-dim", args.head_dim),
        ("--device-batch-size", args.device_batch_size),
        ("--total-batch-size", args.total_batch_size),
    ):
        if value <= 0:
            parser.error(f"{option} must be positive")
    explicit_horizon_flags = [
        flag
        for flag in (
            "--num-iterations", "--target-flops", "--target-tokens-per-param", "--max-train-tokens"
        )
        if cli_option_was_provided(flag)
    ]
    if resuming and explicit_horizon_flags:
        parser.error(
            "exact BASE resume inherits the checkpoint training horizon; remove "
            "the explicit horizon options or start a new lineage"
        )
    if not resuming and len(explicit_horizon_flags) != 1:
        parser.error(
            "choose exactly one explicit training horizon: --num-iterations, "
            "--target-flops, --target-tokens-per-param, or --max-train-tokens"
        )
    if args.num_iterations != -1 and args.num_iterations <= 0:
        parser.error("--num-iterations must be -1 (auto) or positive")
    if args.max_train_tokens is not None and args.max_train_tokens < 1:
        parser.error("--max-train-tokens must be positive")
    if args.target_flops != -1.0 and (not math.isfinite(args.target_flops) or args.target_flops <= 0):
        parser.error("--target-flops must be -1 (disabled) or positive and finite")
    if args.target_tokens_per_param is not None and (
        not math.isfinite(args.target_tokens_per_param) or args.target_tokens_per_param <= 0
    ):
        parser.error("--target-tokens-per-param must be positive and finite")
    policy_learning_rates = (
        ("--embedding-lr", args.embedding_lr),
        ("--unembedding-lr", args.unembedding_lr),
        ("--matrix-lr", args.matrix_lr),
    )
    try:
        if not resuming:
            if args.optimizer_impl == "muon":
                validate_learning_rates(policy_learning_rates, subject="Muon policy")
            else:
                validate_finite_nonnegative_fields(policy_learning_rates)
        validate_finite_nonnegative_fields(
            (
                ("--weight-decay", args.weight_decay),
                ("--grad-clip-norm", args.grad_clip_norm),
                *(
                    (flag, getattr(args, name))
                    for name, flag, _ in MUON_DECAY_FLAGS
                    if getattr(args, name) is not None
                ),
            )
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.warmup_steps < 1 or args.muon_momentum_warmup_steps < 1:
        parser.error("warmup step counts must be positive")
    if args.warmup_ratio is not None and not 0.0 <= args.warmup_ratio < 1.0:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.muon_momentum_warmup_ratio is not None and not 0.0 <= args.muon_momentum_warmup_ratio < 1.0:
        parser.error("--muon-momentum-warmup-ratio must be in [0, 1)")
    if not math.isfinite(args.warmdown_ratio) or not 0.0 <= args.warmdown_ratio < 1.0:
        parser.error("--warmdown-ratio must be finite and in [0, 1)")
    if not math.isfinite(args.final_lr_frac) or not 0.0 <= args.final_lr_frac <= 1.0:
        parser.error("--final-lr-frac must be finite and in [0, 1]")
    if args.eval_tokens <= 0:
        parser.error("--eval-tokens must be positive")
    try:
        validate_early_stop(
            args.early_stop_patience,
            args.early_stop_min_delta,
            available=args.eval_every > 0,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isfinite(args.loss_spike_ratio) or (
        args.loss_spike_ratio != 0 and args.loss_spike_ratio <= 1.0
    ):
        parser.error("--loss-spike-ratio must be 0 (disabled) or a finite value > 1")
    if not math.isfinite(args.loss_spike_min_loss) or args.loss_spike_min_loss < 0:
        parser.error("--loss-spike-min-loss must be finite and >= 0")
    if args.kv_heads < 0:
        parser.error("--kv-heads must be >= 0")
    if args.gqa_group_size < 0:
        parser.error("--gqa-group-size must be >= 0")
    if args.kv_heads and args.gqa_group_size:
        parser.error("--kv-heads and --gqa-group-size are mutually exclusive")
    if args.max_seq_len <= 0:
        parser.error("--max-seq-len must be positive")
    if args.norm_eps is not None and (not math.isfinite(args.norm_eps) or args.norm_eps <= 0):
        parser.error("--norm-eps must be positive and finite")
    if not math.isfinite(args.rope_theta) or args.rope_theta <= 0:
        parser.error("--rope-theta must be positive and finite")
    if not math.isfinite(args.rope_scale) or args.rope_scale <= 0:
        parser.error("--rope-scale must be positive and finite")
    if args.rope_scaling == "none" and args.rope_scale != 1.0:
        parser.error("--rope-scale must be 1.0 when --rope-scaling=none")
    if args.rope_scaling == "linear" and args.rope_scale < 1.0:
        parser.error("--rope-scale must be >= 1.0 for --rope-scaling=linear")
    if args.local_attention_window < 0:
        parser.error("--local-attention-window must be non-negative")
    if args.global_attention_tokens < 0:
        parser.error("--global-attention-tokens must be non-negative")
    if args.attention_pattern in {"alternating_local_global", "local_global_tokens"} and (
        args.local_attention_window < 1
    ):
        parser.error(
            "--local-attention-window must be positive when "
            "--attention-pattern uses local attention"
        )
    if args.attention_pattern == "full" and args.local_attention_window != 0:
        parser.error("--local-attention-window must be 0 when --attention-pattern=full")
    if args.attention_pattern == "full" and args.global_attention_tokens != 0:
        parser.error("--global-attention-tokens must be 0 when --attention-pattern=full")
    if args.attention_pattern == "alternating_local_global" and args.global_attention_tokens != 0:
        parser.error(
            "--global-attention-tokens is only valid when "
            "--attention-pattern=local_global_tokens"
        )
    if args.attention_pattern == "local_global_tokens" and args.global_attention_tokens < 1:
        parser.error(
            "--global-attention-tokens must be positive when "
            "--attention-pattern=local_global_tokens"
        )
    if args.mlp_hidden_mult is not None and (
        not math.isfinite(args.mlp_hidden_mult) or args.mlp_hidden_mult <= 0
    ):
        parser.error("--mlp-hidden-mult must be positive and finite")
    try:
        validate_memory_preflight(
            args.memory_preflight_gib,
            args.memory_activation_multiplier,
            args.memory_runtime_overhead_gib,
        )
        require_positive_int(args.loss_chunk_size, "--loss-chunk-size")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_loss_regularization(args.label_smoothing, args.z_loss_coeff)
        if (
            args.label_smoothing != 0.0
            or args.label_smoothing_warmup_steps != 0
            or args.z_loss_coeff != 0.0
            or args.z_loss_warmdown_steps != 0
        ):
            parser.error(
                "BASE label smoothing and z-loss are disabled; keep "
                "--label-smoothing, --label-smoothing-warmup-steps, "
                "--z-loss-coeff, and --z-loss-warmdown-steps at 0"
            )
        if (
            not math.isfinite(args.early_position_loss_weight)
            or args.early_position_loss_weight < 0.0
        ):
            parser.error("--early-position-loss-weight must be finite and non-negative")
        if (
            not math.isfinite(args.early_position_loss_fraction)
            or not 0.0 <= args.early_position_loss_fraction <= 1.0
        ):
            parser.error("--early-position-loss-fraction must be in [0, 1]")
        if not math.isfinite(args.eos_loss_weight) or args.eos_loss_weight < 0.0:
            parser.error("--eos-loss-weight must be finite and non-negative")
        if args.eos_loss_weight != 1.0 and not args.allow_unaudited_data:
            parser.error("--eos-loss-weight has no effect on audited BASE corpora; keep it at 1.0")
        if not math.isfinite(args.max_token_loss_weight) or args.max_token_loss_weight < 0.0:
            parser.error("--max-token-loss-weight must be finite and non-negative")
        muon_extensions = normalize_muon_extensions(args.experimental_muon_extensions)
    except ValueError as exc:
        parser.error(str(exc).replace("Muon extensions", "--experimental-muon-extensions"))
    if args.optimizer_impl == "adamw" and muon_extensions:
        parser.error("--experimental-muon-extensions is only valid with --optimizer-impl=muon")
    if not resuming:
        requested_model_dim = (
            (args.depth * args.aspect_ratio + args.head_dim - 1) // args.head_dim
        ) * args.head_dim
        requested_num_heads = requested_model_dim // args.head_dim
        if args.gqa_group_size and (
            args.gqa_group_size > requested_num_heads or requested_num_heads % args.gqa_group_size != 0
        ):
            parser.error(
                f"--gqa-group-size {args.gqa_group_size} must divide query heads "
                f"{requested_num_heads} and be <= query heads"
            )
        if args.kv_heads and (
            args.kv_heads > requested_num_heads or requested_num_heads % args.kv_heads != 0
        ):
            parser.error(
                f"--kv-heads {args.kv_heads} must divide query heads {requested_num_heads} and be <= query heads"
            )
    user_config = vars(args).copy()  # for logging
    user_config["hardware_preset_requested"] = hardware_defaults.requested
    user_config["hardware_preset_resolved"] = hardware_defaults.resolved
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied


    def load_versioned_legacy_base_best(checkpoint_dir):
        """Require the authenticated generation format for state/cursor resume."""
        pointer_path = os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME)
        if not os.path.lexists(pointer_path):
            unsupported = [
                path
                for path in (
                    os.path.join(checkpoint_dir, "model_best.pt"),
                    os.path.join(checkpoint_dir, "meta_best.json"),
                )
                if os.path.lexists(path)
            ]
            if unsupported:
                raise ValueError(
                    "unversioned legacy best checkpoints are not state/cursor-resumable; "
                    "use a versioned best generation with authenticated optimizer shards: "
                    + ", ".join(unsupported)
                )
        return load_best_legacy_pointer(checkpoint_dir)


    def resolve_latest_base_resume(checkpoint_dir, *, fsdp2_enabled):
        """Select the true newest committed BASE checkpoint without format fallback."""
        commits = {}
        legacy_numeric_step = None
        distributed_numeric_step = None
        legacy_best = None

        def record(step, checkpoint_format):
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError(f"invalid {checkpoint_format} BASE checkpoint step: {step!r}")
            commits.setdefault(step, set()).add(checkpoint_format)

        try:
            legacy_numeric_step = find_last_step(checkpoint_dir)
        except FileNotFoundError:
            legacy_numeric_step = None
        else:
            record(legacy_numeric_step, "legacy_numeric")

        try:
            distributed_numeric_step = find_last_distributed_step(checkpoint_dir)
        except FileNotFoundError:
            distributed_numeric_step = None
        else:
            record(distributed_numeric_step, "distributed_numeric")

        legacy_best_path = os.path.join(
            checkpoint_dir,
            BEST_LEGACY_POINTER_FILENAME,
        )
        if os.path.lexists(legacy_best_path):
            legacy_best = load_versioned_legacy_base_best(checkpoint_dir)
            record(legacy_best["step"], "legacy_versioned_best")
        elif any(
            os.path.lexists(os.path.join(checkpoint_dir, filename))
            for filename in ("model_best.pt", "meta_best.json")
        ):
            load_versioned_legacy_base_best(checkpoint_dir)

        distributed_best_path = os.path.join(
            checkpoint_dir,
            BEST_DISTRIBUTED_POINTER_FILENAME,
        )
        if os.path.lexists(distributed_best_path):
            distributed_best = load_best_distributed_pointer(checkpoint_dir)
            record(distributed_best["step"], "distributed_best")

        if not commits:
            raise FileNotFoundError(f"no complete BASE resume checkpoints found in {checkpoint_dir}")

        latest_step = max(commits)
        latest_formats = tuple(sorted(commits[latest_step]))
        if fsdp2_enabled:
            if distributed_numeric_step != latest_step:
                raise ValueError(
                    "the newest committed BASE checkpoint cannot be resumed with FSDP2 "
                    "and an older distributed checkpoint will not be selected: "
                    f"latest_step={latest_step}, latest_formats={latest_formats}"
                )
            selector = latest_step
            resolved_best_version = None
        else:
            if legacy_best is not None and legacy_best["step"] == latest_step:
                selector = "best"
                resolved_best_version = legacy_best["pointer"]["version"]
            elif legacy_numeric_step == latest_step:
                selector = latest_step
                resolved_best_version = None
            else:
                raise ValueError(
                    "the newest committed BASE checkpoint cannot be resumed with the legacy "
                    "backend and an older legacy checkpoint will not be selected: "
                    f"latest_step={latest_step}, latest_formats={latest_formats}"
                )
        return {
            "step": latest_step,
            "selector": selector,
            "formats": latest_formats,
            "resolved_best_version": resolved_best_version,
        }


    # -----------------------------------------------------------------------------
    # Compute init and wandb logging

    device_type = provisional_device_type
    ddp, ddp_rank, _, ddp_world_size, device = compute_init(
        device_type,
        seed=args.seed,
        allow_cpu_distributed=fsdp2_enabled,
    )
    resources.callback(compute_cleanup)
    if args.fp16_overflow_action == "skip" and ddp_world_size != 1:
        parser.error("--fp16-overflow-action=skip requires single-GPU FP16 BASE")
    if args.dataloader_cuda_stream and ddp_world_size != 1:
        parser.error("--dataloader-cuda-stream currently requires single-GPU BASE training")
    print0(
        "Hardware preset: "
        f"requested={hardware_defaults.requested} "
        f"resolved={hardware_defaults.resolved} "
        f"applied={json.dumps(hardware_defaults.applied, sort_keys=True)}"
    )
    if hardware_defaults.required_extra is not None:
        runtime_extra = "gpu" if args.attention_backend == "sdpa" else hardware_defaults.required_extra
        print0(f"Hardware dependency extra: nanochat[{runtime_extra}]")
    for note in hardware_defaults.notes:
        print0(f"Hardware preset note: {note}")
    if args.loss_impl == "liger_fused" and device_type != "cuda":
        raise SystemExit("--loss-impl=liger_fused requires CUDA")
    requested_memory_preflight_gib = args.memory_preflight_gib
    args.memory_preflight_gib = resolve_memory_preflight_gib(
        requested_memory_preflight_gib,
        device_type=device_type,
        device=device,
    )
    user_config["memory_preflight_gib_resolved"] = args.memory_preflight_gib
    if requested_memory_preflight_gib is None and args.memory_preflight_gib > 0:
        print0(
            f"Auto memory preflight budget: {args.memory_preflight_gib:.2f} GiB/rank (95% of CUDA memory)"
        )
    if fsdp2_enabled and not is_ddp_initialized():
        raise SystemExit("FSDP2 requires torchrun, including CPU/world_size=1 diagnostic runs")
    if fsdp2_enabled and device_type == "mps":
        raise SystemExit("FSDP2 is only enabled for CUDA or CPU, not MPS")
    if args.bf16_linear_autocast and (
        fsdp2_enabled or device_type != "cuda" or COMPUTE_DTYPE != torch.bfloat16
    ):
        raise SystemExit("--bf16-linear-autocast requires non-FSDP2 BF16 CUDA training")
    if not fsdp2_enabled and args.optimizer_impl == "adamw" and ddp_world_size > 1:
        raise SystemExit("Multi-rank standard AdamW requires --distributed-backend=fsdp2")
    master_process = ddp_rank == 0  # this process will do logging, checkpointing etc.
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
    if device_type == "cuda":
        gpu_device_index = device.index if device.index is not None else torch.cuda.current_device()
        gpu_device_name = torch.cuda.get_device_name(gpu_device_index)
        print0(f"GPU: {gpu_device_name}")
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE}")

    # Resolve the checkpoint architecture before logging or constructing the model.
    # The output directory still follows the command line so users can select a
    # custom tag, but the checkpoint GPTConfig is authoritative for model behavior.
    base_dir = get_base_dir()
    output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"  # e.g. d12
    checkpoint_dir = checkpoint_family_directory(
        "base",
        output_dirname,
        base_dir=base_dir,
    )
    preflight_training_checkpoint_dir(checkpoint_dir, resume=resuming)
    tokenizer, token_byte_lengths, _ = load_tokenizer_bundle()
    token_bytes = token_bytes_to_tensor(token_byte_lengths, device=device)
    runtime_tokenizer_fingerprint = tokenizer.semantic_fingerprint
    if not isinstance(runtime_tokenizer_fingerprint, str):
        raise RuntimeError("loaded tokenizer has no authenticated semantic fingerprint")
    vocab_size = tokenizer.get_vocab_size()
    document_boundary_token_id = tokenizer.get_bos_token_id()
    if (
        isinstance(document_boundary_token_id, bool)
        or not isinstance(document_boundary_token_id, int)
        or document_boundary_token_id < 0
    ):
        raise RuntimeError("Document boundary masking requires a non-negative integer BOS token id")
    p0_data_audit: dict[str, Any] | None = None
    p0_data_audit_provenance: dict[str, object] | None = None
    if args.data_audit_report:
        audit_result = [None]
        if not ddp or master_process:
            try:
                audit_result[0] = (load_verified_data_audit_snapshot(
                    args.data_audit_report, require_p0=True,
                ), None)
            except Exception as exc:
                if not ddp:
                    raise
                audit_result[0] = (None, f"{type(exc).__name__}: {exc}")
        if ddp:
            dist.broadcast_object_list(audit_result, src=0)
        audit_snapshot, audit_error = audit_result[0]
        if audit_error is not None:
            raise RuntimeError(f"P0 data audit verification failed: {audit_error}")
        p0_data_audit, p0_data_audit_provenance = audit_snapshot
        tokenizer_mismatch = (
            p0_data_audit["tokenizer_fingerprint"] != runtime_tokenizer_fingerprint
        )
        if ddp:
            mismatch = torch.tensor(int(tokenizer_mismatch), device=device)
            dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
            tokenizer_mismatch = bool(mismatch.item())
        if tokenizer_mismatch:
            raise ValueError(
                "--data-audit-report tokenizer fingerprint does not match the selected tokenizer"
            )
    data_catalog_evidence: dict[str, object] | None = None
    if args.data_catalog:
        catalog_payload: list[dict[str, object] | None] = [None]
        if not ddp or master_process:
            try:
                catalog, file_identity, verification = load_verified_data_catalog_snapshot(
                    args.data_catalog,
                    source_root=args.data_catalog_root,
                    token_counter=lambda text: len(tokenizer.encode_ordinary(text)),
                    tokenizer_fingerprint=runtime_tokenizer_fingerprint,
                    require_frozen=True,
                    require_training_eligible=True,
                )
                catalog_tokenizer = catalog["training_manifest"]["tokenizer_fingerprint"]
                if catalog_tokenizer != runtime_tokenizer_fingerprint:
                    raise ValueError(
                        "--data-catalog tokenizer fingerprint does not match the selected tokenizer"
                    )
                catalog_payload[0] = {
                    "ok": True,
                    "evidence": {
                        "schema": "nanochat.base_training_data_catalog_binding.v1",
                        "file_identity": file_identity,
                        "verification": verification,
                    },
                }
            except Exception as exc:
                catalog_payload[0] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        if ddp:
            dist.broadcast_object_list(catalog_payload, src=0)
        catalog_result = catalog_payload[0]
        if not isinstance(catalog_result, dict) or catalog_result.get("ok") is not True:
            error = (
                catalog_result.get("error", "unknown error")
                if isinstance(catalog_result, dict)
                else "no verification result"
            )
            raise RuntimeError(f"frozen data-catalog verification failed: {error}")
        evidence = catalog_result.get("evidence")
        if not isinstance(evidence, dict):
            raise RuntimeError("frozen data-catalog verification returned no evidence")
        data_catalog_evidence = evidence
        print0(
            "Frozen governance catalog authenticated: "
            f"{evidence['verification']['catalog_fingerprint']}"
        )
    audited_custom_manifest = None
    if p0_data_audit is not None:
        corpus_layout = p0_data_audit.get("corpus_layout")
        if isinstance(corpus_layout, dict):
            candidate_manifest = corpus_layout.get("custom_manifest")
            if isinstance(candidate_manifest, dict):
                audited_custom_manifest = candidate_manifest
    parquet_catalog_binding = (
        audited_custom_manifest.get("governance_catalog")
        if audited_custom_manifest is not None
        else None
    )
    if data_catalog_evidence is not None:
        expected_parquet_binding = governance_catalog_binding(
            data_catalog_evidence["file_identity"],
            data_catalog_evidence["verification"],
        )
        if parquet_catalog_binding != expected_parquet_binding:
            raise ValueError(
                "authenticated Parquet corpus is not bound to the selected frozen data catalog"
            )
        print0("Frozen governance catalog exactly matches the Parquet conversion manifest")
    elif parquet_catalog_binding is not None:
        raise ValueError(
            "authenticated Parquet corpus is governance-catalog-bound; provide the matching "
            "--data-catalog and --data-catalog-root"
        )
    raw_data_freeze: dict[str, Any] | None = None
    loader_data_dir = os.path.realpath(os.fspath(args.data_dir))
    if p0_data_audit is not None:
        audited_data_dir_value = p0_data_audit.get("data_dir")
        if not isinstance(audited_data_dir_value, str):
            raise ValueError("--data-audit-report data_dir must be a string")
        audited_data_dir = os.path.realpath(audited_data_dir_value)
        directory_mismatch = loader_data_dir != audited_data_dir
        if ddp:
            mismatches = [None] * ddp_world_size
            dist.all_gather_object(mismatches, loader_data_dir if directory_mismatch else None)
            directory_mismatch = any(path is not None for path in mismatches)
        if directory_mismatch:
            raise ValueError(
                "--data-audit-report covers a different raw corpus directory on at least one rank: "
                f"training={loader_data_dir!r}, audit={audited_data_dir!r}"
            )
        if ddp:
            freeze_payload: list[dict[str, Any] | None] = [None]
            if master_process:
                try:
                    freeze_payload[0] = {
                        "ok": True,
                        "freeze": pin_audited_raw_parquet_files(
                            loader_data_dir,
                            p0_data_audit["data_fingerprint_files"],
                            p0_data_audit["data_fingerprint"],
                        ),
                    }
                except Exception as exc:
                    freeze_payload[0] = {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            dist.broadcast_object_list(freeze_payload, src=0)
            freeze_result = freeze_payload[0]
            if not isinstance(freeze_result, dict):
                raise RuntimeError("P0 raw parquet freeze validation returned no result")
            if freeze_result.get("ok") is not True:
                raise RuntimeError(
                    "P0 raw parquet freeze validation failed: "
                    + str(freeze_result.get("error", "unknown error"))
                )
            freeze_value = freeze_result.get("freeze")
            if not isinstance(freeze_value, dict):
                raise RuntimeError("P0 raw parquet freeze result has no valid freeze payload")
            raw_data_freeze = freeze_value
            local_error = None
            try:
                directory_signature = stat_signature(os.stat(loader_data_dir))
                assert_exact_parquet_file_set(loader_data_dir, raw_data_freeze["parquet_paths"])
                for path, contract in raw_data_freeze["file_contracts"].items():
                    with open(path, "rb"):
                        pass
                    signatures = {path: contract["signature"]}
                    contract["signature"] = verify_file_contract(path, contract, signatures)
                assert_exact_parquet_file_set(loader_data_dir, raw_data_freeze["parquet_paths"])
                if directory_signature != stat_signature(os.stat(loader_data_dir)):
                    raise RuntimeError("P0 corpus directory changed during rank-local verification")
                raw_data_freeze["directory_contract"]["signature"] = directory_signature
            except Exception as exc:
                local_error = f"rank {ddp_rank}: {type(exc).__name__}: {exc}"
            rank_errors = [None] * ddp_world_size
            dist.all_gather_object(rank_errors, local_error)
            if any(rank_errors):
                raise RuntimeError("P0 corpus inaccessible or changed: " + "; ".join(filter(None, rank_errors)))
        else:
            raw_data_freeze = pin_audited_raw_parquet_files(
                loader_data_dir,
                p0_data_audit["data_fingerprint_files"],
                p0_data_audit["data_fingerprint"],
            )
        if raw_data_freeze is None:
            raise RuntimeError("P0 raw parquet freeze was not initialized")
        print0(
            "P0 raw parquet snapshot authenticated: "
            f"{len(raw_data_freeze['parquet_paths']):,} frozen shards"
        )
    base_data_mix = None
    if args.data_mix_config:
        if raw_data_freeze is None:
            raise RuntimeError("BASE data mixture requires an authenticated raw-data freeze")
        base_data_mix = load_base_data_mix(
            args.data_mix_config,
            data_root=raw_data_freeze["data_root"],
            allowed_train_paths=raw_data_freeze["split_paths"]["train"],
        )
        if is_ddp_initialized():
            mix_fingerprints = [None] * ddp_world_size
            dist.all_gather_object(
                mix_fingerprints,
                base_data_mix["fingerprint"],
            )
            if any(fingerprint != mix_fingerprints[0] for fingerprint in mix_fingerprints[1:]):
                raise RuntimeError(
                    "BASE data-mix manifest differs across ranks; every rank must "
                    "read the same normalized authenticated configuration"
                )
        print0(
            "BASE data mixture authenticated: "
            f"{len(base_data_mix['config']['components'])} components, "
            f"{len(base_data_mix['train_paths'])} unique shards / "
            f"{base_data_mix['weighted_shard_occurrences']} weighted occurrences "
            f"({base_data_mix['weight_semantics']}), "
            f"{base_data_mix['fingerprint']}"
        )

    if raw_data_freeze is not None:
        explicit_train_parquet_paths = tuple(
            str(path) for path in raw_data_freeze["split_paths"]["train"]
        )
        explicit_val_parquet_paths = tuple(str(path) for path in raw_data_freeze["split_paths"]["val"])
    else:
        explicit_parquet_paths = tuple(
            os.path.realpath(path) for path in list_parquet_files(loader_data_dir)
        )
        explicit_train_parquet_paths = tuple(select_parquet_paths(explicit_parquet_paths, "train"))
        explicit_val_parquet_paths = tuple(select_parquet_paths(explicit_parquet_paths, "val"))
    if base_data_mix is not None:
        explicit_train_parquet_paths = tuple(base_data_mix["train_paths"])
        explicit_train_path_weights = tuple(base_data_mix["train_path_weights"])
    else:
        explicit_train_path_weights = (1,) * len(explicit_train_parquet_paths)
    explicit_val_path_weights = (1,) * len(explicit_val_parquet_paths)
    if (
        not explicit_train_parquet_paths
        or not explicit_val_parquet_paths
        or len(explicit_train_path_weights) != len(explicit_train_parquet_paths)
    ):
        raise RuntimeError(
            "BASE compact weighted data order requires explicit non-empty train/val "
            "paths and one train weight per path; start a new training lineage"
        )
    print0(
        "BASE data order: "
        f"algorithm={COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM}, "
        f"train_paths={len(explicit_train_parquet_paths)}, "
        f"val_paths={len(explicit_val_parquet_paths)}, "
        "weights=explicit"
    )

    resume_checkpoint_selector = args.resume_from_step if args.resume_from_step != -1 else None
    expected_legacy_best_version = None
    if args.resume_latest:
        latest_selection = resolve_latest_base_resume(
            checkpoint_dir,
            fsdp2_enabled=fsdp2_enabled,
        )
        args.resume_from_step = latest_selection["step"]
        resume_checkpoint_selector = latest_selection["selector"]
        expected_legacy_best_version = latest_selection["resolved_best_version"]
        user_config["resume_from_step_resolved"] = args.resume_from_step
        user_config["resume_checkpoint_selector"] = resume_checkpoint_selector
        print0(
            "Resolved --resume-latest to the newest committed checkpoint: "
            f"step={args.resume_from_step}, selector={resume_checkpoint_selector!r}, "
            f"formats={','.join(latest_selection['formats'])}"
        )
    elif args.resume_best:
        if fsdp2_enabled:
            best_pointer = load_best_distributed_pointer(checkpoint_dir)
            args.resume_from_step = best_pointer["step"]
            resume_checkpoint_selector = args.resume_from_step
            user_config["resume_best_pointer"] = {
                "checkpoint": best_pointer.get("checkpoint"),
                "metric": best_pointer.get("metric"),
                "value": best_pointer.get("value"),
            }
            pointer_description = (
                f"FSDP2 checkpoint ({best_pointer.get('metric')}={best_pointer.get('value')})"
            )
        else:
            best_pointer = load_versioned_legacy_base_best(checkpoint_dir)
            args.resume_from_step = best_pointer["step"]
            resume_checkpoint_selector = "best"
            expected_legacy_best_version = best_pointer["pointer"]["version"]
            user_config["resume_best_pointer"] = {
                "version": expected_legacy_best_version,
                "world_size": best_pointer["world_size"],
            }
            pointer_description = f"legacy version {expected_legacy_best_version}"
        user_config["resume_from_step_resolved"] = args.resume_from_step
        user_config["resume_checkpoint_selector"] = resume_checkpoint_selector
        print0(
            "Resolved --resume-best to authenticated BASE checkpoint "
            f"step {args.resume_from_step}: {pointer_description}"
        )
    if resuming:
        latest_resume_commit = require_latest_resume_checkpoint(
            checkpoint_dir,
            args.resume_from_step,
        )
        print0(
            "BASE state/cursor resume latest-commit preflight passed: "
            f"step={latest_resume_commit['step']} "
            f"formats={','.join(latest_resume_commit['formats'])}"
        )
    model_data = optimizer_data = None
    meta_data: dict[str, Any] = {}
    resume_model_config: GPTConfig | None = None
    inherited_training_horizon_source: str | None = None
    inherited_target_training_tokens: int | None = None
    context_length_migration = False
    parent_checkpoint = None
    conversion_method = "pretrain_from_scratch"
    if resuming:
        print0(
            f"Resuming optimization from step {args.resume_from_step} "
            f"(selector={resume_checkpoint_selector!r})"
        )
        if fsdp2_enabled:
            meta_data = load_distributed_checkpoint_metadata(
                checkpoint_dir,
                args.resume_from_step,
                distributed_backend="fsdp2",
            )
        else:
            model_data, optimizer_data, meta_data = load_checkpoint(
                checkpoint_dir,
                resume_checkpoint_selector,
                device,
                load_optimizer=True,
                rank=ddp_rank,
            )
            if resume_checkpoint_selector == "best":
                loaded_best_version = meta_data.get(RESOLVED_BEST_VERSION_KEY)
                if loaded_best_version != expected_legacy_best_version:
                    raise RuntimeError(
                        "legacy best checkpoint changed between selector resolution and "
                        "authenticated model/optimizer loading: "
                        f"selected={expected_legacy_best_version!r}, "
                        f"loaded={loaded_best_version!r}"
                    )
        if "model_config" not in meta_data:
            raise SystemExit(
                "Cannot resume: checkpoint metadata has no model_config. "
                "Use a checkpoint with architecture metadata or start a new run."
            )
        validate_tokenizer_fingerprint(
            meta_data.get("tokenizer_fingerprint"),
            runtime_tokenizer_fingerprint,
            source=(
                f"{checkpoint_dir} selector {resume_checkpoint_selector!r} "
                f"(step {args.resume_from_step})"
            ),
        )
        saved_seed = meta_data.get("user_config", {}).get("seed", 42)
        if saved_seed != args.seed:
            raise SystemExit(
                f"Cannot resume with --seed={args.seed}; checkpoint was trained with seed={saved_seed}. "
                "State/cursor stochastic replay requires the same seed."
            )
        saved_compute_dtype = meta_data.get("compute_dtype")
        runtime_compute_dtype = str(COMPUTE_DTYPE)
        if saved_compute_dtype != runtime_compute_dtype:
            raise SystemExit(
                "Cannot resume with a different or unrecorded compute dtype: "
                f"checkpoint={saved_compute_dtype!r}, runtime={runtime_compute_dtype!r}. "
                "State/cursor resume requires identical numerical precision."
            )
        if p0_data_audit is not None:
            if p0_data_audit_provenance is None:
                raise RuntimeError("P0 data-audit provenance was not initialized")
            for field in ("data_fingerprint", "tokenizer_fingerprint"):
                if meta_data.get(field) != p0_data_audit[field]:
                    raise SystemExit(
                        f"Cannot resume: checkpoint {field}={meta_data.get(field)!r} differs "
                        f"from --data-audit-report {field}={p0_data_audit[field]!r}"
                    )
            stored_audit = meta_data.get("data_audit")
            if stored_audit is not None and (
                not isinstance(stored_audit, dict)
                or stored_audit.get("sha256") != p0_data_audit_provenance["sha256"]
            ):
                raise SystemExit(
                    "Cannot resume with a different data-audit artifact: "
                    f"checkpoint={stored_audit!r}, runtime={p0_data_audit_provenance!r}"
                )
        stored_catalog = meta_data.get("data_catalog")
        if stored_catalog != data_catalog_evidence:
            raise SystemExit(
                "Cannot resume with a different or missing frozen data catalog: "
                f"checkpoint={stored_catalog!r}, runtime={data_catalog_evidence!r}"
            )
        checkpoint_config_dict = normalize_gpt_config_dict(meta_data["model_config"])
        resume_model_config = GPTConfig(**checkpoint_config_dict)
        parent_checkpoint = {
            "source": "base",
            "model_tag": output_dirname,
            "step": args.resume_from_step,
        }
        if meta_data.get(CHECKPOINT_SHA256_KEY) is not None:
            parent_checkpoint[CHECKPOINT_SHA256_KEY] = meta_data[CHECKPOINT_SHA256_KEY]
        conversion_method = "resume_training"
        checkpoint_head_dim = resume_model_config.n_embd // resume_model_config.n_head

        def same_arch_value(requested, checkpoint):
            if isinstance(requested, bool) or isinstance(checkpoint, bool):
                return requested == checkpoint
            if isinstance(requested, (int, float)) and isinstance(checkpoint, (int, float)):
                return math.isclose(float(requested), float(checkpoint), rel_tol=1e-12, abs_tol=0.0)
            return requested == checkpoint

        conflicts = []

        def check_explicit(flags, option, requested, checkpoint, checkpoint_name):
            if cli_option_was_provided(*flags) and not same_arch_value(requested, checkpoint):
                conflicts.append(
                    f"{option}={requested!r} conflicts with checkpoint {checkpoint_name}={checkpoint!r}"
                )

        check_explicit(("--depth",), "--depth", args.depth, resume_model_config.n_layer, "n_layer")
        check_explicit(("--head-dim",), "--head-dim", args.head_dim, checkpoint_head_dim, "head_dim")
        requested_kv_heads = resume_model_config.n_head if args.kv_heads == 0 else args.kv_heads
        check_explicit(
            ("--kv-heads",),
            "--kv-heads",
            requested_kv_heads,
            resume_model_config.n_kv_head,
            "n_kv_head",
        )
        if cli_option_was_provided("--gqa-group-size"):
            if (
                args.gqa_group_size > resume_model_config.n_head
                or resume_model_config.n_head % (args.gqa_group_size or 1)
            ):
                conflicts.append(
                    f"--gqa-group-size={args.gqa_group_size!r} must divide checkpoint "
                    f"query heads={resume_model_config.n_head!r}"
                )
            else:
                requested_kv_heads = resume_model_config.n_head // (args.gqa_group_size or 1)
                check_explicit(
                    ("--gqa-group-size",),
                    "--gqa-group-size",
                    requested_kv_heads,
                    resume_model_config.n_kv_head,
                    "n_kv_head",
                )
        if cli_option_was_provided("--aspect-ratio"):
            requested_dim = (
                (resume_model_config.n_layer * args.aspect_ratio + checkpoint_head_dim - 1)
                // checkpoint_head_dim
            ) * checkpoint_head_dim
            if requested_dim != resume_model_config.n_embd:
                conflicts.append(
                    f"--aspect-ratio={args.aspect_ratio!r} implies n_embd={requested_dim}, "
                    f"but checkpoint n_embd={resume_model_config.n_embd!r}"
                )
        check_explicit(
            ("--norm-eps",), "--norm-eps", args.norm_eps, resume_model_config.norm_eps, "norm_eps"
        )
        check_explicit(
            ("--rope-theta",),
            "--rope-theta",
            args.rope_theta,
            resume_model_config.rope_theta,
            "rope_theta",
        )
        check_explicit(
            ("--rope-scaling",),
            "--rope-scaling",
            args.rope_scaling,
            resume_model_config.rope_scaling,
            "rope_scaling",
        )
        check_explicit(
            ("--rope-scale",),
            "--rope-scale",
            args.rope_scale,
            resume_model_config.rope_scale,
            "rope_scale",
        )
        check_explicit(
            ("--attention-pattern",),
            "--attention-pattern",
            args.attention_pattern,
            resume_model_config.attention_pattern,
            "attention_pattern",
        )
        check_explicit(
            ("--local-attention-window",),
            "--local-attention-window",
            args.local_attention_window,
            resume_model_config.local_attention_window,
            "local_attention_window",
        )
        check_explicit(
            ("--global-attention-tokens",),
            "--global-attention-tokens",
            args.global_attention_tokens,
            resume_model_config.global_attention_tokens,
            "global_attention_tokens",
        )
        check_explicit(
            ("--qk-norm", "--no-qk-norm"),
            "--qk-norm",
            args.qk_norm,
            resume_model_config.qk_norm,
            "qk_norm",
        )
        check_explicit(
            ("--mlp-activation",),
            "--mlp-activation",
            args.mlp_activation,
            resume_model_config.mlp_activation,
            "mlp_activation",
        )
        check_explicit(
            ("--mlp-hidden-mult",),
            "--mlp-hidden-mult",
            args.mlp_hidden_mult,
            resume_model_config.mlp_hidden_mult,
            "mlp_hidden_mult",
        )
        check_explicit(
            ("--tie-embedding", "--no-tie-embedding"),
            "--tie-embedding",
            args.tie_embedding,
            resume_model_config.tie_embedding,
            "tie_embedding",
        )
        check_explicit(
            ("--lm-head-bias", "--no-lm-head-bias"),
            "--lm-head-bias",
            args.lm_head_bias,
            resume_model_config.lm_head_bias,
            "lm_head_bias",
        )
        check_explicit(
            ("--qkv-fusion", "--no-qkv-fusion"),
            "--qkv-fusion",
            args.qkv_fusion,
            resume_model_config.qkv_fusion,
            "qkv_fusion",
        )
        check_explicit(
            ("--residual-init",),
            "--residual-init",
            args.residual_init,
            resume_model_config.residual_init,
            "residual_init",
        )
        if conflicts:
            raise SystemExit(
                "Cannot resume with architecture overrides that differ from the checkpoint:\n  - "
                + "\n  - ".join(conflicts)
                + "\nCheckpoint architecture is authoritative. Remove the conflicting flags or start "
                "a new run; only --max-seq-len may migrate during resume."
            )

        requested_max_seq_len = args.max_seq_len
        if cli_option_was_provided("--max-seq-len"):
            context_length_migration = requested_max_seq_len != resume_model_config.sequence_len
        else:
            args.max_seq_len = resume_model_config.sequence_len

        # Mirror the resolved architecture back into args for scheduling, logging,
        # and the d12 scaling-law reference without rebuilding the resumed model.
        source_user_config = meta_data.get("user_config", {})
        if not isinstance(source_user_config, dict):
            raise SystemExit("Cannot resume: checkpoint user_config must be an object")

        saved_optimizer_impl = meta_data.get("optimizer_impl")
        saved_user_optimizer_impl = source_user_config.get("optimizer_impl")
        if saved_optimizer_impl not in {"muon", "adamw"}:
            raise SystemExit(
                "Cannot resume: checkpoint optimizer_impl must be 'muon' or 'adamw'"
            )
        if saved_user_optimizer_impl != saved_optimizer_impl:
            raise SystemExit(
                "Cannot resume: checkpoint optimizer metadata is inconsistent between "
                f"optimizer_impl={saved_optimizer_impl!r} and "
                f"user_config.optimizer_impl={saved_user_optimizer_impl!r}"
            )
        if optimizer_impl_explicit and args.optimizer_impl != saved_optimizer_impl:
            raise SystemExit(
                f"Cannot resume with --optimizer-impl={args.optimizer_impl}; checkpoint uses "
                f"{saved_optimizer_impl}. Start a new lineage to change optimizers."
            )
        args.optimizer_impl = saved_optimizer_impl

        def inherit_optimizer_number(attribute, option, *, positive=False):
            try:
                saved_value = require_resume_counter_number(
                    source_user_config.get(attribute),
                    f"BASE checkpoint user_config.{attribute}",
                    minimum=0.0,
                )
            except ValueError as exc:
                raise SystemExit(f"Cannot resume: {exc}") from exc
            if positive and saved_value <= 0.0:
                raise SystemExit(
                    f"Cannot resume: checkpoint {attribute} must be positive"
                )
            requested_value = getattr(args, attribute)
            options = (option, "--matrix-weight-decay") if option == "--weight-decay" else (option,)
            if cli_option_was_provided(*options) and not math.isclose(
                requested_value,
                saved_value,
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                raise SystemExit(
                    f"Cannot resume with {option}={requested_value}; checkpoint uses {saved_value}"
                )
            setattr(args, attribute, saved_value)

        inherit_optimizer_number("weight_decay", "--weight-decay")
        inherit_optimizer_number("grad_clip_norm", "--grad-clip-norm")
        try:
            inherit_adamw_decay_overrides(args, source_user_config)
        except (TypeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        for name, flag, default in MUON_DECAY_FLAGS:
            if source_user_config.get(name) is not None:
                inherit_optimizer_number(name, flag)
            elif getattr(args, name) is not None:
                if getattr(args, name) != default:
                    raise SystemExit(f"Cannot resume with {flag}; checkpoint uses {default:g}")
                setattr(args, name, None)

        try:
            saved_muon_extensions = normalize_muon_extensions(
                source_user_config.get("experimental_muon_extensions", "")
            )
        except ValueError as exc:
            raise SystemExit(
                f"Cannot resume: invalid checkpoint experimental Muon extensions: {exc}"
            ) from exc

        if saved_optimizer_impl == "adamw":
            irrelevant_muon_flags = sorted(
                {
                    "--embedding-lr",
                    "--unembedding-lr",
                    "--matrix-lr",
                }.intersection(cli_flags)
            )
            if irrelevant_muon_flags:
                raise SystemExit(
                    "AdamW resume does not accept Muon-only learning-rate flags: "
                    + ", ".join(irrelevant_muon_flags)
                )
            if saved_muon_extensions:
                raise SystemExit(
                    "Cannot resume: AdamW checkpoint contains experimental Muon extensions"
                )
            try:
                saved_adamw_lr = require_resume_counter_number(
                    source_user_config.get("adamw_lr"),
                    "BASE checkpoint user_config.adamw_lr",
                    minimum=0.0,
                )
            except ValueError as exc:
                raise SystemExit(f"Cannot resume: {exc}") from exc
            if saved_adamw_lr <= 0.0:
                raise SystemExit("Cannot resume: checkpoint AdamW learning rate must be positive")
            if adamw_lr_explicit and not math.isclose(
                args.adamw_lr,
                saved_adamw_lr,
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                raise SystemExit(
                    f"Cannot resume with --adamw-lr={args.adamw_lr}; checkpoint uses "
                    f"{saved_adamw_lr}"
                )
            saved_adamw_fused = source_user_config.get("adamw_fused", "off")
            if saved_adamw_fused not in {"off", "on", "auto"}:
                raise SystemExit(
                    "Cannot resume: checkpoint adamw_fused must be 'off', 'on', or 'auto'"
                )
            if adamw_fused_explicit and args.adamw_fused != saved_adamw_fused:
                raise SystemExit(
                    f"Cannot resume with --adamw-fused={args.adamw_fused}; checkpoint uses "
                    f"{saved_adamw_fused}"
                )
            if cli_option_was_provided("--experimental-muon-extensions") and muon_extensions:
                raise SystemExit(
                    "--experimental-muon-extensions is only valid with --optimizer-impl=muon"
                )
            args.adamw_lr = saved_adamw_lr
            args.adamw_fused = saved_adamw_fused
            args.experimental_muon_extensions = ""
            muon_extensions = ()
        else:
            inherit_optimizer_number("embedding_lr", "--embedding-lr")
            inherit_optimizer_number("unembedding_lr", "--unembedding-lr")
            inherit_optimizer_number("matrix_lr", "--matrix-lr")
            try:
                validate_learning_rates(
                    (
                        ("--embedding-lr", args.embedding_lr),
                        ("--unembedding-lr", args.unembedding_lr),
                        ("--matrix-lr", args.matrix_lr),
                    ),
                    subject="checkpoint Muon policy",
                )
            except ValueError as exc:
                raise SystemExit(f"Cannot resume: {exc}") from exc
            if adamw_lr_explicit:
                raise SystemExit("--adamw-lr is only valid with --optimizer-impl=adamw")
            if adamw_fused_explicit and args.adamw_fused != "off":
                raise SystemExit("--adamw-fused is only valid with --optimizer-impl=adamw")
            if (
                cli_option_was_provided("--experimental-muon-extensions")
                and muon_extensions != saved_muon_extensions
            ):
                raise SystemExit(
                    "Cannot resume with experimental Muon extensions that differ from the checkpoint"
                )
            args.adamw_lr = None
            args.adamw_fused = "off"
            args.experimental_muon_extensions = ",".join(saved_muon_extensions)
            muon_extensions = saved_muon_extensions

        if fsdp2_enabled and args.optimizer_impl != "adamw":
            raise SystemExit("--distributed-backend=fsdp2 requires an AdamW checkpoint")

        source_aspect_ratio = source_user_config.get("aspect_ratio")
        if not cli_option_was_provided("--device-batch-size"):
            args.device_batch_size = int(
                meta_data.get(
                    "device_batch_size",
                    source_user_config.get("device_batch_size", args.device_batch_size),
                )
            )
        if not cli_option_was_provided("--total-batch-size"):
            args.total_batch_size = int(
                meta_data.get(
                    "total_batch_size",
                    source_user_config.get("total_batch_size", args.total_batch_size),
                )
            )
        if not cli_option_was_provided("--batch-size-schedule"):
            args.batch_size_schedule = meta_data.get(
                "batch_size_schedule",
                source_user_config.get("batch_size_schedule", args.batch_size_schedule),
            )
        try:
            checkpoint_training_horizon = require_resume_counter_int(
                meta_data.get("training_horizon_steps"),
                "BASE checkpoint training_horizon_steps",
                minimum=1,
            )
        except ValueError as exc:
            raise SystemExit(f"Cannot resume: {exc}") from exc
        inherited_training_horizon_source = meta_data.get("training_horizon_source")
        if inherited_training_horizon_source not in {
            "explicit_steps",
            "target_flops",
            "tokens_per_matmul_param",
            "max_train_tokens",
        }:
            raise SystemExit(
                "Cannot resume: checkpoint training_horizon_source is missing or unsupported"
            )
        saved_target_training_tokens = meta_data.get("target_training_tokens")
        if inherited_training_horizon_source in {"tokens_per_matmul_param", "max_train_tokens"}:
            try:
                inherited_target_training_tokens = require_resume_counter_int(
                    saved_target_training_tokens,
                    "BASE checkpoint target_training_tokens",
                    minimum=1,
                )
            except ValueError as exc:
                raise SystemExit(f"Cannot resume: {exc}") from exc
        elif saved_target_training_tokens is not None:
            raise SystemExit(
                "Cannot resume: checkpoint target_training_tokens is only valid for a "
                "tokens_per_matmul_param or max_train_tokens horizon"
            )
        args.num_iterations = checkpoint_training_horizon
        args.target_flops = -1.0
        args.target_tokens_per_param = None
        args.depth = resume_model_config.n_layer
        args.head_dim = checkpoint_head_dim
        args.kv_heads = (
            0
            if resume_model_config.n_kv_head == resume_model_config.n_head
            else resume_model_config.n_kv_head
        )
        args.gqa_group_size = 0
        if not cli_option_was_provided("--aspect-ratio") and source_aspect_ratio is not None:
            args.aspect_ratio = source_aspect_ratio
        elif not cli_option_was_provided("--aspect-ratio"):
            args.aspect_ratio = max(1, resume_model_config.n_embd // resume_model_config.n_layer)
        args.norm_eps = resume_model_config.norm_eps
        args.rope_theta = resume_model_config.rope_theta
        args.rope_scaling = resume_model_config.rope_scaling
        args.rope_scale = resume_model_config.rope_scale
        args.attention_pattern = resume_model_config.attention_pattern
        args.local_attention_window = resume_model_config.local_attention_window
        args.global_attention_tokens = resume_model_config.global_attention_tokens
        args.tie_embedding = resume_model_config.tie_embedding
        args.lm_head_bias = resume_model_config.lm_head_bias
        args.qk_norm = resume_model_config.qk_norm
        args.mlp_activation = resume_model_config.mlp_activation
        args.mlp_hidden_mult = resume_model_config.mlp_hidden_mult
        args.qkv_fusion = resume_model_config.qkv_fusion
        args.residual_init = resume_model_config.residual_init
        if not activation_checkpointing_explicit:
            args.activation_checkpointing_mode = resume_model_config.activation_checkpointing_mode
            args.activation_checkpointing_interval = (
                resume_model_config.activation_checkpointing_interval
            )
            args.activation_checkpointing_layers = resume_model_config.activation_checkpointing_layers
        args.activation_checkpointing = args.activation_checkpointing_mode != "none"
        if context_length_migration:
            raise SystemExit(
                "BASE state/cursor resume cannot migrate context length. "
                "Export the checkpoint as a model-only parent and start a new lineage instead."
            )

    if args.tie_embedding and args.optimizer_impl == "muon":
        resume_guidance = (
            " An existing tied+Muon checkpoint cannot resume optimizer state under the "
            "safe optimizer policy; start a new model lineage with AdamW."
            if resuming
            else ""
        )
        raise SystemExit(
            "tie_embedding=True requires --optimizer-impl=adamw with an explicit "
            "--adamw-lr; tied+Muon is prohibited because the shared input/output "
            "matrix has conflicting learning-rate semantics and no validated Muon LR policy in "
            f"validation.{resume_guidance}"
        )

    user_config.update(vars(args))

    # -----------------------------------------------------------------------------
    # Tokenizer bundle was pinned before checkpoint resolution so a concurrent
    # candidate promotion cannot mix identity, runtime ranks and token_bytes.
    print0(f"Vocab size: {vocab_size:,}")

    # -----------------------------------------------------------------------------
    # Initialize the Model


    def resolve_kv_heads(num_heads, *, context):
        if args.gqa_group_size:
            if args.gqa_group_size <= num_heads and num_heads % args.gqa_group_size == 0:
                return num_heads // args.gqa_group_size
            if context == "requested":
                raise ValueError(
                    f"--gqa-group-size {args.gqa_group_size} must divide query heads "
                    f"{num_heads} and be <= query heads"
                )
            print0(
                f"Reference {context} uses n_kv_head={num_heads}; requested "
                f"--gqa-group-size {args.gqa_group_size} is incompatible with "
                f"{num_heads} query heads"
            )
            return num_heads
        if args.kv_heads == 0:
            return num_heads
        if args.kv_heads <= num_heads and num_heads % args.kv_heads == 0:
            return args.kv_heads
        if context == "requested":
            raise ValueError(
                f"--kv-heads {args.kv_heads} must divide query heads {num_heads} and be <= query heads"
            )
        print0(
            f"Reference {context} uses n_kv_head={num_heads}; requested --kv-heads {args.kv_heads} is incompatible with {num_heads} query heads"
        )
        return num_heads


    def build_model_meta(depth, *, context="requested"):
        """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
        # Model dim is nudged up to nearest multiple of head_dim for clean division
        # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
        base_dim = depth * args.aspect_ratio
        model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
        num_heads = model_dim // args.head_dim
        num_kv_heads = resolve_kv_heads(num_heads, context=context)
        config = GPTConfig.from_cli(
            vars(args),
            vocab_size=vocab_size,
            n_layer=depth,
            n_head=num_heads,
            n_kv_head=num_kv_heads,
            n_embd=model_dim,
        )
        with torch.device("meta"):
            return GPT(config)


    # Build the model, move to device, init the weights
    if resuming:
        if resume_model_config is None:
            raise RuntimeError("BASE resume model configuration was not initialized")
        if resume_model_config.vocab_size != vocab_size:
            raise SystemExit(
                f"Cannot resume: checkpoint vocab_size={resume_model_config.vocab_size} "
                f"does not match tokenizer vocab_size={vocab_size}."
            )
        if fsdp2_enabled:
            with torch.device("meta"):
                model = GPT(resume_model_config)
        else:
            model_data = normalize_compiled_model_state_keys(
                model_data,
                source="base training resume checkpoint",
            )
            model = validate_checkpoint_model_structure(
                model_data,
                resume_model_config,
                source="base training resume checkpoint",
            )
    else:
        model = build_model_meta(args.depth)  # 1) Build on meta device (only shapes/dtypes, no data)

    training_attention_backend, attention_backend_reason = validate_training_attention(
        args.attention_backend, model_config=model.config, device=device, dtype=COMPUTE_DTYPE
    )
    print0(f"Attention backend: {training_attention_backend} ({attention_backend_reason})")
    if training_attention_backend == "torch_sdpa" and model.config.attention_pattern == "alternating_local_global":
        print0("Local/global attention with SDPA uses an explicit dense mask.")
    model.configure_activation_checkpointing(
        args.activation_checkpointing_mode,
        interval=args.activation_checkpointing_interval,
        layers=args.activation_checkpointing_layers,
    )
    if args.activation_checkpointing_mode == "full":
        activation_checkpointing_fraction = 1.0
    elif args.activation_checkpointing_mode == "selective":
        checkpointed_layer_count = (
            len(args.activation_checkpointing_layers)
            if args.activation_checkpointing_layers
            else (model.config.n_layer + args.activation_checkpointing_interval - 1)
            // args.activation_checkpointing_interval
        )
        activation_checkpointing_fraction = checkpointed_layer_count / model.config.n_layer
    else:
        activation_checkpointing_fraction = 0.0

    memory_preflight_report = estimate_training_memory(
        model.config,
        device_batch_size=args.device_batch_size,
        world_size=ddp_world_size,
        compute_dtype=COMPUTE_DTYPE,
        activation_multiplier=args.memory_activation_multiplier,
        activation_checkpointing=args.activation_checkpointing,
        activation_checkpointing_fraction=activation_checkpointing_fraction,
        loss_impl=args.loss_impl,
        loss_chunk_size=args.loss_chunk_size,
        runtime_overhead_gib=args.memory_runtime_overhead_gib,
        gpu_memory_gib=args.memory_preflight_gib,
        optimizer_impl=args.optimizer_impl,
        distributed_backend=(
            "fsdp2" if fsdp2_enabled else "muon_zero2" if ddp_world_size > 1 else "replicated"
        ),
    )
    print0(format_training_memory_report(memory_preflight_report))
    if memory_preflight_report["fits_training"] is False:
        raise SystemExit(
            f"Memory preflight failed: estimated {memory_preflight_report['memory_gib']['training_total_per_gpu']:.2f} GiB/rank "
            f"exceeds --memory-preflight-gib={args.memory_preflight_gib:.2f}"
        )
    fsdp_mesh = None
    if fsdp2_enabled:
        # Shard the meta model before materialization so each rank never allocates
        # a full copy of large-model parameters during startup.
        fsdp_mesh = apply_fsdp2(
            model,
            device_type=device_type,
            world_size=ddp_world_size,
            param_dtype=COMPUTE_DTYPE if device_type == "cuda" else torch.float32,
            reduce_dtype=torch.float32,
            embedding_dtype=torch.float32,
            rng_seed=args.seed,
        )
        print0(f"FSDP2: enabled bottom-up across {model.config.n_layer} Transformer blocks")
    model.to_empty(
        device=device
    )  # 2) All tensors get storage on target device but with uninitialized (garbage) data
    model.init_weights(
        embedding_dtype=(
            torch.float32
            if fsdp2_enabled or (not resuming and args.optimizer_impl == "adamw")
            else None
        )
    )  # 3) Initialize local shards; FSDP2 keeps fp32 masters
    if resuming and not fsdp2_enabled:
        model.load_state_dict(model_data, strict=True, assign=True)
        del model_data  # free up this memory after the copy
    # ``to_empty``/dtype conversion and assigning checkpoint loads can replace one
    # side of a shared Parameter.  Make the checkpoint architecture authoritative
    # before compilation and optimizer grouping on both fresh and resumed runs.
    model.retie_embeddings()
    model_config = model.config
    model_config_kwargs = serialize_gpt_config(model_config)
    user_config["effective_attention_backend"] = training_attention_backend
    user_config["attention_geometry"] = {
        "n_head": model_config.n_head,
        "n_kv_head": model_config.n_kv_head,
        "gqa_group_size": model_config.n_head // model_config.n_kv_head,
        "head_dim": model_config.n_embd // model_config.n_head,
        "backend": training_attention_backend,
        "kv_cache_dtype": str(model.compute_dtype),
        "kv_cache_bytes_per_token": model.kv_bytes_per_token(),
    }
    print0(
        f"Attention heads: {model_config.n_head} query / {model_config.n_kv_head} KV "
        f"(group size {model_config.n_head // model_config.n_kv_head}, "
        f"{model.kv_bytes_per_token()} KV bytes/token)"
    )
    print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")

    if p0_data_audit is not None:
        trained_data_dir = args.data_dir
        if not trained_data_dir:
            raise ValueError("training data directory must be configured")
        audited_data_dir = p0_data_audit.get("data_dir")
        if not isinstance(audited_data_dir, str):
            raise ValueError("--data-audit-report data_dir must be a string")
        if os.path.realpath(os.fspath(trained_data_dir)) != os.path.realpath(audited_data_dir):
            raise ValueError(
                "--data-audit-report covers a different corpus directory: "
                f"training={trained_data_dir!r}, audit={audited_data_dir!r}"
            )

    training_data_fingerprint = p0_data_audit["data_fingerprint"] if p0_data_audit is not None else None
    training_data_stream = (
        build_training_data_stream_identity(training_data_fingerprint)
        if training_data_fingerprint is not None
        else None
    )
    if resuming:
        if training_data_stream is None:
            raise ValueError(
                "BASE state/cursor resume requires authenticated training-data identity; "
                "an --allow-unaudited-data checkpoint may only be used as a model-only parent"
            )
        try:
            validate_training_data_stream_identity(
                meta_data.get("training_data_stream"),
                training_data_stream,
                source=f"{checkpoint_dir} step {args.resume_from_step}",
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if resuming and training_data_fingerprint is not None:
        stored_data_fingerprint = meta_data.get("data_fingerprint")
        if stored_data_fingerprint != training_data_fingerprint:
            raise SystemExit(
                "Cannot resume with different training data: "
                f"checkpoint={stored_data_fingerprint!r}, runtime={training_data_fingerprint!r}"
            )

    if args.async_dataloader:
        stream = "dedicated" if args.dataloader_cuda_stream else "default"
        print0(f"Async dataloader enabled: prefetch={args.dataloader_prefetch}, cuda_stream={stream}")

    # -----------------------------------------------------------------------------
    # Compile the model

    if args.activation_checkpointing:
        if args.activation_checkpointing_layers:
            checkpoint_policy = "layers=" + ",".join(map(str, args.activation_checkpointing_layers))
        elif args.activation_checkpointing_mode == "selective":
            checkpoint_policy = f"every {args.activation_checkpointing_interval} layer(s)"
        else:
            checkpoint_policy = "every Transformer block"
        print0(f"Activation checkpointing: {args.activation_checkpointing_mode} ({checkpoint_policy})")
    else:
        print0("Activation checkpointing: none (disabled)")
    if args.qkv_fusion:
        print0("QKV fusion: enabled (GQA-aware single projection)")
    if args.residual_init == "depth_scaled":
        print0("Residual projection initialization: depth-scaled")
    if args.loss_impl in {"chunked", "chunked_global"}:
        print0(
            "Checkpoint-recomputed chunked cross entropy: enabled with "
            f"{args.loss_chunk_size} token rows/chunk (not a Triton fused kernel)"
        )
    elif args.loss_impl == "liger_fused":
        print0("Liger fused linear cross entropy for unweighted scalar loss; native chunked CE for token weights")
    if args.bf16_linear_autocast:
        if args.loss_impl != "full" or args.activation_checkpointing:
            raise SystemExit(
                "--bf16-linear-autocast requires --loss-impl=full and activation checkpointing disabled; "
                "checkpoint recomputation can invalidate the cache between microbatches"
            )
        enable_bf16_linear_autocast(model, loss_impl=args.loss_impl)
        print0("Experimental BF16 Linear autocast enabled")
    orig_model = model  # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
    orig_model.prepare_context(args.max_seq_len)
    if args.compile:
        model = compile_base_training_model(model, mode=args.compile_mode, device=device)
    else:
        print0("torch.compile disabled for this run")

    # -----------------------------------------------------------------------------
    # Batch-size learning-rate correction.
    num_parameters = sum(param.numel() for param in model.parameters())
    print0(f"Total model parameters: {num_parameters:,}")
    max_context_flops_per_token = orig_model.estimate_flops(args.max_seq_len)
    print0(f"Estimated FLOPs per token at max context: {max_context_flops_per_token:e}")

    B_REF = 2**19  # optimal batch size at d12 ~= 524,288 tokens (measured empirically)
    total_batch_size = args.total_batch_size
    try:
        batch_size_schedule = parse_step_value_schedule(args.batch_size_schedule, value_name="TOKENS")
    except ValueError as exc:
        raise SystemExit(f"--batch-size-schedule: {exc}") from exc
    if batch_size_schedule:
        schedule_max_batch = max(value for _, value in batch_size_schedule)
        if schedule_max_batch != total_batch_size:
            print0(
                f"Batch size schedule max is {schedule_max_batch:,} tokens; "
                f"using that as the final/reference total batch size instead of {total_batch_size:,}"
            )
            total_batch_size = schedule_max_batch
        print0(f"Batch size schedule: {format_step_value_schedule(batch_size_schedule)}")

    # Bigger batches allow higher AdamW learning rates.
    batch_lr_scale = 1.0
    batch_ratio = total_batch_size / B_REF  # B/B_ref
    if batch_ratio != 1.0 and args.optimizer_impl == "adamw":
        # SGD: linear scaling with batch size is standard (not used in nanochat)
        # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
        batch_lr_scale = batch_ratio**0.5  # η ∝ √(B/B_ref)
        print0(
            f"Scaling AdamW LR by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})"
        )
    elif batch_ratio != 1.0:
        print0("Muon LR batch scaling: disabled (no validated transfer rule from AdamW)")

    # -----------------------------------------------------------------------------
    # Initialize the optimizer. FSDP2 owns collectives and therefore uses standard AdamW.
    optimizer_owner = orig_model if fsdp2_enabled else model
    muon_decay_overrides = {
        name: getattr(args, name)
        for name, _, _ in MUON_DECAY_FLAGS
        if getattr(args, name) is not None
    }
    if args.compile_optimizer and args.optimizer_impl != "muon":
        parser.error("--compile-optimizer requires --optimizer-impl=muon")
    compile_optimizer = args.optimizer_impl == "muon" and (
        args.compile if args.compile_optimizer is None else args.compile_optimizer
    )
    user_config["compile_optimizer_resolved"] = compile_optimizer
    adamw_group_decay = adamw_decay_overrides(args)
    if args.optimizer_impl == "adamw":
        if muon_decay_overrides:
            parser.error("per-group weight decay options require --optimizer-impl=muon")
        optimizer = build_adamw_optimizer(
            optimizer_owner,
            lr=args.adamw_lr * batch_lr_scale,
            group_weight_decay=adamw_group_decay,
            weight_decay=args.weight_decay,
            fused=args.adamw_fused,
        )
    else:
        optimizer = build_muon_optimizer(
            optimizer_owner,
            unembedding_lr=args.unembedding_lr * batch_lr_scale,
            embedding_lr=args.embedding_lr * batch_lr_scale,
            matrix_lr=args.matrix_lr * batch_lr_scale,
            matrix_weight_decay=args.weight_decay,
            extensions=muon_extensions,
            compile_optimizer=compile_optimizer,
            **muon_decay_overrides,
        )
        print0(f"Muon optimizer compilation: {'enabled' if compile_optimizer else 'disabled'}")
    if fsdp2_enabled:
        validate_fsdp2_optimizer(optimizer)
    if args.optimizer_impl == "adamw":
        print0(
            "AdamW fused kernel: "
            + ("enabled" if getattr(optimizer, "nanochat_fused", False) else "disabled")
        )

    if resuming:
        if fsdp2_enabled:
            meta_data = load_distributed_checkpoint(
                checkpoint_dir,
                args.resume_from_step,
                orig_model,
                optimizer,
                distributed_backend="fsdp2",
            )
        else:
            if not restore_optimizer_state(optimizer, optimizer_data):
                raise ValueError(
                    "BASE state/cursor resume requires a compatible optimizer state; "
                    "start a new lineage explicitly instead of silently resetting momentum"
                )
            del optimizer_data

    # -----------------------------------------------------------------------------
    # GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
    if scaler is not None:
        print0("GradScaler enabled for fp16 training")

    # -----------------------------------------------------------------------------
    # Initialize the DataLoaders for train/val
    dataloader_resume_state_dict = (
        None
        if not resuming
        else select_ranked_dataloader_state(
            meta_data,
            rank=ddp_rank,
            world_size=ddp_world_size,
        )
    )
    overflow_skipped_micro_batches = 0
    overflow_skipped_updates = 0
    if resuming and isinstance(dataloader_resume_state_dict, dict):
        saved_loader_contract = dataloader_resume_state_dict.get("resume_contract")
        if isinstance(saved_loader_contract, dict):
            if not cli_option_was_provided("--dataloader-tokenizer-batch-size"):
                saved_tokenizer_batch_size = saved_loader_contract.get("tokenizer_batch_size")
                if (
                    isinstance(saved_tokenizer_batch_size, int)
                    and not isinstance(saved_tokenizer_batch_size, bool)
                    and saved_tokenizer_batch_size > 0
                ):
                    args.dataloader_tokenizer_batch_size = saved_tokenizer_batch_size
                    user_config["dataloader_tokenizer_batch_size"] = saved_tokenizer_batch_size
            if not cli_option_was_provided("--dataloader-tokenizer-threads"):
                saved_tokenizer_threads = saved_loader_contract.get("tokenizer_threads")
                if (
                    isinstance(saved_tokenizer_threads, int)
                    and not isinstance(saved_tokenizer_threads, bool)
                    and saved_tokenizer_threads > 0
                ):
                    args.dataloader_tokenizer_threads = saved_tokenizer_threads
                    user_config["dataloader_tokenizer_threads"] = saved_tokenizer_threads


    def build_val_loader():
        return tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer,
            args.device_batch_size,
            args.max_seq_len,
            split="val",
            device=device,
            crop_policy=args.crop_policy,
            data_dir=loader_data_dir,
            parquet_paths=explicit_val_parquet_paths,
            parquet_path_weights=explicit_val_path_weights,
            file_contracts=(raw_data_freeze["file_contracts"] if raw_data_freeze else None),
            directory_contract=(raw_data_freeze["directory_contract"] if raw_data_freeze else None),
            data_order_seed=args.seed,
            tokenizer_threads=args.dataloader_tokenizer_threads,
            tokenizer_batch_size=args.dataloader_tokenizer_batch_size,
        )


    target_tokens_per_micro_rank = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = target_tokens_per_micro_rank * ddp_world_size


    train_shard_components = None
    if base_data_mix is not None:
        train_shard_components = {
            os.path.realpath(os.path.join(loader_data_dir, shard)): component["name"]
            for component in base_data_mix["config"]["components"]
            for shard in component["train_shards"]
        }

    def build_train_loader(resume_state):
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer,
            args.device_batch_size,
            args.max_seq_len,
            split="train",
            device=device,
            resume_state_dict=resume_state,
            crop_policy=args.crop_policy,
            data_dir=loader_data_dir,
            parquet_paths=explicit_train_parquet_paths,
            parquet_path_weights=explicit_train_path_weights,
            parquet_components=train_shard_components,
            file_contracts=(raw_data_freeze["file_contracts"] if raw_data_freeze else None),
            directory_contract=(raw_data_freeze["directory_contract"] if raw_data_freeze else None),
            data_order_seed=args.seed,
            tokenizer_threads=args.dataloader_tokenizer_threads,
            tokenizer_batch_size=args.dataloader_tokenizer_batch_size,
        )
        return maybe_async_prefetch(
            loader,
            enabled=args.async_dataloader,
            max_prefetch=args.dataloader_prefetch,
            name=f"base_train_prefetch_T{args.max_seq_len}",
            cuda_prefetch_device=device if args.dataloader_cuda_stream else None,
        )


    # -----------------------------------------------------------------------------
    # Calculate the number of iterations we will train for and set up the various schedulers


    def estimate_training_flops_for_steps(steps):
        """Exact analytical FLOPs for the fixed sequence length and batch schedule."""
        if steps <= 0:
            return 0.0
        tokens = scheduled_value_sum(batch_size_schedule, steps, total_batch_size)
        return max_context_flops_per_token * tokens


    def resolve_target_flop_iterations(target_flops):
        """Find the integer horizon whose scheduled FLOPs are closest to the target."""
        initial = max(1, round(target_flops / (max_context_flops_per_token * total_batch_size)))
        high = initial
        while estimate_training_flops_for_steps(high) < target_flops:
            high *= 2
        low = 1
        while low < high:
            middle = (low + high) // 2
            if estimate_training_flops_for_steps(middle) < target_flops:
                low = middle + 1
            else:
                high = middle
        candidates = {low, max(1, low - 1)}
        return min(
            candidates, key=lambda steps: abs(estimate_training_flops_for_steps(steps) - target_flops)
        )


    # Resolve one authoritative explicit horizon. Fixed FLOPs is useful for
    # architecture/vocabulary A/Bs; fixed steps are useful for controlled reruns;
    # tokens-per-parameter remains an explicitly selected heuristic.
    target_training_tokens = None
    if args.target_flops > 0:
        # Support compute-budget sweeps by resolving the requested training horizon.
        num_iterations = resolve_target_flop_iterations(args.target_flops)
        training_horizon_source = "target_flops"
        print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
    elif args.num_iterations > 0:
        num_iterations = args.num_iterations
        if inherited_training_horizon_source is None:
            training_horizon_source = "explicit_steps"
            print0(f"Using user-provided number of iterations: {num_iterations:,}")
        else:
            training_horizon_source = inherited_training_horizon_source
            target_training_tokens = inherited_target_training_tokens
            print0(
                "Inherited resolved training horizon from checkpoint: "
                f"{num_iterations:,} steps ({training_horizon_source})"
            )
    elif args.max_train_tokens is not None:
        target_training_tokens = args.max_train_tokens
        num_iterations = steps_for_token_budget(
            target_training_tokens, batch_size_schedule, total_batch_size, hard_limit=True
        )
        training_horizon_source = "max_train_tokens"
        print0(f"Resolved hard training token budget: {target_training_tokens:,} slots")
    else:
        if args.target_tokens_per_param is None:
            raise ValueError(
                "scale-aware token budgeting requires --target-tokens-per-param"
            )
        effective_params = orig_model.num_training_matmul_params()
        target_training_tokens = max(1, math.ceil(args.target_tokens_per_param * effective_params))
        num_iterations = steps_for_token_budget(
            target_training_tokens,
            batch_size_schedule,
            total_batch_size,
        )
        training_horizon_source = "tokens_per_matmul_param"
        print0(
            "Calculated number of iterations from scale-aware token budget: "
            f"{num_iterations:,} steps for {effective_params:,} matmul parameters "
            f"x {args.target_tokens_per_param:g} tokens/parameter"
        )
    if num_iterations < 1:
        raise ValueError(
            "resolved training horizon is zero steps; lower --total-batch-size or increase the token/FLOP budget"
        )
    total_tokens = scheduled_value_sum(
        batch_size_schedule, num_iterations, total_batch_size
    )  # the actual number of tokens we will train for
    if training_horizon_source == "max_train_tokens" and (
        total_tokens > target_training_tokens
        or total_tokens + schedule_value_at(batch_size_schedule, num_iterations, total_batch_size)
        <= target_training_tokens
    ):
        raise ValueError("training horizon does not match the hard token budget and batch schedule")
    total_flops = estimate_training_flops_for_steps(num_iterations)
    print0(f"Total number of training tokens: {total_tokens:,}")
    training_matmul_parameters = orig_model.num_training_matmul_params()
    print0(
        "Training tokens / active matmul parameter: "
        f"{total_tokens / training_matmul_parameters:.4f}"
    )
    print0(f"Total training FLOPs estimate: {total_flops:e}")


    def expected_consumed_micro_batches(completed_updates):
        """Sum the dynamic grad-accum schedule before ``completed_updates``."""
        scheduled_tokens = scheduled_value_sum(
            batch_size_schedule,
            completed_updates,
            total_batch_size,
        )
        micro_batches, remainder = divmod(scheduled_tokens, world_tokens_per_fwdbwd)
        if remainder:
            raise ValueError(
                "scheduled token count before the resume step is not divisible by "
                f"the world micro-batch: tokens={scheduled_tokens}, "
                f"micro_batch={world_tokens_per_fwdbwd}"
            )
        return micro_batches


    resume_step = 0
    resume_validated_counters = None
    if resuming:
        resume_step = require_resume_counter_int(
            meta_data.get("step"),
            "BASE resume metadata step",
            minimum=1,
        )
        if resume_step != args.resume_from_step:
            raise ValueError(
                "BASE resume metadata step differs from the resolved checkpoint selector: "
                f"metadata={resume_step}, selector={args.resume_from_step}"
            )
        try:
            updates_remaining = remaining_training_updates(resume_step, num_iterations)
        except ValueError as exc:
            raise SystemExit(f"Cannot resume training: {exc}") from exc
        print0(f"Resume guard: {updates_remaining:,} optimizer updates remain")
    if resuming:
        resume_contract = dataloader_resume_state_dict["resume_contract"]
        if (
            not isinstance(resume_contract.get("parquet_paths"), (list, tuple))
            or not resume_contract["parquet_paths"]
            or not isinstance(
                resume_contract.get("parquet_path_weights"),
                (list, tuple),
            )
            or len(resume_contract["parquet_path_weights"]) != len(resume_contract["parquet_paths"])
        ):
            raise ValueError(
                "BASE resume checkpoint lacks explicit parquet paths/weights; "
                "start a new training lineage"
            )
        saved_batch_size = require_resume_counter_int(
            dataloader_resume_state_dict.get("batch_size"),
            "BASE resume dataloader_state_dict.batch_size",
            minimum=1,
        )
        saved_seq_len = require_resume_counter_int(
            dataloader_resume_state_dict.get("sequence_len"),
            "BASE resume dataloader_state_dict.sequence_len",
            minimum=1,
        )
        expected_shape = (args.device_batch_size, args.max_seq_len)
        saved_shape = (saved_batch_size, saved_seq_len)
        if saved_shape != expected_shape:
            raise ValueError(
                "checkpoint dataloader shape does not match fixed-sequence training: "
                f"checkpoint B={saved_shape[0]},T={saved_shape[1]}; "
                f"expected B={expected_shape[0]},T={expected_shape[1]}"
            )

        expected_micro_batches = expected_consumed_micro_batches(resume_step)
        if args.fp16_overflow_action == "skip":
            saved_loop = meta_data.get("loop_state")
            saved_overflow = saved_loop.get("fp16_overflow") if isinstance(saved_loop, dict) else None
            if not isinstance(saved_overflow, dict):
                raise ValueError("FP16 skip resume requires persisted overflow cursor counters")
            overflow_skipped_micro_batches = require_resume_counter_int(
                saved_overflow.get("micro_batches"), "BASE FP16 overflow micro_batches",
            )
            overflow_skipped_updates = require_resume_counter_int(
                saved_overflow.get("updates"), "BASE FP16 overflow updates",
            )
            if not overflow_skipped_updates <= overflow_skipped_micro_batches or (
                overflow_skipped_updates == 0 and overflow_skipped_micro_batches != 0
            ):
                raise ValueError("BASE FP16 overflow counters disagree")
            expected_micro_batches += overflow_skipped_micro_batches
        resume_yield_index = require_resume_counter_int(
            dataloader_resume_state_dict.get("yield_index"),
            "BASE resume dataloader_state_dict.yield_index",
        )
        if resume_yield_index != expected_micro_batches:
            raise ValueError(
                "BASE resume dataloader cursor differs from completed optimizer updates: "
                f"yield_index={resume_yield_index}, expected={expected_micro_batches}"
            )
        resume_trained_tokens = require_resume_counter_int(
            dataloader_resume_state_dict.get("trained_tokens"),
            "BASE resume dataloader_state_dict.trained_tokens",
        )
        expected_loader_tokens = expected_micro_batches * target_tokens_per_micro_rank
        if resume_trained_tokens != expected_loader_tokens:
            raise ValueError(
                "BASE resume dataloader trained_tokens differs from its deterministic cursor: "
                f"trained_tokens={resume_trained_tokens}, expected={expected_loader_tokens}"
            )

        expected_total_tokens = scheduled_value_sum(
            batch_size_schedule,
            resume_step,
            total_batch_size,
        )
        expected_total_flops = float(estimate_training_flops_for_steps(resume_step))
        resume_validated_counters = validate_base_resume_loop_state(
            meta_data,
            resume_step=resume_step,
            expected_total_tokens=expected_total_tokens,
            expected_total_flops=expected_total_flops,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
            loss_spike_ratio=args.loss_spike_ratio,
            loss_spike_min_loss=args.loss_spike_min_loss,
            loss_spike_action=args.loss_spike_action,
        )
        if (
            (resume_trained_tokens - overflow_skipped_micro_batches * target_tokens_per_micro_rank)
            * ddp_world_size
            != resume_validated_counters["total_training_tokens_seen"]
        ):
            raise ValueError("BASE resume loop and dataloader token counters disagree")
        if overflow_skipped_updates > resume_validated_counters["skipped_update_count"]:
            raise ValueError("BASE FP16 overflow updates exceed the number of skipped updates")
    # Learning rate schedule (linear/cosine warmup-stable-decay). Bound
    # fixed-step defaults on short runs so warmup cannot swallow warmdown.
    warmdown_iters = warmdown_steps_for_horizon(num_iterations, args.warmdown_ratio)
    lr_warmup_iters = bounded_warmup_steps(
        num_iterations, args.warmdown_ratio, args.warmup_steps, args.warmup_ratio
    )
    muon_momentum_warmup_iters = bounded_warmup_steps(
        num_iterations,
        args.warmdown_ratio,
        args.muon_momentum_warmup_steps,
        args.muon_momentum_warmup_ratio,
    )
    print0(
        f"Resolved warmups: lr={lr_warmup_iters} steps, "
        f"Muon momentum={muon_momentum_warmup_iters} steps"
    )
    lr_warmup_tokens = scheduled_value_sum(
        batch_size_schedule, lr_warmup_iters, total_batch_size
    )
    muon_momentum_warmup_tokens = scheduled_value_sum(
        batch_size_schedule, muon_momentum_warmup_iters, total_batch_size
    )
    warmdown_tokens = scheduled_token_span(
        batch_size_schedule, num_iterations - warmdown_iters, num_iterations, total_batch_size
    )
    print0(
        "Resolved schedule token spans: "
        f"lr_warmup={lr_warmup_tokens:,}, "
        f"Muon momentum warmup={muon_momentum_warmup_tokens:,}, "
        f"warmdown={warmdown_tokens:,}, clock={args.lr_schedule_clock}"
    )

    base_training_contract = build_training_contract(
        "base_train",
        {
            "seed": args.seed,
            **({"fp16_overflow_action": "skip"} if args.fp16_overflow_action == "skip" else {}),
            "compile": args.compile,
            "compile_mode": args.compile_mode if args.compile else None,
            "gradient_sync": args.gradient_sync if not fsdp2_enabled else None,
            "gradient_sync_bucket_mb": (
                args.gradient_sync_bucket_mb
                if not fsdp2_enabled and args.gradient_sync == "bucketed" else None
            ),
            "optimizer": {
                "implementation": args.optimizer_impl,
                # Legacy contracts infer Muon compilation from the model setting.
                **({"compile_optimizer": compile_optimizer}
                   if args.optimizer_impl == "muon" and compile_optimizer != args.compile else {}),
                "adamw_fused": args.adamw_fused,
                "adamw_fused_resolved": bool(getattr(optimizer, "nanochat_fused", False)),
                "experimental_muon_extensions": list(muon_extensions),
                "embedding_lr": args.embedding_lr * batch_lr_scale,
                "unembedding_lr": args.unembedding_lr * batch_lr_scale,
                "matrix_lr": args.matrix_lr * batch_lr_scale,
                "adamw_lr": None if args.adamw_lr is None else args.adamw_lr * batch_lr_scale,
                "weight_decay": args.weight_decay,
                **muon_decay_overrides,
                **({"adamw_group_weight_decay": adamw_group_decay} if adamw_group_decay else {}),
                "grad_clip_norm": args.grad_clip_norm,
            },
            "loss": {
                "implementation": args.loss_impl,
                "chunk_size": args.loss_chunk_size,
                "activation_checkpointing": {
                    "mode": args.activation_checkpointing_mode,
                    "interval": args.activation_checkpointing_interval,
                    "layers": list(args.activation_checkpointing_layers),
                },
                "label_smoothing": args.label_smoothing,
                "label_smoothing_warmup_steps": args.label_smoothing_warmup_steps,
                "z_loss_coeff": args.z_loss_coeff,
                "z_loss_warmdown_steps": args.z_loss_warmdown_steps,
                "mask_document_boundary_targets": args.mask_document_boundary_targets,
                "early_position_loss_weight": args.early_position_loss_weight,
                "early_position_loss_fraction": args.early_position_loss_fraction,
                "eos_loss_weight": args.eos_loss_weight,
                "max_token_loss_weight": args.max_token_loss_weight,
            },
            "batching": {
                "device_batch_size": args.device_batch_size,
                "total_batch_size": total_batch_size,
                "batch_size_schedule": format_step_value_schedule(batch_size_schedule),
                "crop_policy": args.crop_policy,
                # The CUDA copy stream changes scheduling only; it is recorded in user_config.
                "async_dataloader": args.async_dataloader,
                "dataloader_prefetch": args.dataloader_prefetch,
                "dataloader_resume_mode": EXACT_SNAPSHOT_MODE,
                "data_order_algorithm": COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM,
            },
            "data": {
                "mix_fingerprint": (None if base_data_mix is None else base_data_mix["fingerprint"]),
                "mix_weight_semantics": (
                    None if base_data_mix is None else base_data_mix["weight_semantics"]
                ),
                "mix_config": (None if base_data_mix is None else base_data_mix["config"]),
                "validation_split": "authenticated_fixed_shard",
            },
            "schedule": {
                "lr_schedule": args.lr_schedule,
                "lr_schedule_clock": args.lr_schedule_clock,
                **(
                    {"token_clock_contract": BASE_TOKEN_CLOCK_SCHEMA}
                    if args.lr_schedule_clock == "tokens"
                    else {}
                ),
                "training_horizon_steps": num_iterations,
                "training_horizon_tokens": total_tokens,
                "lr_warmup_steps": lr_warmup_iters,
                "lr_warmup_tokens": lr_warmup_tokens,
                "muon_momentum_warmup_steps": muon_momentum_warmup_iters,
                "muon_momentum_warmup_tokens": muon_momentum_warmup_tokens,
                "warmdown_steps": warmdown_iters,
                "warmdown_tokens": warmdown_tokens,
                "final_lr_fraction": args.final_lr_frac,
            },
            "evaluation": {
                "eval_every": args.eval_every,
                "eval_tokens": args.eval_tokens,
                "core_metric_every": args.core_metric_every,
                "core_metric_max_per_task": args.core_metric_max_per_task,
                "sample_every": args.sample_every,
                "final_core_metric": args.final_core_metric,
                "final_sample": args.final_sample,
                "early_stop_patience": args.early_stop_patience,
                "early_stop_min_delta": args.early_stop_min_delta,
            },
            "loss_spike_guard": {
                "ratio": args.loss_spike_ratio,
                "minimum_loss": args.loss_spike_min_loss,
                "action": args.loss_spike_action,
            },
            "allow_unaudited_data": args.allow_unaudited_data,
        },
        runtime={
            "compute_dtype": str(COMPUTE_DTYPE),
            "device_type": device_type,
            "world_size": ddp_world_size,
            "distributed_backend": args.distributed_backend,
            "attention_backend": training_attention_backend,
            "model_config": model_config_kwargs,
            "tokenizer_fingerprint": runtime_tokenizer_fingerprint,
            "training_data_stream": training_data_stream,
            "base_data_mix": (
                None
                if base_data_mix is None
                else {
                    "fingerprint": base_data_mix["fingerprint"],
                    "weight_semantics": base_data_mix["weight_semantics"],
                    "config": base_data_mix["config"],
                }
            ),
            "data_audit_sha256": (
                p0_data_audit_provenance.get("sha256")
                if isinstance(p0_data_audit_provenance, dict)
                else None
            ),
            "counter_schema": "nanochat.base_training_counters.v1",
        },
    )
    if resuming:
        if training_data_stream is None:
            raise ValueError(
                "BASE state/cursor resume requires authenticated training-data identity; "
                "an --allow-unaudited-data checkpoint may only be used as a model-only parent"
            )
        saved_contract = meta_data.get("training_contract")
        saved_configuration = saved_contract.get("configuration", {}) if isinstance(saved_contract, dict) else {}
        legacy_contract_paths = tuple(
            f"configuration.{field}"
            for field in ("compile_mode", "gradient_sync", "gradient_sync_bucket_mb")
            if isinstance(saved_configuration, dict) and field not in saved_configuration
        )
        validate_training_contract(
            saved_contract,
            base_training_contract,
            ignored_paths=(
                *legacy_contract_paths,
                "configuration.loss.activation_checkpointing",
                "runtime.model_config.activation_checkpointing_mode",
                "runtime.model_config.activation_checkpointing_interval",
                "runtime.model_config.activation_checkpointing_layers",
            ),
        )

    train_loader = build_train_loader(dataloader_resume_state_dict)
    train_loader_close = getattr(train_loader, "close", None)
    if callable(train_loader_close):
        resources.callback(train_loader_close)
    x, y, dataloader_pending_state_dict = next(train_loader)  # first batch is pending, not consumed yet
    dataloader_state_dict = dataloader_resume_state_dict


    def scheduled_tokens_before_step(it):
        return scheduled_value_sum(batch_size_schedule, it, total_batch_size)


    def get_schedule_position(it):
        if args.lr_schedule_clock == "tokens":
            return scheduled_tokens_before_step(it + 1)
        return it


    def get_lr_multiplier(it):
        schedule_fn = (
            cosine_warmup_warmdown_multiplier
            if args.lr_schedule == "cosine_wsd"
            else linear_warmup_warmdown_multiplier
        )
        if args.lr_schedule_clock == "tokens":
            return token_clock_warmup_warmdown_multiplier(
                it,
                num_iterations,
                lr_warmup_iters,
                warmdown_iters,
                args.final_lr_frac,
                batch_size_schedule,
                total_batch_size,
                cosine=args.lr_schedule == "cosine_wsd",
            )
        return schedule_fn(
            it,
            num_iterations,
            lr_warmup_iters,
            warmdown_iters,
            args.final_lr_frac,
        )


    # Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
    def get_muon_momentum(it):
        if args.lr_schedule_clock == "tokens":
            return token_clock_muon_momentum(
                it,
                num_iterations,
                muon_momentum_warmup_iters,
                warmdown_iters,
                batch_size_schedule,
                total_batch_size,
            )
        warmdown_start = num_iterations - warmdown_iters
        if it < muon_momentum_warmup_iters:
            frac = it / muon_momentum_warmup_iters
            return (1 - frac) * 0.85 + frac * 0.97
        if warmdown_iters > 0 and it >= warmdown_start:
            progress = 1.0 if warmdown_iters == 1 else (it - warmdown_start) / (warmdown_iters - 1)
            return 0.97 * (1 - progress) + 0.90 * progress
        return 0.97


    # Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
    def get_weight_decay(it):
        if num_iterations <= 1:
            return args.weight_decay
        progress = min(max(it / (num_iterations - 1), 0.0), 1.0)
        return args.weight_decay * 0.5 * (1 + math.cos(math.pi * progress))


    # -----------------------------------------------------------------------------
    # Training loop


    def all_ranks_max(value):
        """Synchronize a scalar diagnostic without changing optimizer state."""
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError("all_ranks_max requires a scalar tensor")
            tensor = value.detach().to(device=device, dtype=torch.float32).clone()
        else:
            tensor = torch.tensor(float(value), dtype=torch.float32, device=device)
        if is_ddp_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())


    def all_ranks_mean_tensor(value):
        """Return a detached scalar mean for diagnostic loss components."""
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError("all_ranks_mean_tensor requires a scalar tensor")
        tensor = value.detach().to(device=device, dtype=torch.float32).clone()
        if is_ddp_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor.div_(ddp_world_size)
        return tensor


    def tensor_norm_or_none(tensor):
        if tensor is None:
            return None
        return float(tensor.detach().float().norm().item())


    def layer_learning_diagnostics(model_for_diagnostics):
        """Cheap profile-step diagnostics for layer gradient imbalance and embedding norms."""
        source_model = model_for_diagnostics.module if hasattr(model_for_diagnostics, "module") else model_for_diagnostics
        transformer = getattr(source_model, "transformer", None)
        blocks = [] if transformer is None else list(transformer.h)
        layer_grad_norms = []
        for block in blocks:
            grad_sq = 0.0
            for param in block.parameters():
                if param.grad is not None:
                    grad_norm = param.grad.detach().float().norm().item()
                    grad_sq += grad_norm * grad_norm
            layer_grad_norms.append(math.sqrt(grad_sq))
        embeddings = getattr(transformer, "wte", None) if transformer is not None else None
        lm_head = getattr(source_model, "lm_head", None)
        payload = {
            "layer_grad_norms": layer_grad_norms,
            "embedding_grad_norm": (
                tensor_norm_or_none(embeddings.weight.grad) if embeddings is not None else None
            ),
            "lm_head_grad_norm": (
                tensor_norm_or_none(lm_head.weight.grad) if lm_head is not None else None
            ),
            "embedding_weight_norm": (
                tensor_norm_or_none(embeddings.weight) if embeddings is not None else None
            ),
            "lm_head_weight_norm": (
                tensor_norm_or_none(lm_head.weight) if lm_head is not None else None
            ),
        }
        if layer_grad_norms:
            payload["layer_grad_norm_min"] = min(layer_grad_norms)
            payload["layer_grad_norm_max"] = max(layer_grad_norms)
        return payload


    # Loop state (variables updated by the training loop)
    if not resuming:
        step = 0
        val_bpb = None  # will be set if eval_every > 0
        min_val_bpb = float("inf")
        best_step = None
        best_checkpoint_bpb = float("inf")
        early_stop_reference_bpb = float("inf")
        early_stop_bad_evals = 0
        early_stop_triggered = False
        stop_reason = None
        smooth_train_loss = 0  # EMA of training loss
        last_train_loss_ema = None
        loss_spike_count = 0
        last_loss_spike = None
        total_training_time = 0  # total wall-clock time of training
        total_training_tokens_seen = 0
        total_training_flops_seen = 0.0
        attempted_update_count = 0
        applied_update_count = 0
        skipped_update_count = 0
    else:
        if resume_validated_counters is None:
            raise RuntimeError("BASE resume counters were not initialized")
        step = resume_step
        val_bpb = resume_validated_counters["val_bpb"]
        saved_min_val_bpb = resume_validated_counters["min_val_bpb"]
        min_val_bpb = float("inf") if saved_min_val_bpb is None else saved_min_val_bpb
        best_step = resume_validated_counters["best_step"]
        saved_best_checkpoint_bpb = meta_data.get(
            "best_checkpoint_bpb", saved_min_val_bpb if best_step else None,
        )
        saved_early_stop_reference = meta_data["early_stop"].get(
            "reference_bpb", saved_min_val_bpb,
        )
        best_checkpoint_bpb = (
            float("inf") if saved_best_checkpoint_bpb is None else optional_finite_float(
                saved_best_checkpoint_bpb, "BASE resume metadata best_checkpoint_bpb"
            )
        )
        early_stop_reference_bpb = (
            float("inf") if saved_early_stop_reference is None else optional_finite_float(
                saved_early_stop_reference, "BASE resume early_stop.reference_bpb"
            )
        )
        early_stop_bad_evals = resume_validated_counters["early_stop_bad_evals"]
        early_stop_triggered = resume_validated_counters["early_stop_triggered"]
        if early_stop_triggered:
            raise ValueError(
                "Cannot resume a BASE checkpoint that already terminated via early stopping; "
                "start a new lineage explicitly if further training is intended"
            )
        stop_reason = resume_validated_counters["stop_reason"]
        smooth_train_loss = resume_validated_counters["smooth_train_loss"]
        last_train_loss_ema = resume_validated_counters["last_train_loss_ema"]
        loss_spike_count = resume_validated_counters["loss_spike_count"]
        last_loss_spike = resume_validated_counters["last_loss_spike"]
        total_training_time = resume_validated_counters["total_training_time"]
        total_training_tokens_seen = resume_validated_counters["total_training_tokens_seen"]
        total_training_flops_seen = resume_validated_counters["total_training_flops_seen"]
        attempted_update_count = resume_validated_counters["attempted_update_count"]
        applied_update_count = resume_validated_counters["applied_update_count"]
        skipped_update_count = resume_validated_counters["skipped_update_count"]


    def synchronize_legacy_gradients_for_clipping():
        """Average legacy Muon/AdamW gradients before applying a global norm clip."""
        return average_gradients(
            model.parameters(),
            world_size=ddp_world_size,
            enabled=not fsdp2_enabled and is_ddp_initialized(),
            strategy=args.gradient_sync,
            bucket_size_mb=args.gradient_sync_bucket_mb,
        )


    # Evaluation runs before the first optimizer step (and immediately after a
    # resume), so its profile payload cannot rely on diagnostics that are normally
    # populated inside the training-step body.
    found_loss_spike = False
    loss_spike_baseline = last_train_loss_ema
    largest_spike_loss = 0.0

    # Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step.
    batch_values = (
        [total_batch_size] if not batch_size_schedule else [value for _, value in batch_size_schedule]
    )
    for batch_tokens in batch_values:
        if batch_tokens % world_tokens_per_fwdbwd != 0:
            raise ValueError(
                f"scheduled batch size ({batch_tokens}) must be a multiple of {world_tokens_per_fwdbwd}"
            )
    print0(f"Target tokens / micro-batch / rank: {target_tokens_per_micro_rank:,}")
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(f"Final/reference total batch size: {total_batch_size:,}")


    def checkpoint_metric(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value


    def build_checkpoint_meta(checkpoint_step, checkpoint_kind, batch_tokens):
        # Metadata collection uses the training process group. Finish any previous
        # background DCP operation first, especially on CPU where async DCP may
        # share the default Gloo group.
        join_pending_async_checkpoint()
        if is_ddp_initialized():
            dataloader_states = [None] * ddp_world_size
            dist.all_gather_object(dataloader_states, dataloader_state_dict)
        else:
            dataloader_states = [dataloader_state_dict]
        ranked_dataloader_state = build_ranked_dataloader_state(dataloader_states)
        component_attribution = {}
        if train_shard_components is not None:
            component_attribution["data_mix_target_tokens"] = summarize_packed_targets(
                dataloader_states, base_data_mix["config"]["components"],
            )
            print0(f"BASE mixture packed target tokens: {component_attribution['data_mix_target_tokens']}")
        return {
            **component_attribution,
            "step": checkpoint_step,
            TRAINING_RANDOM_STATE_KEY: capture_training_random_state(
                step=checkpoint_step, device=device, scaler=scaler,
            ),
            "phase": "base_train",
            "checkpoint_kind": checkpoint_kind,
            "compute_dtype": str(COMPUTE_DTYPE),
            "val_bpb": checkpoint_metric(val_bpb),  # loss at last validation check
            "min_val_bpb": checkpoint_metric(min_val_bpb),
            "best_step": best_step,
            "best_checkpoint_bpb": checkpoint_metric(best_checkpoint_bpb),
            "train_loss_ema": checkpoint_metric(last_train_loss_ema),
            "early_stop": {
                "enabled": args.early_stop_patience >= 0,
                "patience": args.early_stop_patience,
                "min_delta": args.early_stop_min_delta,
                "reference_bpb": checkpoint_metric(early_stop_reference_bpb),
                "bad_evals": early_stop_bad_evals,
                "triggered": early_stop_triggered,
                "stop_reason": stop_reason,
            },
            "loss_spike_guard": {
                "ratio": args.loss_spike_ratio,
                "minimum_loss": args.loss_spike_min_loss,
                "action": args.loss_spike_action,
                "count": loss_spike_count,
                "last": last_loss_spike,
            },
            "model_config": model_config_kwargs,
            "training_backend": args.distributed_backend,
            "checkpoint_io": {
                "async": args.async_checkpoint,
                "max_in_flight": 1 if args.async_checkpoint else 0,
            },
            "optimizer_impl": args.optimizer_impl,
            **({"adamw_parameter_names": optimizer_parameter_names(orig_model, optimizer)}
               if args.optimizer_impl == "adamw" and not fsdp2_enabled else {}),
            "parent_checkpoint": parent_checkpoint,
            "conversion_method": conversion_method,
            "seed": args.seed,
            "data_fingerprint": training_data_fingerprint,
            "training_data_stream": training_data_stream,
            "base_data_mix": (
                None
                if base_data_mix is None
                else {
                    "fingerprint": base_data_mix["fingerprint"],
                    "weight_semantics": base_data_mix["weight_semantics"],
                    "config": base_data_mix["config"],
                }
            ),
            "data_audit": p0_data_audit_provenance,
            "data_catalog": data_catalog_evidence,
            "tokenizer_fingerprint": runtime_tokenizer_fingerprint,
            "training_contract": base_training_contract,
            "context_length_migration": None,
            "user_config": user_config,  # inputs to the training script
            "device_batch_size": args.device_batch_size,
            "max_seq_len": args.max_seq_len,
            "training_horizon_steps": num_iterations,
            "training_horizon_source": training_horizon_source,
            "target_training_tokens": target_training_tokens,
            "training_tokens": total_tokens,
            "matmul_parameters": training_matmul_parameters,
            "training_tokens_per_matmul_parameter": (
                total_tokens / training_matmul_parameters
            ),
            "batch_size_schedule": format_step_value_schedule(batch_size_schedule),
            "current_total_batch_size": batch_tokens,
            "total_batch_size": total_batch_size,
            "dataloader_state_by_rank": ranked_dataloader_state,
            "loop_state": {  # all loop state (other than step) so that we can resume training
                "min_val_bpb": checkpoint_metric(min_val_bpb),
                "best_step": best_step,
                "early_stop_bad_evals": early_stop_bad_evals,
                "early_stop_triggered": early_stop_triggered,
                "stop_reason": stop_reason,
                "smooth_train_loss": checkpoint_metric(smooth_train_loss),
                "last_train_loss_ema": checkpoint_metric(last_train_loss_ema),
                "loss_spike_count": loss_spike_count,
                "last_loss_spike": last_loss_spike,
                "total_training_time": total_training_time,
                "total_training_tokens_seen": total_training_tokens_seen,
                "total_training_flops_seen": checkpoint_metric(total_training_flops_seen),
                "attempted_update_count": attempted_update_count,
                "applied_update_count": applied_update_count,
                "skipped_update_count": skipped_update_count,
                **({"fp16_overflow": {
                    "micro_batches": overflow_skipped_micro_batches,
                    "updates": overflow_skipped_updates,
                }} if args.fp16_overflow_action == "skip" else {}),
            },
        }


    committed_numeric_selectors = (
        {resume_step}
        if resuming
        and isinstance(resume_checkpoint_selector, int)
        and not isinstance(resume_checkpoint_selector, bool)
        else set()
    )
    async_checkpoint_manager = None
    pending_async_checkpoint_selector = None


    def join_pending_async_checkpoint():
        """Commit the in-flight checkpoint before its selector becomes observable."""
        nonlocal pending_async_checkpoint_selector
        if async_checkpoint_manager is None or not async_checkpoint_manager.has_pending:
            return None
        selector = pending_async_checkpoint_selector
        with op_profiler.record("checkpoint/join"):
            result = async_checkpoint_manager.join()
        pending_async_checkpoint_selector = None
        if isinstance(selector, int) and not isinstance(selector, bool):
            committed_numeric_selectors.add(selector)
            print0(f"Committed asynchronous checkpoint step {selector:05d}")
        return result


    def save_base_checkpoint(checkpoint_step, meta):
        nonlocal pending_async_checkpoint_selector
        numeric_selector = isinstance(checkpoint_step, int) and not isinstance(checkpoint_step, bool)
        if numeric_selector and checkpoint_step in committed_numeric_selectors:
            print0(
                f"Reusing already committed immutable checkpoint step {checkpoint_step:05d}; "
                "model, optimizer, and durable dataloader cursor are unchanged"
            )
            return False
        checkpoint_started = time.perf_counter()
        with op_profiler.record("checkpoint/save"):
            if fsdp2_enabled:
                save_result = save_distributed_checkpoint(
                    checkpoint_dir,
                    checkpoint_step,
                    orig_model,
                    optimizer,
                    meta,
                    distributed_backend="fsdp2",
                    async_mode=args.async_checkpoint,
                    async_manager=async_checkpoint_manager,
                )
            else:
                save_result = save_checkpoint(
                    checkpoint_dir,
                    checkpoint_step,
                    orig_model.state_dict(),
                    optimizer.state_dict(),
                    meta,
                    rank=ddp_rank,
                )
        if args.async_checkpoint:
            pending_async_checkpoint_selector = checkpoint_step
            print0(f"Staged asynchronous checkpoint step {checkpoint_step:05d}")
        elif numeric_selector:
            committed_numeric_selectors.add(checkpoint_step)
        print0(
            f"Checkpoint {checkpoint_step!s} staged/saved in "
            f"{time.perf_counter() - checkpoint_started:.2f}s"
        )
        return save_result


    def publish_best_distributed_pointer(checkpoint_step, metric_value):
        """Publish the rank-0 pointer and surface rank-0 I/O failures on every rank."""
        pointer_error = None
        if master_process:
            try:
                write_best_distributed_pointer(
                    checkpoint_dir,
                    checkpoint_step,
                    metric="val_bpb",
                    value=metric_value,
                )
            except BaseException as exc:  # every rank must leave this collective together
                pointer_error = f"{type(exc).__name__}: {exc}"
        if is_ddp_initialized():
            payload = [pointer_error]
            dist.broadcast_object_list(payload, src=0)
            pointer_error = payload[0]
        if pointer_error is not None:
            raise RuntimeError(
                "Failed to publish the distributed best-checkpoint pointer on rank 0: " + pointer_error
            )


    # External logging/profile writers are intentionally initialized only after all
    # state/cursor-resume and training-contract checks have failed closed.
    wandb_run = (
        None
        if args.run == "dummy" or not master_process
        else wandb.init(
            project="nanochat",
            name=args.run,
            config=user_config,
        )
    )
    if wandb_run is not None:
        resources.callback(wandb_run.finish)
    profile_path = resolve_profile_path(args.profile_jsonl, base_dir, "base_train", output_dirname)
    profile = JsonlProfileWriter(
        profile_path,
        rank=ddp_rank,
        metadata={
            "phase": "base_train",
            "model_tag": output_dirname,
            "device_type": device_type,
            "world_size": ddp_world_size,
            "training_timing_sync": args.training_timing_sync if device_type == "cuda" else None,
            "seed": args.seed,
            "resume_from_step": args.resume_from_step if resuming else None,
            "data_fingerprint": training_data_fingerprint,
            "training_data_stream": training_data_stream,
            "base_data_mix_fingerprint": (
                None if base_data_mix is None else base_data_mix["fingerprint"]
            ),
            "base_data_mix_weight_semantics": (
                None if base_data_mix is None else base_data_mix["weight_semantics"]
            ),
            "async_checkpoint": args.async_checkpoint,
            "data_audit": p0_data_audit_provenance,
            "data_catalog": data_catalog_evidence,
            # Scaling result collection compares this exact argv to the
            # authenticated command plan.  This is evidence of the actual BASE
            # invocation, not merely the intended plan command.
            "invocation_argv": list(sys.argv[1:]),
            "tokenizer_fingerprint": runtime_tokenizer_fingerprint,
            "model_config": model_config_kwargs,
            "training_contract": base_training_contract,
            "user_config": user_config,
        },
    )
    if profile.enabled:
        print0(f"Writing training profile to: {profile.path}")
    trace_dir = args.trace_dir
    if trace_dir == "auto":
        trace_dir = os.path.join(
            base_dir,
            "profiles",
            "traces",
            f"base_train_{output_dirname}",
        )
    profile_final_metrics = {}
    resources.callback(lambda: profile.close(**profile_final_metrics))
    op_profiler = TorchTraceProfiler(
        trace_dir,
        rank=ddp_rank,
        start_step=args.trace_start_step,
        warmup_steps=args.trace_warmup_steps,
        active_steps=args.trace_active_steps,
        record_shapes=args.trace_record_shapes,
        profile_memory=True,
        with_stack=args.trace_with_stack,
        use_cuda=device_type == "cuda",
    )
    resources.callback(op_profiler.close)
    if op_profiler.enabled:
        print0(f"Writing bounded operator traces to: {trace_dir}")
    async_checkpoint_manager = AsyncCheckpointManager() if args.async_checkpoint else None
    if async_checkpoint_manager is not None:
        resources.callback(async_checkpoint_manager.close)
        print0("Asynchronous FSDP2 checkpoint writing enabled (one in-flight save)")

    # Go!
    restored_random_state = resuming and restore_training_random_state(meta_data, device=device, scaler=scaler)
    retrying_after_overflow = False
    while True:
        last_step = (
            early_stop_triggered or step >= num_iterations
        )  # final iteration is evaluation/save only
        current_total_batch_size = schedule_value_at(batch_size_schedule, step, total_batch_size)
        grad_accum_steps = current_total_batch_size // world_tokens_per_fwdbwd
        flops_so_far = total_training_flops_seen
        pending_fsdp_best_value = None

        # once in a while: evaluate the val bpb (all ranks participate)
        resumed_without_update = resuming and step == args.resume_from_step
        boundary_already_evaluated = retrying_after_overflow or (restored_random_state and resumed_without_update)
        # Legacy best is written after BPB and before the auxiliary evaluations.
        auxiliary_eval_due = not retrying_after_overflow and (
            not boundary_already_evaluated or resume_checkpoint_selector == "best"
        )
        eval_due = not boundary_already_evaluated and args.eval_every > 0 and (
            last_step or (step % args.eval_every == 0 and (step > 0 or args.eval_at_start))
        )
        if eval_due:
            model.eval()
            val_loader = build_val_loader()
            eval_batch_tokens = world_tokens_per_fwdbwd
            eval_steps = eval_steps_for_token_budget(args.eval_tokens, eval_batch_tokens)
            eval_started = time.perf_counter()
            with op_profiler.record("eval/bpb"):
                val_bpb = evaluate_bpb(
                    model,
                    val_loader,
                    eval_steps,
                    token_bytes,
                    loss_impl=args.loss_impl,
                    loss_chunk_size=args.loss_chunk_size,
                )
            print0(
                f"Step {step:05d} | Validation bpb: {val_bpb:.6f} | "
                f"eval time: {time.perf_counter() - eval_started:.2f}s"
            )
            exact_improved = val_bpb < min_val_bpb
            meaningful_improved = (
                val_bpb < early_stop_reference_bpb
                and val_bpb <= early_stop_reference_bpb - args.early_stop_min_delta
            )
            if exact_improved:
                min_val_bpb = val_bpb
                best_step = step
            if args.early_stop_patience >= 0:
                if meaningful_improved:
                    early_stop_reference_bpb = val_bpb
                    early_stop_bad_evals = 0
                elif step > 0 and early_stop_reference_bpb < float("inf"):
                    early_stop_bad_evals += 1
                    print0(
                        f"Early-stop watch: {early_stop_bad_evals}/{args.early_stop_patience} "
                        f"evals without val bpb improvement >= {args.early_stop_min_delta:g}"
                    )
                    if early_stop_bad_evals >= args.early_stop_patience:
                        early_stop_triggered = True
                        stop_reason = (
                            f"validation bpb did not improve by >= {args.early_stop_min_delta:g} "
                            f"for {early_stop_bad_evals} eval checks"
                        )
                        print0(f"Early stopping triggered at step {step:05d}: {stop_reason}")
            if (
                args.save_best_checkpoint
                and step > 0
                and (not resuming or step > args.resume_from_step)
                and val_bpb < best_checkpoint_bpb
            ):
                best_checkpoint_bpb = val_bpb
                if fsdp2_enabled:
                    # Defer the collective numeric save, but only after all eval
                    # and patience state has been advanced for this measurement.
                    pending_fsdp_best_value = val_bpb
                else:
                    save_base_checkpoint(
                        "best",
                        build_checkpoint_meta(step, "best", current_total_batch_size),
                    )
                    print0(f"Saved new best checkpoint at step {step:05d} (val bpb {val_bpb:.6f})")
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "total_training_flops": flops_so_far,
                        "total_training_time": total_training_time,
                        "val/bpb": val_bpb,
                        "val/seq_len": args.max_seq_len,
                        "val/min_bpb": min_val_bpb,
                        "val/best_step": best_step,
                        "early_stop/bad_evals": early_stop_bad_evals,
                    }
                )
            profile.write(
                "eval",
                step=step,
                total_steps=num_iterations,
                val_bpb=val_bpb,
                eval_seq_len=args.max_seq_len,
                min_val_bpb=min_val_bpb,
                best_step=best_step,
                train_loss_ema=last_train_loss_ema,
                improved=exact_improved,
                meaningful_improved=meaningful_improved,
                early_stop_bad_evals=early_stop_bad_evals,
                early_stop_triggered=early_stop_triggered,
                loss_spike_detected=found_loss_spike,
                loss_spike_count=loss_spike_count,
                loss_spike_baseline=loss_spike_baseline if found_loss_spike else None,
                loss_spike_raw_loss=largest_spike_loss if found_loss_spike else None,
                stop_reason=stop_reason,
            )
            model.train()
            last_step = last_step or early_stop_triggered

        # once in a while: estimate the CORE metric (all ranks participate)
        # use the original uncompiled model because the inputs keep changing shape
        results = {}
        if auxiliary_eval_due and args.core_metric_every > 0 and (
            (last_step and args.final_core_metric)
            or (not last_step and step > 0 and step % args.core_metric_every == 0)
        ):
            from tasks.base.base_eval import evaluate_core

            model.eval()
            results = evaluate_core(
                orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task
            )
            print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "total_training_flops": flops_so_far,
                        "core_metric": results["core_metric"],
                        "centered_results": results["centered_results"],
                    }
                )
            profile.write(
                "core_eval",
                step=step,
                total_steps=num_iterations,
                core_metric=results["core_metric"],
                centered_results=results["centered_results"],
            )
            model.train()

        # once in a while: sample from the model (only on master process)
        # use the original uncompiled model because the inputs keep changing shape
        if (
            auxiliary_eval_due
            and args.sample_every > 0
            and (fsdp2_enabled or master_process)
            and (
                (last_step and args.final_sample)
                or (not last_step and step > 0 and step % args.sample_every == 0)
            )
        ):
            model.eval()
            prompts = [
                "法国的首都是",
                "金的化学元素符号是",
                "如果昨天是星期五，那么明天是",
                "热的反义词是",
                "太阳系的八大行星分别是",
                "我最喜欢的颜色是",
                "如果 5x + 3 = 13，那么 x 等于",
            ]
            engine = Engine(orig_model, tokenizer)  # use orig_model to avoid recompilation
            # The external FA2 wrapper only supports full-context attention.
            sample_backend = "sdpa" if args.attention_backend == "fa2" else args.attention_backend
            with attention_backend(sample_backend):
                for prompt in prompts:
                    tokens = tokenizer(prompt, prepend=tokenizer.get_bos_token_id())
                    tokens, sample_budget = fit_bos_sample(tokens, orig_model.config.sequence_len, 16)
                    sample, _ = engine.generate_batch(
                        tokens, num_samples=1, max_tokens=sample_budget, temperature=0,
                    )
                    print0(tokenizer.decode(sample[0]))
            model.train()

        # A loaded numeric selector is immutable until another optimizer update.
        # A first-update loss-spike stop leaves ``step == 0`` and intentionally
        # rewinds the durable dataloader cursor to its pre-batch value (``None``).
        # There is no changed model state worth checkpointing, and attempting to
        # build ranked loader metadata from that empty cursor would fail. Numeric
        # training checkpoints therefore begin only after one applied update.
        regular_save_due = step > 0 and not resumed_without_update and not retrying_after_overflow and (
            last_step or (args.save_every > 0 and step % args.save_every == 0)
        )
        if fsdp2_enabled and pending_fsdp_best_value is not None:
            if not resumed_without_update:
                checkpoint_kind = "final" if last_step else "periodic" if regular_save_due else "best"
                save_base_checkpoint(
                    step,
                    build_checkpoint_meta(step, checkpoint_kind, current_total_batch_size),
                )
            # The pointer is an externally visible commit record, so it must never
            # name a checkpoint whose background upload is still incomplete.
            join_pending_async_checkpoint()
            publish_best_distributed_pointer(step, pending_fsdp_best_value)
            print0(
                f"Published new best checkpoint at step {step:05d} "
                f"(val bpb {pending_fsdp_best_value:.6f})"
            )
        elif regular_save_due:
            save_base_checkpoint(
                step,
                build_checkpoint_meta(
                    step,
                    "final" if last_step else "periodic",
                    current_total_batch_size,
                ),
            )
        elif last_step and resumed_without_update:
            print0(f"Stopping at unchanged resume step {step:05d}; preserving its immutable checkpoint")
        elif last_step and step == 0:
            print0(
                "Stopping before the first optimizer update; no training checkpoint "
                "was written because model and durable data cursor are unchanged"
            )

        # Terminate after final evaluation/checkpoint or a synchronized stability stop.
        if last_step:
            break

        # -------------------------------------------------------------------------
        # single training step
        # evaluate the gradient
        synchronize_training_step(device, scope=args.training_timing_sync)
        t0 = time.time()
        # The loader publishes a fresh state object for every yielded batch. In
        # exact-snapshot mode its potentially large token documents are immutable
        # tuples specifically so rollback can retain this O(1) reference. A deep
        # copy still walks every buffered token even though it ultimately reuses
        # the tuples, making step time grow with the pending document buffer.
        dataloader_state_before_step = dataloader_state_dict
        attempted_update_count += 1
        found_nonfinite = False
        loss_nonfinite = torch.zeros((), dtype=torch.bool, device=device)
        found_loss_spike = False
        largest_local_spike_loss = torch.full(
            (),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        loss_spike_baseline = last_train_loss_ema
        loss_spike_threshold = None
        if (
            args.loss_spike_ratio != 0.0
            and loss_spike_baseline is not None
            and math.isfinite(loss_spike_baseline)
            and loss_spike_baseline > 0.0
        ):
            loss_spike_threshold = max(
                args.loss_spike_min_loss,
                loss_spike_baseline * args.loss_spike_ratio,
            )
        data_wait_time = 0.0
        train_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        batch_digest = hashlib.sha256() if args.profile_batch_fingerprint else None
        use_position_loss_weights = (
            args.early_position_loss_fraction > 0.0
            and args.early_position_loss_weight != 1.0
        )
        use_special_token_loss_weights = args.eos_loss_weight != 1.0
        use_token_weight_clamp = args.max_token_loss_weight > 0.0
        use_token_loss_weights = (
            use_position_loss_weights or use_special_token_loss_weights or use_token_weight_clamp
        )
        variable_loss_denominator = (
            args.crop_policy == "carry_remainder" or args.mask_document_boundary_targets
        )
        supervision_count = (
            train_loss_sum.clone() if variable_loss_denominator and not use_token_loss_weights else None
        )
        nominal_local_tokens = target_tokens_per_micro_rank * grad_accum_steps
        if use_token_loss_weights:
            # Normalize the whole optimizer update before low-precision backward.
            # Scaling gradients afterward cannot recover values rounded to zero.
            weight_dtype = torch.float32 if device_type == "mps" else torch.float64
            early_positions = (
                math.ceil(args.max_seq_len * args.early_position_loss_fraction)
                if use_position_loss_weights else 0
            )
            weight_limit = args.max_token_loss_weight if use_token_weight_clamp else math.inf
            eos_token_id = tokenizer.get_eos_token_id()
            weighted_batches = []
            batch_maxima = []
            batch_weight_sums = []
            for micro_step in range(grad_accum_steps):
                if dataloader_pending_state_dict is None:
                    data_t0 = time.time()
                    with op_profiler.record("data/next_batch"):
                        x, y, dataloader_pending_state_dict = next(train_loader)
                    data_wait_time += time.time() - data_t0
                if not args.async_dataloader and micro_step < grad_accum_steps - 1:
                    # The synchronous loader reuses its input and target buffer.
                    x, y = x.clone(), y.clone()
                weights = torch.full(y.shape, min(1.0, weight_limit), dtype=weight_dtype, device=device)
                if use_position_loss_weights:
                    weights[:, :early_positions] = min(args.early_position_loss_weight, weight_limit)
                if use_special_token_loss_weights:
                    weights.masked_fill_(y == eos_token_id, min(args.eos_loss_weight, weight_limit))
                weights.masked_fill_(y == -1, 0.0)
                if args.mask_document_boundary_targets:
                    weights.masked_fill_(y == document_boundary_token_id, 0.0)
                batch_max = weights.amax()
                weights.div_(torch.where(batch_max > 0, batch_max, 1.0))
                batch_weight_sums.append(weights.sum())
                batch_maxima.append(batch_max)
                weighted_batches.append((x, y, weights))
                last_weighted_batch_state = dataloader_pending_state_dict
                x = y = dataloader_pending_state_dict = None

            batch_maxima = torch.stack(batch_maxima)
            step_max = batch_maxima.amax()
            if is_ddp_initialized():
                dist.all_reduce(step_max, op=dist.ReduceOp.MAX)
            relative_batch_scales = batch_maxima / torch.where(step_max > 0, step_max, 1.0)
            batch_weight_sums = torch.stack(batch_weight_sums)
            mean_weight_sum = (relative_batch_scales * batch_weight_sums).sum()
            if is_ddp_initialized():
                dist.all_reduce(mean_weight_sum, op=dist.ReduceOp.SUM)
                mean_weight_sum.div_(ddp_world_size)
            if not bool(torch.isfinite(mean_weight_sum) & (mean_weight_sum > 0)):
                raise FloatingPointError(
                    f"BASE update at step {step} requires positive, finite global supervision weight"
                )
            # FSDP and the replicated optimizers average gradients across ranks.
            backward_scales = (relative_batch_scales / mean_weight_sum).float().unbind()
            diagnostic_denominators = torch.where(batch_weight_sums > 0, batch_weight_sums, 1.0).float().unbind()
        with ExitStack() as step_context:
            if fsdp2_enabled:
                step_context.callback(orig_model.set_requires_gradient_sync, True, recurse=True)
            if args.bf16_linear_autocast:
                step_context.enter_context(bf16_linear_autocast_step(device_type))
            for micro_step in range(grad_accum_steps):
                if args.compile and device_type == "cuda" and args.compile_mode in {"reduce-overhead", "max-autotune"}:
                    # This forward/backward pair is complete before the next
                    # microbatch. Its graph may reuse buffers only after backward.
                    torch.compiler.cudagraph_mark_step_begin()
                if use_token_loss_weights:
                    x, y, token_weights = weighted_batches[micro_step]
                elif dataloader_pending_state_dict is None:
                    data_t0 = time.time()
                    with op_profiler.record("data/next_batch"):
                        x, y, dataloader_pending_state_dict = next(train_loader)
                    data_wait_time += time.time() - data_t0
                if batch_digest is not None:
                    for tensor in (x, y):
                        contiguous = tensor.detach().contiguous().cpu()
                        batch_digest.update(str(tuple(contiguous.shape)).encode("ascii"))
                        batch_digest.update(contiguous.numpy().tobytes())
                if fsdp2_enabled:
                    orig_model.set_requires_gradient_sync(
                        micro_step == grad_accum_steps - 1,
                        recurse=True,
                    )
                with op_profiler.record("train/forward"):
                    loss_mask = (
                        y != document_boundary_token_id
                        if args.mask_document_boundary_targets and not use_token_loss_weights
                        else None
                    )
                    loss_output = model(
                        x,
                        y,
                        loss_reduction="sum",
                        loss_impl=args.loss_impl,
                        loss_chunk_size=args.loss_chunk_size,
                        loss_mask=loss_mask,
                        token_weights=token_weights if use_token_loss_weights else None,
                    )
                if use_token_loss_weights:
                    loss_denominator = diagnostic_denominators[micro_step]
                    loss = loss_output * backward_scales[micro_step]
                    train_loss_sum += loss.detach()
                elif variable_loss_denominator:
                    valid = y != -1
                    if loss_mask is not None:
                        valid = valid & loss_mask
                    micro_denominator = valid.sum(dtype=torch.float32)
                    supervision_count += micro_denominator
                    loss_denominator = micro_denominator.clamp_min(1.0)
                else:
                    loss_denominator = target_tokens_per_micro_rank
                train_loss = loss_output.detach() / loss_denominator
                if not use_token_loss_weights:
                    loss = loss_output / nominal_local_tokens
                    train_loss_sum += loss_output.detach().float()
                loss_nonfinite.logical_or_(~torch.isfinite(train_loss))
                if loss_spike_threshold is not None:
                    finite_train_loss = torch.where(
                        torch.isfinite(train_loss),
                        train_loss.float(),
                        largest_local_spike_loss,
                    )
                    torch.maximum(largest_local_spike_loss, finite_train_loss, out=largest_local_spike_loss)
                with op_profiler.record("train/backward"):
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                # The state attached to x/y becomes resumable only after this batch
                # has participated in backward.
                if use_token_loss_weights:
                    continue
                dataloader_state_dict = dataloader_pending_state_dict
                if args.dataloader_cuda_stream and micro_step == grad_accum_steps - 1:
                    # Dequeueing now would submit the next update's ready event to
                    # this stream before the optimizer and timing fence.
                    x = y = dataloader_pending_state_dict = None
                else:
                    data_t0 = time.time()
                    with op_profiler.record("data/next_batch"):
                        x, y, dataloader_pending_state_dict = next(train_loader)
                    data_wait_time += time.time() - data_t0
        batch_fingerprint = "sha256:" + batch_digest.hexdigest() if batch_digest is not None else None
        if use_token_loss_weights:
            dataloader_state_dict = last_weighted_batch_state
            train_loss = train_loss_sum
            weighted_batches.clear()
            x = y = token_weights = weights = None
        elif variable_loss_denominator:
            # Backward uses the nominal count to keep gradient magnitudes bounded.
            # Convert rank-averaged gradients to the global weighted token mean
            # before gradient clipping and the optimizer update.
            mean_weight_sum = all_ranks_mean_tensor(supervision_count)
            if not bool(torch.isfinite(mean_weight_sum) & (mean_weight_sum > 0)):
                raise FloatingPointError(
                    f"BASE update at step {step} requires positive, finite global supervision weight"
                )
            gradient_scale = nominal_local_tokens / mean_weight_sum
            with torch.no_grad():
                for parameter in model.parameters():
                    grad = parameter.grad
                    if grad is not None:
                        (grad.to_local() if fsdp2_enabled else grad).mul_(gradient_scale)
            train_loss = train_loss_sum / mean_weight_sum
        else:
            train_loss = train_loss_sum / nominal_local_tokens
        if loss_spike_threshold is not None:
            largest_spike_loss = all_ranks_max(largest_local_spike_loss)
            found_loss_spike = largest_spike_loss > loss_spike_threshold
        else:
            largest_spike_loss = 0.0
        will_log_train_profile = profile.should_log(
            step + 1,
            args.profile_every,
            last_step=False,
        )
        learning_diagnostics = (
            layer_learning_diagnostics(orig_model if fsdp2_enabled else model)
            if args.profile_layer_grad_norms and will_log_train_profile
            else {}
        )
        if found_loss_spike:
            loss_spike_count += 1
            last_loss_spike = {
                "step": step,
                "raw_loss": largest_spike_loss,
                "baseline_loss": loss_spike_baseline,
                "ratio": args.loss_spike_ratio,
            }
            print0(
                f"WARNING: loss spike at step {step}; raw={largest_spike_loss:.6g}, "
                f"previous_ema={loss_spike_baseline!r}, ratio={args.loss_spike_ratio:g}"
            )
            profile.write(
                "loss_spike",
                step=step,
                loss_spike_detected=True,
                loss_spike_count=loss_spike_count,
                raw_loss=largest_spike_loss,
                baseline_loss=loss_spike_baseline,
                ratio=args.loss_spike_ratio,
                action=args.loss_spike_action,
            )
            if args.loss_spike_action == "stop":
                early_stop_triggered = True
                stop_reason = (
                    f"loss spike: raw={largest_spike_loss:.6g}, ratio={args.loss_spike_ratio:g}"
                )
                print0(f"Loss-spike guard stopping before optimizer update: {stop_reason}")
        if scaler is not None:
            scaler.unscale_(optimizer)
            found_inf_values = list(scaler._found_inf_per_device(optimizer).values())
            if (
                args.fp16_overflow_action == "skip"
                and any(value.item() != 0.0 for value in found_inf_values)
                and not bool(loss_nonfinite | ~torch.isfinite(train_loss))
                and not (found_loss_spike and args.loss_spike_action == "stop")
            ):
                previous_scale = scaler.get_scale()
                scaler.update()
                scale = scaler.get_scale()
                if not math.isfinite(scale) or not 0 < scale < previous_scale:
                    raise FloatingPointError("FP16 overflow cannot reduce GradScaler to a positive finite scale")
                model.zero_grad(set_to_none=True)
                skipped_update_count += 1
                overflow_skipped_micro_batches += grad_accum_steps
                overflow_skipped_updates += 1
                retrying_after_overflow = True
                profile.write(
                    "train_update_skipped", step=step, reason="fp16_overflow",
                    attempted_update_count=attempted_update_count,
                    applied_update_count=applied_update_count,
                    skipped_update_count=skipped_update_count,
                    consumed_micro_batches=dataloader_state_dict["yield_index"],
                    batch_fingerprint=batch_fingerprint, grad_scale=scale,
                )
                op_profiler.step()
                continue
        # step the optimizer
        lrm = get_lr_multiplier(step)
        schedule_position = get_schedule_position(step)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(step)
        optimizer_group_lrs = apply_lr_multiplier(optimizer.param_groups, lrm)
        for group in optimizer.param_groups:
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        if scaler is not None:
            gradients_are_synchronized = (
                synchronize_legacy_gradients_for_clipping() if args.grad_clip_norm > 0 else False
            )
            local_nonfinite = loss_nonfinite
            if args.grad_clip_norm > 0:
                _, bad_norm = clip_grad_norm_and_check_(model.parameters(), args.grad_clip_norm)
                local_nonfinite = local_nonfinite | bad_norm.to(device=device)
            train_loss, found_nonfinite = reduce_mean_and_any(
                train_loss,
                local_nonfinite,
                world_size=ddp_world_size,
                distributed=is_ddp_initialized(),
            )
            # In distributed training, all ranks must agree on whether to skip the step.
            # Each rank may independently encounter inf/nan gradients, so we all-reduce
            # the found_inf flag (MAX = if any rank found inf, all ranks skip).
            if found_nonfinite:
                for value in found_inf_values:
                    value.fill_(1.0)
            if is_ddp_initialized():
                for value in found_inf_values:
                    dist.all_reduce(value, op=dist.ReduceOp.MAX)
            found_grad_overflow = any(float(value.item()) != 0.0 for value in found_inf_values)
            if found_nonfinite or found_grad_overflow:
                raise FloatingPointError(
                    f"non-finite BASE loss/gradient synchronized at step {step}; "
                    "stopping before optimizer update"
                )
            elif not (found_loss_spike and args.loss_spike_action == "stop"):
                with op_profiler.record("optimizer/step"):
                    if fsdp2_enabled or args.optimizer_impl == "adamw":
                        scaler.step(optimizer)
                    else:
                        scaler.step(
                            optimizer,
                            gradients_are_synchronized=gradients_are_synchronized,
                        )
            if not (found_loss_spike and args.loss_spike_action == "stop"):
                scaler.update()
        else:
            gradients_are_synchronized = (
                synchronize_legacy_gradients_for_clipping() if args.grad_clip_norm > 0 else False
            )
            if args.grad_clip_norm > 0:
                _, bad_grad = clip_grad_norm_and_check_(model.parameters(), args.grad_clip_norm)
            else:
                bad_grad = nonfinite_grad_flag(model.parameters(), device=device)
            local_nonfinite = loss_nonfinite | bad_grad.to(device=device)
            train_loss, found_nonfinite = reduce_mean_and_any(
                train_loss,
                local_nonfinite,
                world_size=ddp_world_size,
                distributed=is_ddp_initialized(),
            )
            if found_nonfinite:
                raise FloatingPointError(
                    f"non-finite BASE loss/gradient synchronized at step {step}; stopping"
                )
            elif found_loss_spike and args.loss_spike_action == "stop":
                print0(f"WARNING: loss spike at step {step}; skipping optimizer step")
            else:
                with op_profiler.record("optimizer/step"):
                    if fsdp2_enabled or args.optimizer_impl == "adamw":
                        optimizer.step()
                    else:
                        optimizer.step(gradients_are_synchronized=gradients_are_synchronized)
        model.zero_grad(set_to_none=True)
        op_profiler.step()
        if found_loss_spike and args.loss_spike_action == "stop":
            # This attempt consumed prefetched batches but did not update weights.
            # Rewind the durable loader cursor and leave every applied-update-based
            # counter unchanged; the next loop iteration writes the final checkpoint.
            dataloader_state_dict = dataloader_state_before_step
            skipped_update_count += 1
            profile.write(
                "train_update_skipped",
                step=step,
                reason="loss_spike",
                attempted_update_count=attempted_update_count,
                applied_update_count=applied_update_count,
                skipped_update_count=skipped_update_count,
            )
            continue
        applied_update_count += 1
        retrying_after_overflow = False
        train_loss_f = train_loss.item()  # .item() is a CPU-GPU sync point
        synchronize_training_step(device, scope=args.training_timing_sync)
        update_finished_monotonic = time.perf_counter() if will_log_train_profile else None
        t1 = time.time()
        dt = t1 - t0
        total_training_tokens_seen = scheduled_value_sum(
            batch_size_schedule,
            step + 1,
            total_batch_size,
        )
        total_training_flops_seen = estimate_training_flops_for_steps(step + 1)
        flops_after_step = total_training_flops_seen
        completed_step = step + 1
        # -------------------------------------------------------------------------

        # logging (CPU action only)
        ema_beta = 0.9  # EMA decay factor for some smoothing just for nicer logging
        smooth_train_loss = (
            ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        )  # EMA the training loss
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))  # debias the EMA
        last_train_loss_ema = debiased_smooth_loss
        pct_done = 100 * completed_step / num_iterations
        tok_per_sec = int(current_total_batch_size / dt)
        if completed_step > 10:
            total_training_time += dt  # only count the time after the first 10 steps
        # Calculate ETA based on average time per step (excluding first 10 steps)
        steps_done = completed_step - 10
        if steps_done > 0:
            avg_time_per_step = total_training_time / steps_done
            remaining_steps = num_iterations - completed_step
            eta_seconds = remaining_steps * avg_time_per_step
            eta_str = f" | eta: {eta_seconds / 60:.1f}m"
        else:
            eta_str = ""
        if dataloader_state_dict is None:
            raise RuntimeError("BASE dataloader state was not advanced before step logging")
        crop_ratio = float(dataloader_state_dict.get("crop_ratio", 0.0))
        cropped_tokens = int(dataloader_state_dict.get("cropped_tokens", 0))
        inserted_bos_tokens = int(dataloader_state_dict.get("inserted_bos_tokens", 0))
        loaded_tokens = int(dataloader_state_dict.get("loaded_tokens", 0))
        epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
        train_shape = f"B{args.device_batch_size}xT{args.max_seq_len}"
        should_log_profile = will_log_train_profile
        if should_log_profile or completed_step % 100 == 0:
            prefetch_stats = async_prefetch_stats(train_loader)
        host_memory = host_memory_snapshot() if should_log_profile and args.profile_host_memory else {}
        compute_time_sec = max(0.0, dt - data_wait_time)
        print0(
            f"step {completed_step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | shape: {train_shape} | batch: {current_total_batch_size:,} | accum: {grad_accum_steps} | dt: {dt * 1000:.2f}ms | data: {data_wait_time * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | crop: {crop_ratio:.2%} ({cropped_tokens:,}/{loaded_tokens:,}) | fragment_bos: {inserted_bos_tokens:,} | epoch: {epoch} | total time: {total_training_time / 60:.2f}m{eta_str}"
        )
        if should_log_profile:
            profile.write(
                "train_step",
                step=completed_step,
                total_steps=num_iterations,
                progress=pct_done / 100,
                batch_tokens=current_total_batch_size,
                grad_accum_steps=grad_accum_steps,
                loss=debiased_smooth_loss,
                raw_loss=train_loss_f,
                lr_schedule_clock=args.lr_schedule_clock,
                lr_schedule_position=schedule_position,
                lr_warmup_tokens=lr_warmup_tokens,
                warmdown_tokens=warmdown_tokens,
                mask_document_boundary_targets=args.mask_document_boundary_targets,
                early_position_loss_weight=args.early_position_loss_weight,
                early_position_loss_fraction=args.early_position_loss_fraction,
                eos_loss_weight=args.eos_loss_weight,
                max_token_loss_weight=args.max_token_loss_weight,
                lrm=lrm,
                optimizer_group_lrs=optimizer_group_lrs,
                update_finished_monotonic=update_finished_monotonic,
                dt_sec=dt,
                data_wait_sec=data_wait_time,
                compute_time_sec=compute_time_sec,
                tok_per_sec=tok_per_sec,
                total_training_time_sec=total_training_time,
                total_training_flops=flops_after_step,
                total_training_tokens_seen=total_training_tokens_seen,
                epoch=epoch,
                val_bpb=val_bpb,
                min_val_bpb=min_val_bpb if val_bpb is not None else None,
                best_step=best_step,
                train_loss_ema=last_train_loss_ema,
                early_stop_bad_evals=early_stop_bad_evals,
                early_stop_triggered=early_stop_triggered,
                train_seq_len=args.max_seq_len,
                train_device_batch_size=args.device_batch_size,
                crop_policy=dataloader_state_dict.get("crop_policy", args.crop_policy),
                crop_ratio=crop_ratio,
                cropped_tokens=cropped_tokens,
                inserted_bos_tokens=inserted_bos_tokens,
                loaded_tokens=loaded_tokens,
                trained_loader_tokens=int(dataloader_state_dict.get("trained_tokens", 0)),
                batch_fingerprint=batch_fingerprint,
                **learning_diagnostics,
                prefetch_enabled=prefetch_stats["enabled"],
                prefetch_queue_capacity=prefetch_stats["queue_capacity"],
                prefetch_queue_size=prefetch_stats["queue_size"],
                prefetch_queue_utilization=prefetch_stats["queue_utilization"],
                prefetch_queue_utilization_mean=prefetch_stats["queue_utilization_mean"],
                prefetch_produced_count=prefetch_stats["produced_count"],
                prefetch_consumed_count=prefetch_stats["consumed_count"],
                prefetch_producer_block_sec=prefetch_stats["producer_block_sec"],
                prefetch_consumer_wait_sec=prefetch_stats["consumer_wait_sec"],
                **host_memory,
            )
        if completed_step % 100 == 0:
            log_data = {
                "step": completed_step,
                "total_training_flops": flops_after_step,
                "total_training_time": total_training_time,
                "train/loss": debiased_smooth_loss,
                "train/lrm": lrm,
                "train/lr_schedule_position": schedule_position,
                "train/lr_schedule_clock_tokens": args.lr_schedule_clock == "tokens",
                "train/dt": dt,
                "train/compute_time": compute_time_sec,
                "data/wait_time": data_wait_time,
                "data/prefetch_queue_utilization": prefetch_stats["queue_utilization"],
                "train/batch_tokens": current_total_batch_size,
                "train/grad_accum_steps": grad_accum_steps,
                "train/early_position_loss_weight": args.early_position_loss_weight,
                "train/early_position_loss_fraction": args.early_position_loss_fraction,
                "train/eos_loss_weight": args.eos_loss_weight,
                "train/max_token_loss_weight": args.max_token_loss_weight,
                "train/tok_per_sec": tok_per_sec,
                "train/epoch": epoch,
                "train/seq_len": args.max_seq_len,
                "train/device_batch_size": args.device_batch_size,
                "val/min_bpb": min_val_bpb if val_bpb is not None else None,
                "val/best_step": best_step,
                "early_stop/bad_evals": early_stop_bad_evals,
                "train/loss_spike_count": loss_spike_count,
                "data/crop_ratio": crop_ratio,
                "data/cropped_tokens": cropped_tokens,
                "data/inserted_bos_tokens": inserted_bos_tokens,
                "data/loaded_tokens": loaded_tokens,
            }
            if wandb_run is not None:
                wandb_run.log(log_data)

        # state update
        first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
        step = completed_step

        # Freeze the long-lived setup graph while keeping cyclic GC available for
        # objects created later in this process.
        if first_step_of_run:
            gc.collect()  # manually collect a lot of garbage from setup
            gc.freeze()  # immediately freeze all currently surviving objects and exclude them from GC
        elif step % 5000 == 0:  # every 5000 steps...
            gc.collect()  # manually collect, just to be safe for very, very long runs

    # print a few more stats
    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
    print0(f"Total training time: {total_training_time / 60:.2f}m")
    if val_bpb is not None:
        print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
    join_pending_async_checkpoint()
    profile_final_metrics.update(
        phase="base_train",
        final_step=step,
        total_training_time_sec=total_training_time,
        min_val_bpb=min_val_bpb if val_bpb is not None else None,
        best_step=best_step,
        train_loss_ema=last_train_loss_ema,
        early_stop_triggered=early_stop_triggered,
        stop_reason=stop_reason,
        loss_spike_count=loss_spike_count,
        last_loss_spike=last_loss_spike,
        peak_memory_bytes=get_max_memory(),
        parameter_count=num_parameters,
        total_training_tokens_seen=total_training_tokens_seen,
        total_training_flops_seen=total_training_flops_seen,
    )



if __name__ == "__main__":
    with ExitStack() as resources:
        main(resources)
