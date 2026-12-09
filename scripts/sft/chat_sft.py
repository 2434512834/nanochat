"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.sft.chat_sft --attention-backend sdpa

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.sft.chat_sft -- --attention-backend=sdpa --device-batch-size=16
"""

import argparse
import importlib.util
from contextlib import ExitStack
import gc
import hashlib
import json
import math
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import wandb

from nanochat.runtime.checkpoint_manager import (
    CHECKPOINT_SHA256_KEY,
    RESOLVED_BEST_VERSION_KEY,
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    capture_optimizer_group_options,
    checkpoint_family_directory,
    load_model,
    load_optimizer_state,
    parse_checkpoint_step,
    preflight_training_checkpoint_dir,
    require_latest_resume_checkpoint,
    resolve_training_output_model_tag,
    restore_optimizer_group_options,
    restore_optimizer_state,
    save_checkpoint,
)
from nanochat.common import (
    COMPUTE_DTYPE,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_dist_info,
    is_ddp_initialized,
    print0,
)
from nanochat.data_quality.data_sharding import padded_distributed_indices
from nanochat.data_loaders.dataloader import maybe_async_prefetch
from nanochat.fingerprints import stable_file_snapshot, strict_json_loads
from nanochat.model.gpt_optimizer import (
    adamw_decay_overrides, add_adamw_decay_arguments,
    build_adamw_optimizer, build_muon_optimizer, inherit_adamw_decay_overrides,
)
from nanochat.runtime.training_runtime import (
    HARDWARE_PRESETS,
    add_training_attention_argument,
    apply_post_training_hardware_defaults,
    apply_post_training_optimizer_defaults,
    configure_training_attention,
    validate_training_attention,
)
from tasks.loss_eval import evaluate_bpb, get_token_bytes_for_tokenizer
from nanochat.memory_report import (
    estimate_training_memory,
    format_training_memory_report,
    resolve_memory_preflight_gib,
)
from nanochat.model.optimizer_config import resolve_optimizer_selection
from nanochat.runtime.paths import get_base_dir
from nanochat.post_training.rl_objective import scale_gradients_for_token_mean
from nanochat.post_training.process_reward import build_process_head
from nanochat.post_training.sft_records import COT_OUTPUT_FORMATS, COT_PROMPT_MODES
from nanochat.post_training.sft_process import (
    PROCESS_SFT_PROTOCOL,
    PROCESS_SFT_STATE,
    ProcessStepSampler,
    add_process_head_group,
    capture_process_sft_state,
    evaluate_sft_process,
    gpt_optimizer_warm_start,
    joint_sft_loss_sums,
    load_process_sft_data,
    require_disjoint_joint_splits,
    restore_process_sft_state,
)
from nanochat.runtime.schedules import (
    apply_lr_multiplier,
    FRACTIONAL_LR_SCHEDULE_SCHEMA,
    dataset_epoch_progress,
    eval_steps_for_token_budget,
    fractional_warmup_warmdown_multiplier,
)
from nanochat.runtime.checkpoint_metadata import serialize_gpt_config
from nanochat.runtime.training_random_state import (
    TRAINING_RANDOM_STATE_KEY,
    capture_training_random_state,
    restore_training_random_state,
)
from nanochat.data_quality.text_cleaning import DEFAULT_SFT_TEXT_PROFILE, TEXT_PROFILES
from nanochat.runtime.training_contract import build_training_contract, validate_training_contract
from nanochat.runtime.training_profile import JsonlProfileWriter, resolve_profile_path
from nanochat.runtime.training_runtime import (
    GRADIENT_SYNC_MODES,
    average_gradients,
    clip_grad_norm_and_check_,
    nonfinite_grad_flag,
    reduce_supervised_token_loss,
    require_mapping,
    require_matching,
)
from nanochat.runtime.training_runtime import (
    optional_finite_float as optional_resume_float,
)
from nanochat.runtime.training_runtime import (
    require_int as require_resume_integer,
)
from nanochat.runtime.training_stability import all_ranks_nonfinite
from nanochat.runtime.training_validation import (
    require_positive_int,
    validate_early_stop,
    validate_finite_nonnegative_fields,
    validate_fractional_lr_schedule,
    validate_learning_rates,
    validate_loss_regularization,
    validate_memory_preflight,
)
from tasks.sft.sft_audit import (
    AUDIT_SCHEMA,
    build_audit_report_from_sources,
)
from tasks.common import (
    TaskMixture,
    build_sft_data_contract,
    collect_hub_dataset_contracts,
    validate_sft_resume_data_contract,
)
from tasks.data_plugin import build_plugin_datasets_with_contract
from tasks.local_sft import LocalSFT
from tasks.sft_mixture_config import (
    build_dataset,
    normalize_mixture_config,
    split_uses_weights,
    summarize_config,
)

# -----------------------------------------------------------------------------
# CLI arguments
COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)
COT_VARIANTS = tuple(
    (prompt, output) for prompt in sorted(COT_PROMPT_MODES) for output in sorted(COT_OUTPUT_FORMATS)
)
COT_VARIANT_INDEX = {variant: index for index, variant in enumerate(COT_VARIANTS)}


def validate_sft_resume_contract(saved, current):
    # Initial SFT may start with a fresh optimizer. Exact resume always loads
    # the optimizer state saved by that SFT run.
    validate_training_contract(saved, current, ignored_paths=("configuration.load_optimizer",))


def reduce_sft_supervised_loss(local_loss_sum, local_valid_tokens, *, distributed):
    """Reduce an accumulation window by its global supervised-token count."""
    return reduce_supervised_token_loss(
        local_loss_sum, local_valid_tokens, distributed=distributed,
        empty_message="SFT accumulation window contains no supervised assistant tokens",
    )


def render_sft_training_targets(tokenizer, conversation, *, max_tokens, outcome_supervision):
    """Render the usual SFT mask, with value 2 for supervised answer targets."""
    if not outcome_supervision:
        return tokenizer.render_conversation(conversation, max_tokens=max_tokens)
    ids, mask, regions = tokenizer.render_conversation(
        conversation, max_tokens=max_tokens, include_regions=True,
    )
    return ids, [
        keep + int(keep and region == "answer")
        for keep, region in zip(mask, regions, strict=True)
    ]


def select_sft_conversation(buffer, remaining, *, row_has_conversation, isolate_conversations):
    """Select a whole conversation, or return -1 and let the loader pad the row."""
    if isolate_conversations:
        if row_has_conversation or not buffer or len(buffer[0][0]) > remaining:
            return -1
        return 0
    best_index = -1
    best_length = 0
    for index, conversation in enumerate(buffer):
        length = len(conversation[0])
        if best_length < length <= remaining:
            best_index = index
            best_length = length
    return best_index


def sft_source_attribution_plan(dataset, descriptions=None):
    mixture = getattr(dataset, "mixture_report", None)
    if mixture is not None:
        return list(range(len(dataset.tasks))), [
            {"source_name": entry["source"], "configured_weight": entry["target_weight"],
             "sampling_weight": entry["sampling_weight"]}
            for entry in mixture["sources"]
        ]

    # Repeat-style mixtures store the same task object in multiple slots.
    # The first occurrence assigns that source a stable index across ranks.
    indices_by_task = {}
    source_indices = []
    sources = []
    for task in dataset.tasks:
        source_index = indices_by_task.setdefault(id(task), len(indices_by_task))
        if source_index == len(sources):
            name = (
                descriptions[source_index] if descriptions is not None
                else str(getattr(task, "path", type(task).__name__))
            )
            sources.append({
                "source_name": name,
                "configured_weight": 0,
                "sampling_weight": 0,
            })
        sources[source_index]["configured_weight"] += 1
        sources[source_index]["sampling_weight"] += len(task)
        source_indices.append(source_index)
    return source_indices, sources


def summarize_sft_source_counts(sources, counts):
    total_supervised = sum(count[3] for count in counts)
    return [
        dict(
            source, source_index=index, sampled_records=sampled, consumed_records=consumed,
            packed_tokens=packed, supervised_tokens=supervised, effective_tokens=supervised,
            actual_ratio=supervised / total_supervised if total_supervised else None,
            skipped_records=0, skipped_reason=None,
        )
        for index, (source, (sampled, consumed, packed, supervised)) in enumerate(
            zip(sources, counts, strict=True),
        )
    ]


parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
# Logging
parser.add_argument(
    "--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)"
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
    help="SHA256 ordered token batches for P0 resume-order diagnostics",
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
    "--throughput-preset",
    type=str,
    default="off",
    choices=["off", "balanced", "memory"],
    help="apply opt-in SFT throughput defaults without overriding explicitly provided CLI flags",
)
parser.add_argument(
    "--memory-preflight-gib",
    type=float,
    default=None,
    help="per-rank memory budget; omitted auto-detects 95%% of CUDA memory, 0 only reports",
)
parser.add_argument("--memory-activation-multiplier", type=float, default=12.0)
parser.add_argument("--memory-runtime-overhead-gib", type=float, default=1.0)
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
add_training_attention_argument(parser)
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
    "--compile",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="compile the model with torch.compile; default follows --hardware-preset",
)
parser.add_argument(
    "--compile-mode", choices=COMPILE_MODES, default="default", help="torch.compile runtime mode"
)
parser.add_argument(
    "--gradient-sync",
    choices=GRADIENT_SYNC_MODES,
    default="per_param",
    help="replicated gradient averaging policy before clipping",
)
parser.add_argument(
    "--gradient-sync-bucket-mb",
    type=float,
    default=25.0,
    help="bucket size for --gradient-sync=bucketed",
)
# Model loading
parser.add_argument(
    "--model-source",
    type=str,
    default="base",
    choices=["base", "mid", "sft", "rl"],
    help="checkpoint family to load before SFT",
)
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument(
    "--model-step",
    type=parse_checkpoint_step,
    default=None,
    help="model step to load from (or 'best')",
)
parser.add_argument(
    "--output-model-tag",
    type=str,
    default=None,
    help="output SFT tag; cross-family runs reuse the source tag, same-family new runs derive a distinct continuation tag, and resume must match the source tag",
)
parser.add_argument(
    "--load-optimizer",
    type=int,
    choices=(0, 1),
    default=1,
    help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)",
)
parser.add_argument(
    "--resume",
    action="store_true",
    help="resume loop/optimizer/data order from --model-source=sft checkpoint",
)
# Training horizon
parser.add_argument(
    "--num-iterations", type=int, default=-1, help="number of optimization steps (-1 = full epoch)"
)
# Batch sizes (default: inherit from pretrained checkpoint)
parser.add_argument(
    "--max-seq-len",
    type=int,
    default=None,
    help="max context length (default: inherit from pretrain)",
)
parser.add_argument(
    "--device-batch-size",
    type=int,
    default=None,
    help="per-device batch size (default: inherit from pretrain)",
)
parser.add_argument(
    "--total-batch-size",
    type=int,
    default=None,
    help="total batch size in tokens (default: inherit from pretrain)",
)
# Optimization (default: inherit from pretrained checkpoint)
parser.add_argument(
    "--embedding-lr",
    type=float,
    default=None,
    help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)",
)
parser.add_argument(
    "--unembedding-lr",
    type=float,
    default=None,
    help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)",
)
parser.add_argument(
    "--matrix-lr",
    type=float,
    default=None,
    help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)",
)
parser.add_argument(
    "--optimizer-impl",
    type=str,
    default=None,
    choices=["muon", "adamw"],
    help="full-parameter optimizer; default inherits the source checkpoint",
)
parser.add_argument(
    "--adamw-lr",
    type=float,
    default=None,
    help="global AdamW LR; required or inherited when --optimizer-impl=adamw",
)
add_adamw_decay_arguments(parser)
parser.add_argument(
    "--adamw-fused",
    choices=["off", "on", "auto"],
    default=None,
    help="standard AdamW fused CUDA policy; default inherits AdamW sources, otherwise off",
)
parser.add_argument(
    "--weight-decay", type=float, default=0.0, help="full-parameter AdamW weight decay"
)
parser.add_argument(
    "--grad-clip-norm", type=float, default=0.0,
    help="clip the global gradient norm after token normalization (0 disables)",
)
parser.add_argument(
    "--init-lr-frac",
    type=float,
    default=0.8,
    help="initial LR as a fraction of base LR during warmup",
)
parser.add_argument(
    "--warmup-ratio",
    type=float,
    default=None,
    help="fraction of training spent warming up from --init-lr-frac (new runs: 0.05)",
)
parser.add_argument(
    "--lr-scale", type=float, default=None,
    help="multiply all SFT learning rates by this factor (new runs: 1.0)",
)
parser.add_argument(
    "--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown"
)
parser.add_argument(
    "--final-lr-frac", type=float, default=0.0, help="final LR as fraction of base LR"
)
parser.add_argument(
    "--activation-checkpointing",
    action="store_true",
    help="checkpoint each Transformer block during training to reduce activation memory",
)
parser.add_argument(
    "--loss-impl",
    type=str,
    default="valid_only",
    choices=["valid_only", "chunked_valid_only", "chunked_valid_only_global", "liger_fused"],
    help="masked-token cross entropy; chunked_valid_only_global uses an experimental global reduction",
)
parser.add_argument(
    "--loss-chunk-size",
    type=int,
    default=1024,
    help="maximum valid token rows projected at once by --loss-impl=chunked_valid_only",
)
parser.add_argument(
    "--outcome-supervision-weight", type=float, default=0.0,
    help="extra token loss weight on the gold assistant answer region (0 disables)",
)
parser.add_argument("--process-train", default="", help="labeled process JSONL for joint SFT")
parser.add_argument("--process-val", default="", help="disjoint process validation JSONL")
parser.add_argument("--process-loss-weight", type=float, default=0.0, help="step BCE weight (0 disables)")
parser.add_argument("--process-head-lr", type=float, default=1e-4, help="AdamW LR for the step head")
parser.add_argument("--process-pos-weight", type=float, default=1.0, help="BCE positive-class weight")
parser.add_argument("--process-steps-per-microbatch", type=int, default=1, help="labeled prefix rows per forward")
parser.add_argument(
    "--label-smoothing",
    type=float,
    default=0.0,
    help="masked CE label smoothing epsilon; 0 preserves exact SFT loss",
)
parser.add_argument(
    "--z-loss-coeff",
    type=float,
    default=0.0,
    help="coefficient for masked logit z-loss regularization; 0 disables",
)
# Evaluation
parser.add_argument(
    "--eval-every", type=int, default=200, help="evaluate val bpb every N steps (-1 = disable)"
)
parser.add_argument(
    "--eval-tokens", type=int, default=524288, help="input token slots per validation pass, including padding"
)
parser.add_argument(
    "--save-every",
    type=int,
    default=200,
    help="save a resumable full-parameter checkpoint every N updates; <=0 saves final only",
)
parser.add_argument(
    "--chatcore-every",
    type=int,
    default=-1,
    help="opt-in categorical diagnostic every N steps; full ChatCORE is unavailable",
)
parser.add_argument(
    "--chatcore-max-cat",
    type=int,
    default=-1,
    help="max problems per categorical task for ChatCORE",
)
parser.add_argument(
    "--save-best-checkpoint",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="publish an authenticated immutable best generation when validation improves",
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
# Data mixture
parser.add_argument(
    "--sft-mixture-config",
    type=str,
    default="",
    help="JSON file that explicitly defines train/val SFT task mixtures",
)
parser.add_argument(
    "--data-audit-report",
    type=str,
    default="",
    help="successful tasks.sft.sft_audit JSON to bind to normalized local/reasoning data",
)
parser.add_argument(
    "--mixture-weight-unit",
    type=str,
    default="config",
    choices=["config", "examples", "effective_tokens"],
    help="override train mixture weights as example shares or supervised-token shares",
)
parser.add_argument(
    "--mixture-token-estimate-samples",
    type=int,
    default=None,
    help="rows per source used to estimate effective assistant tokens (default: config or 1024)",
)
parser.add_argument(
    "--data-plugin", type=str, default="", help="SFT data plugin builder as module:function"
)
parser.add_argument(
    "--data-plugin-arg",
    action="append",
    default=[],
    help="argument for --data-plugin builder as KEY=VALUE",
)
parser.add_argument(
    "--local-sft-train",
    type=str,
    default="",
    help="local JSON/JSONL/Parquet SFT data file or directory for training",
)
parser.add_argument(
    "--local-sft-val",
    type=str,
    default="",
    help="local JSON/JSONL/Parquet SFT data file or directory for validation",
)
parser.add_argument(
    "--local-sft-format",
    type=str,
    default="auto",
    choices=["auto", "messages", "sharegpt", "prompt_completion"],
    help="format for local SFT records",
)
parser.add_argument(
    "--local-sft-text-profile",
    type=str,
    default=DEFAULT_SFT_TEXT_PROFILE,
    choices=TEXT_PROFILES,
    help="text cleaning profile for direct local SFT data",
)
parser.add_argument(
    "--local-sft-repeat",
    type=int,
    default=1,
    help="repeat local training data this many times in the mixture",
)
parser.add_argument(
    "--isolate-conversations",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="use one conversation per row by default; disable to pack multiple conversations",
)
def main(resources):
    args = parser.parse_args()
    cli_flags = {token.split("=", 1)[0] for token in sys.argv[1:] if token.startswith("--")}


    def apply_sft_throughput_preset():
        def not_provided(*names):
            return not any(name in cli_flags for name in names)

        if args.throughput_preset == "off":
            return
        if not_provided("--async-dataloader", "--no-async-dataloader"):
            args.async_dataloader = True
        if not_provided("--dataloader-prefetch"):
            args.dataloader_prefetch = 4 if args.throughput_preset == "balanced" else 6
        if not_provided("--profile-jsonl") and not args.profile_jsonl:
            args.profile_jsonl = "auto"
        if args.throughput_preset == "memory":
            if not_provided("--loss-impl"):
                args.loss_impl = "chunked_valid_only"
            if not_provided("--loss-chunk-size"):
                args.loss_chunk_size = 2048
            if not_provided("--activation-checkpointing"):
                args.activation_checkpointing = True


    provisional_device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    configure_training_attention(args, parser, device_type=provisional_device_type, resources=resources)
    if COMPUTE_DTYPE == torch.float16 and provisional_device_type != "cuda":
        parser.error("float16 SFT training requires CUDA; use float32 on CPU/MPS")
    hardware_defaults = apply_post_training_hardware_defaults(
        args,
        cli_flags=cli_flags,
        device_type=provisional_device_type,
        supported_loss_impls=("liger_fused",),
        supports_async_dataloader=True,
    )
    apply_sft_throughput_preset()
    if not 0 <= args.process_loss_weight <= torch.finfo(torch.float32).max:
        parser.error("--process-loss-weight must be finite and non-negative")
    process_supervision = args.process_loss_weight > 0
    process_file_flags = (bool(args.process_train), bool(args.process_val))
    if process_file_flags != (process_supervision, process_supervision):
        parser.error("joint SFT requires --process-train, --process-val and a positive --process-loss-weight")
    if process_supervision:
        if get_dist_info()[3] > 1:
            parser.error("joint process SFT currently supports one rank")
        if any(not math.isfinite(value) or value <= 0 for value in (args.process_head_lr, args.process_pos_weight)):
            parser.error("--process-head-lr and --process-pos-weight must be finite and positive")
        if args.process_steps_per_microbatch < 1:
            parser.error("--process-steps-per-microbatch must be positive")
    if not 0 <= args.outcome_supervision_weight <= torch.finfo(torch.float32).max:
        parser.error("--outcome-supervision-weight must be a finite non-negative FP32 value")
    outcome_supervision = args.outcome_supervision_weight > 0
    if outcome_supervision and args.loss_impl == "liger_fused":
        print0("Outcome Supervision uses chunked_valid_only for per-token loss weights")
        args.loss_impl = "chunked_valid_only"
    if args.num_iterations == 0 or args.num_iterations < -1:
        parser.error("--num-iterations must be -1 or positive")
    if args.resume and (args.model_source != "sft" or not args.load_optimizer):
        parser.error("--resume requires --model-source=sft and --load-optimizer=1")
    if args.chatcore_max_cat == 0 or args.chatcore_max_cat < -1:
        parser.error("--chatcore-max-cat must be -1 or positive")
    if args.loss_impl == "liger_fused":
        if provisional_device_type != "cuda":
            parser.error("--loss-impl=liger_fused requires CUDA")
        if importlib.util.find_spec("liger_kernel") is None:
            parser.error("--loss-impl=liger_fused requires the optional package 'liger-kernel'")
        if args.label_smoothing != 0.0 or args.z_loss_coeff != 0.0:
            parser.error("--loss-impl=liger_fused does not support label smoothing or z-loss")
    if args.eval_tokens <= 0:
        parser.error("--eval-tokens must be positive")
    if not math.isfinite(args.init_lr_frac) or not 0.0 < args.init_lr_frac <= 1.0:
        parser.error("--init-lr-frac must be finite and in (0, 1]")
    if args.local_sft_repeat < 1:
        parser.error("--local-sft-repeat must be >= 1")
    if args.adamw_lr is not None and (not math.isfinite(args.adamw_lr) or args.adamw_lr <= 0):
        parser.error("--adamw-lr must be positive and finite")
    if args.optimizer_impl == "muon" and args.adamw_lr is not None:
        parser.error("--adamw-lr is only valid with --optimizer-impl=adamw")
    if args.optimizer_impl == "muon" and args.adamw_fused not in {None, "off"}:
        parser.error("--adamw-fused is only valid with --optimizer-impl=adamw")
    try:
        validate_finite_nonnegative_fields((
            ("--weight-decay", args.weight_decay),
            ("--grad-clip-norm", args.grad_clip_norm),
        ))
    except ValueError as exc:
        parser.error(str(exc))
    try:
        require_positive_int(args.dataloader_prefetch, "--dataloader-prefetch")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_early_stop(
            args.early_stop_patience, args.early_stop_min_delta, available=args.eval_every > 0
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_fractional_lr_schedule(
            args.warmup_ratio if args.warmup_ratio is not None else (0.0 if args.resume else 0.05),
            args.warmdown_ratio,
            args.final_lr_frac,
        )
        if args.lr_scale is not None and (not math.isfinite(args.lr_scale) or args.lr_scale <= 0):
            raise ValueError("--lr-scale must be positive and finite")
        require_positive_int(args.loss_chunk_size, "--loss-chunk-size")
        validate_loss_regularization(args.label_smoothing, args.z_loss_coeff)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_memory_preflight(
            args.memory_preflight_gib,
            args.memory_activation_multiplier,
            args.memory_runtime_overhead_gib,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not (args.data_plugin or args.sft_mixture_config or args.local_sft_train):
        parser.error("specify SFT training data with --local-sft-train, --sft-mixture-config, or --data-plugin")
    if bool(args.local_sft_train) != bool(args.local_sft_val):
        parser.error("local SFT requires both --local-sft-train and --local-sft-val")
    if args.data_plugin and (
        args.sft_mixture_config or args.local_sft_train or args.local_sft_val
    ):
        parser.error(
            "--data-plugin owns the SFT data source; do not combine it with --sft-mixture-config or --local-sft-*"
        )
    if args.sft_mixture_config and (args.local_sft_train or args.local_sft_val):
        parser.error(
            "--sft-mixture-config owns the mixture; put local_sft entries in the JSON config instead of --local-sft-*"
        )
    if args.mixture_weight_unit != "config" and not args.sft_mixture_config:
        parser.error("--mixture-weight-unit requires --sft-mixture-config")
    if args.mixture_token_estimate_samples is not None:
        if args.mixture_token_estimate_samples < 1:
            parser.error("--mixture-token-estimate-samples must be positive")
        if not args.sft_mixture_config:
            parser.error("--mixture-token-estimate-samples requires --sft-mixture-config")
    user_config = vars(args).copy()


    def load_stable_mixture_config(path):
        config_path = Path(path)
        try:
            payload, identity = stable_file_snapshot(config_path)
        except FileNotFoundError as exc:
            raise ValueError(
                f"SFT mixture config must be a regular non-symlink file: {config_path}"
            ) from exc
        raw_config = strict_json_loads(payload, source=config_path)
        return (
            normalize_mixture_config(raw_config, source=str(config_path)),
            {
                "schema": "nanochat.sft_mixture_config.v1",
                "bytes": identity["bytes"],
                "sha256": identity["sha256"].removeprefix("sha256:"),
            },
        )


    resolved_sft_mixture_config = None
    mixture_config_file_contract = None
    if args.sft_mixture_config:
        resolved_sft_mixture_config, mixture_config_file_contract = load_stable_mixture_config(
            args.sft_mixture_config
        )


    def auditable_sources_from_config(config, split):
        sources = []
        for entry in config[split]:
            task_type = entry["task"]
            if task_type != "local_sft":
                continue
            source_path = entry.get("path")
            if not source_path:
                raise ValueError(f"{task_type} entry requires path")
            source_format = entry.get("format", "auto")
            text_profile = entry.get("text_profile", DEFAULT_SFT_TEXT_PROFILE)
            sources.append((source_path, task_type, source_format, text_profile))
        return sources


    def current_auditable_sources():
        if resolved_sft_mixture_config is not None:
            return (
                auditable_sources_from_config(resolved_sft_mixture_config, "train"),
                auditable_sources_from_config(resolved_sft_mixture_config, "val"),
            )
        train_sources = []
        val_sources = []
        if args.local_sft_train:
            train_sources.append(
                (
                    args.local_sft_train,
                    "local_sft",
                    args.local_sft_format,
                    args.local_sft_text_profile,
                )
            )
        if args.local_sft_val:
            val_sources.append(
                (
                    args.local_sft_val,
                    "local_sft",
                    args.local_sft_format,
                    args.local_sft_text_profile,
                )
            )
        return train_sources, val_sources


    audit_train_sources, audit_val_sources = current_auditable_sources()
    saved_audit_report = None
    if args.data_audit_report:
        with open(args.data_audit_report, "rb") as audit_file:
            saved_audit_report = strict_json_loads(
                audit_file.read(),
                source=args.data_audit_report,
            )
        if not isinstance(saved_audit_report, dict):
            raise ValueError("SFT data audit must be a JSON object")
        if saved_audit_report.get("schema") != AUDIT_SCHEMA:
            raise ValueError(
                f"unsupported SFT audit schema {saved_audit_report.get('schema')!r}; expected {AUDIT_SCHEMA!r}"
            )
        if saved_audit_report.get("ok") is not True:
            raise ValueError("SFT data audit did not pass; refusing to start training")

    sft_audit_contract = None
    if audit_train_sources or audit_val_sources or saved_audit_report is not None:
        audit_max_chars = (
            int(saved_audit_report["max_chars"]) if saved_audit_report is not None else 8192
        )
        live_audit_report = build_audit_report_from_sources(
            audit_train_sources,
            val_sources=audit_val_sources,
            max_chars=audit_max_chars,
            mixture_config=args.sft_mixture_config,
        )
        if live_audit_report.get("ok") is not True:
            raise ValueError(
                "current SFT data failed its audit before model initialization: "
                f"{live_audit_report.get('blocking_issue_count', 'unknown')} blocking issues; "
                "run tasks.sft.sft_audit for details"
            )
        sft_audit_contract = {
            "report_schema": AUDIT_SCHEMA,
            "max_chars": audit_max_chars,
            "data_contract": live_audit_report["data_contract"],
        }
        if saved_audit_report is not None:
            if saved_audit_report.get("data_contract") != sft_audit_contract["data_contract"]:
                raise ValueError(
                    "SFT normalized data fingerprint differs from --data-audit-report; "
                    "the data changed after auditing"
                )
    # -----------------------------------------------------------------------------

    local_train_tasks = []
    local_val_tasks = []
    if args.local_sft_train:
        local_train = LocalSFT(
            args.local_sft_train,
            fmt=args.local_sft_format,
            text_profile=args.local_sft_text_profile,
        )
        local_train_tasks = [local_train for _ in range(args.local_sft_repeat)]
        print0(
            f"Local SFT train: {args.local_sft_train} ({len(local_train):,} rows x{args.local_sft_repeat})"
        )

    if args.local_sft_val:
        local_val = LocalSFT(
            args.local_sft_val,
            fmt=args.local_sft_format,
            text_profile=args.local_sft_text_profile,
        )
        local_val_tasks = [local_val]
        print0(f"Local SFT val: {args.local_sft_val} ({len(local_val):,} rows)")

    # Compute init
    device_type = provisional_device_type
    ddp, ddp_rank, _, ddp_world_size, device = compute_init(device_type, seed=args.seed)
    resources.callback(compute_cleanup)
    print0(
        "Hardware preset: "
        f"requested={hardware_defaults.requested} "
        f"resolved={hardware_defaults.resolved} "
        f"applied={json.dumps(hardware_defaults.applied, sort_keys=True)}"
    )
    user_config["hardware_preset_requested"] = hardware_defaults.requested
    user_config["hardware_preset_resolved"] = hardware_defaults.resolved
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied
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
    master_process = ddp_rank == 0
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE}")
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
    if device_type == "cuda":
        gpu_device_index = device.index if device.index is not None else torch.cuda.current_device()
        gpu_device_name = torch.cuda.get_device_name(gpu_device_index)
        print0(f"GPU: {gpu_device_name}")

    # Load the model and tokenizer
    model, tokenizer, meta = load_model(
        args.model_source,
        device,
        phase="train",
        model_tag=args.model_tag,
        step=args.model_step,
    )
    training_attention_backend, attention_backend_reason = validate_training_attention(
        args.attention_backend, model_config=model.config, device=device, dtype=COMPUTE_DTYPE
    )
    print0(f"Attention backend: {training_attention_backend} ({attention_backend_reason})")
    user_config["effective_attention_backend"] = training_attention_backend
    runtime_tokenizer_fingerprint = meta.get(TOKENIZER_FINGERPRINT_KEY)
    if runtime_tokenizer_fingerprint is None:
        raise ValueError("SFT requires a tokenizer fingerprint in the source checkpoint")
    parent_checkpoint = dict(meta[RESOLVED_CHECKPOINT_KEY])
    source_model_tag = parent_checkpoint["model_tag"]
    source_model_step = parent_checkpoint["step"]
    source_context_length = model.config.sequence_len
    output_dirname = resolve_training_output_model_tag(
        output_family="sft",
        source_family=args.model_source,
        source_model_tag=source_model_tag,
        requested_output_model_tag=args.output_model_tag,
        resume=args.resume,
    )
    base_dir = get_base_dir()
    checkpoint_dir = checkpoint_family_directory(
        "sft",
        output_dirname,
        base_dir=base_dir,
    )
    preflight_training_checkpoint_dir(checkpoint_dir, resume=args.resume)
    if args.resume:
        require_latest_resume_checkpoint(checkpoint_dir, source_model_step)
    args.output_model_tag = output_dirname
    user_config["output_model_tag"] = output_dirname
    if args.resume and meta.get("user_config", {}).get("seed", 42) != args.seed:
        raise ValueError("SFT resume requires the checkpoint seed")
    if args.resume and meta.get("compute_dtype") != str(COMPUTE_DTYPE):
        raise ValueError(
            "SFT state/cursor resume requires the same recorded compute dtype: "
            f"checkpoint={meta.get('compute_dtype')!r}, runtime={str(COMPUTE_DTYPE)!r}"
        )

    # Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value = override)
    pretrain_user_config = meta.get("user_config", {})
    if not isinstance(pretrain_user_config, dict):
        pretrain_user_config = {}
    if args.warmup_ratio is None:
        args.warmup_ratio = pretrain_user_config.get("warmup_ratio", 0.0) if args.resume else 0.05
    if args.lr_scale is None:
        args.lr_scale = pretrain_user_config.get("lr_scale", 1.0) if args.resume else 1.0
    validate_fractional_lr_schedule(args.warmup_ratio, args.warmdown_ratio, args.final_lr_frac)
    if not math.isfinite(args.lr_scale) or args.lr_scale <= 0:
        raise ValueError("SFT checkpoint lr_scale must be positive and finite")
    pretrain_model_config = meta.get("model_config", {})
    optimizer_selection = resolve_optimizer_selection(
        optimizer_impl=args.optimizer_impl,
        adamw_lr=args.adamw_lr,
        adamw_fused=args.adamw_fused,
        source_user_config=pretrain_user_config,
        stage="SFT",
    )
    args.optimizer_impl = optimizer_selection["optimizer_impl"]
    args.adamw_lr = optimizer_selection["adamw_lr"]
    args.adamw_fused = optimizer_selection["adamw_fused"]
    if args.resume:
        inherit_adamw_decay_overrides(args, pretrain_user_config)
    apply_post_training_optimizer_defaults(
        args,
        hardware_defaults,
        cli_flags=cli_flags,
        device_type=device_type,
    )
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    for name, fallback, source, source_key in [
        ("max_seq_len", model.config.sequence_len, pretrain_model_config, "sequence_len"),
        ("device_batch_size", 32, meta, None),
        ("total_batch_size", 524288, meta, None),
        ("embedding_lr", 0.3, pretrain_user_config, None),
        ("unembedding_lr", 0.004, pretrain_user_config, None),
        ("matrix_lr", 0.02, pretrain_user_config, None),
    ]:
        arg_val = getattr(args, name)
        pretrain_val = source.get(source_key or name)
        if arg_val is None:
            resolved = pretrain_val if pretrain_val is not None else fallback
            setattr(args, name, resolved)
            print0(f"Inherited {name}={resolved} from pretrained checkpoint")
        elif pretrain_val is not None and arg_val != pretrain_val:
            print0(
                f"NOTE: --{name.replace('_', '-')}={arg_val} overrides pretrained value of {pretrain_val}"
            )
        else:
            print0(f"Using {name}={arg_val}")

    for name in ("max_seq_len", "device_batch_size", "total_batch_size"):
        value = getattr(args, name)
        require_positive_int(value, f"resolved {name}")
    resolved_learning_rates = (
        (f"resolved {name}", getattr(args, name))
        for name in ("embedding_lr", "unembedding_lr", "matrix_lr")
    )
    if args.optimizer_impl == "muon":
        validate_learning_rates(resolved_learning_rates, subject="SFT policy")
    else:
        validate_finite_nonnegative_fields(resolved_learning_rates)
    validate_finite_nonnegative_fields((("--weight-decay", args.weight_decay),))

    if args.optimizer_impl == "adamw":
        incompatible = cli_flags.intersection(("--embedding-lr", "--unembedding-lr", "--matrix-lr"))
        if incompatible and not args.resume:
            parser.error(f"AdamW does not use {', '.join(sorted(incompatible))}; use --adamw-lr")
    elif args.optimizer_impl == "muon" and args.weight_decay != 0.0 and not args.resume:
        parser.error("--weight-decay is only supported with AdamW")

    if args.loss_impl == "liger_fused" and model.lm_head.bias is not None:
        parser.error("--loss-impl=liger_fused requires a checkpoint with lm_head_bias=False")
    if args.max_seq_len != model.config.sequence_len:
        print0(f"Migrating context length from {model.config.sequence_len} to {args.max_seq_len}")
        model.set_context_length(args.max_seq_len)
    memory_preflight_report = estimate_training_memory(
        model.config,
        device_batch_size=args.device_batch_size + (args.process_steps_per_microbatch if process_supervision else 0),
        world_size=ddp_world_size,
        compute_dtype=COMPUTE_DTYPE,
        activation_multiplier=args.memory_activation_multiplier,
        activation_checkpointing=args.activation_checkpointing,
        loss_impl=args.loss_impl,
        loss_chunk_size=args.loss_chunk_size,
        runtime_overhead_gib=args.memory_runtime_overhead_gib,
        gpu_memory_gib=args.memory_preflight_gib,
        optimizer_impl=args.optimizer_impl,
        distributed_backend=(
            "replicated" if args.optimizer_impl == "adamw" or ddp_world_size == 1 else "muon_zero2"
        ),
    )
    print0(format_training_memory_report(memory_preflight_report))
    if memory_preflight_report["fits_training"] is False:
        raise SystemExit(
            f"Memory preflight failed: estimated {memory_preflight_report['memory_gib']['training_total_per_gpu']:.2f} GiB/rank "
            f"exceeds --memory-preflight-gib={args.memory_preflight_gib:.2f}"
        )

    model.configure_activation_checkpointing("full" if args.activation_checkpointing else "none")
    if args.activation_checkpointing:
        print0("Activation checkpointing: enabled per Transformer block")
    if args.loss_impl in {"chunked_valid_only", "chunked_valid_only_global"}:
        print0(
            "Checkpoint-recomputed chunked valid-only cross entropy: enabled with "
            f"{args.loss_chunk_size} token rows/chunk (not a Triton fused kernel)"
        )
    elif args.loss_impl == "liger_fused":
        print0("Liger fused linear cross entropy: enabled (optional liger-kernel path)")
    user_config.update(vars(args))
    orig_model = model
    if args.compile:
        compile_kwargs = {"dynamic": False}
        if args.compile_mode != "default":
            compile_kwargs["mode"] = args.compile_mode
        model.prepare_context(args.max_seq_len)
        model = torch.compile(model, **compile_kwargs)
    else:
        print0("torch.compile disabled for this run")
    num_flops_per_token = model.estimate_flops()
    tokens_per_fwdbwd = (
        args.device_batch_size * args.max_seq_len
    )  # tokens per iteration for a single rank
    world_tokens_per_fwdbwd = (
        tokens_per_fwdbwd * ddp_world_size
    )  # total tokens per iteration for all ranks
    if args.total_batch_size % world_tokens_per_fwdbwd != 0:
        raise ValueError(
            f"total_batch_size ({args.total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}"
        )
    grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd
    print0(
        f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}"
    )
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(
        f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}"
    )
    token_bytes = get_token_bytes_for_tokenizer(tokenizer, device=device)

    # Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
    # SFT uses zero decay for Muon and its companion AdamW groups.
    adamw_group_decay = adamw_decay_overrides(args)
    if args.optimizer_impl == "adamw":
        optimizer = build_adamw_optimizer(
            orig_model,
            lr=args.adamw_lr,
            group_weight_decay=adamw_group_decay,
            fused=args.adamw_fused,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = build_muon_optimizer(
            model,
            unembedding_lr=args.unembedding_lr,
            embedding_lr=args.embedding_lr,
            matrix_lr=args.matrix_lr,
            matrix_weight_decay=0.0,
            non_matrix_weight_decay=0.0,
            compile_optimizer=args.compile,
        )
    process_head = None
    saved_process_state = None
    if process_supervision:
        # Keep synthetic head initialization independent of the GPT training RNG.
        with torch.random.fork_rng(devices=[]):
            process_head = build_process_head(orig_model.config.n_embd, zero_init=False).to(device)
        if args.resume:
            add_process_head_group(optimizer, process_head, lr=args.process_head_lr)
    fresh_base_lrs = [float(group["initial_lr"]) for group in optimizer.param_groups]

    # Optionally warm-start optimizer from pretrained checkpoint (momentum buffers etc.)
    # Note: load_state_dict overwrites param_group metadata (LRs, betas, etc.) with the
    # pretrained values. Since pretraining warmdown brings LRs to ~0, we must save and
    # restore every fresh SFT parameter-group option after loading.
    optimizer_restored = False
    if args.load_optimizer:
        optimizer_data = load_optimizer_state(
            args.model_source,
            device,
            rank=ddp_rank,
            model_tag=source_model_tag,
            step=source_model_step,
            resolved_best_version=meta.get(RESOLVED_BEST_VERSION_KEY),
            require_contract=args.resume,
            expected_checkpoint_sha256=meta.get(CHECKPOINT_SHA256_KEY),
        )
        if optimizer_data is not None:
            if args.resume:
                saved_process_state = optimizer_data.get(PROCESS_SFT_STATE)
                if process_supervision and saved_process_state is None:
                    raise ValueError("exact joint SFT resume requires authenticated process head state")
                if not process_supervision and saved_process_state is not None:
                    raise ValueError("exact SFT resume from a joint checkpoint requires process supervision")
            else:
                optimizer_data = gpt_optimizer_warm_start(optimizer_data)
            fresh_group_options = capture_optimizer_group_options(optimizer)
            restored_optimizer = restore_optimizer_state(optimizer, optimizer_data)
            del optimizer_data
            if restored_optimizer:
                optimizer_restored = True
                if not args.resume:
                    restore_optimizer_group_options(optimizer, fresh_group_options)
                    print0(
                        "Loaded optimizer state from pretrained checkpoint "
                        "(moment buffers only; runtime group options restored)"
                    )
                else:
                    print0("Restored exact SFT optimizer state")
        else:
            print0("WARNING: optimizer checkpoint not found, starting with a fresh optimizer")
    if args.resume and not optimizer_restored:
        raise ValueError("exact SFT resume requires a compatible optimizer checkpoint")
    if process_head is not None and not args.resume:
        add_process_head_group(optimizer, process_head, lr=args.process_head_lr)
    training_parameters = tuple(orig_model.parameters())
    if process_head is not None:
        training_parameters += tuple(process_head.parameters())

    # GradScaler for fp16 training (bf16/fp32 don't need it)
    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
    local_backward_divisor = args.total_batch_size // ddp_world_size if scaler is not None else 1
    if scaler is not None:
        print0("GradScaler enabled for fp16 training")

    # SFT data mixture and DataLoader
    sft_mixture_plan = None
    plugin_data_contract = None
    mixture_data_contract = None
    if args.data_plugin:
        train_dataset, val_dataset, plugin_data_contract = build_plugin_datasets_with_contract(
            args.data_plugin,
            args.data_plugin_arg,
        )
        print0(f"SFT data plugin: {args.data_plugin}")
        if args.data_plugin_arg:
            print0(f"  plugin args: {', '.join(args.data_plugin_arg)}")
    elif args.sft_mixture_config:
        sft_mixture_config = resolved_sft_mixture_config
        if not isinstance(sft_mixture_config, dict):
            raise RuntimeError("resolved SFT mixture config is missing")
        if not isinstance(mixture_config_file_contract, dict):
            raise RuntimeError("resolved SFT mixture config has no file contract")
        if not sft_mixture_config["val"]:
            raise ValueError("--sft-mixture-config requires a non-empty val mixture")

        def count_effective_sft_tokens(conversation):
            ids, mask = tokenizer.render_conversation(conversation, max_tokens=args.max_seq_len + 1)
            if len(ids) != len(mask):
                raise ValueError(
                    "tokenizer returned different token/mask lengths while planning SFT mixture"
                )
            effective_tokens = sum(bool(value) for value in mask[1:])
            if effective_tokens <= 0:
                source = conversation.get("sft_options", {}).get("source", "SFT mixture row")
                raise ValueError(
                    f"{source}: no supervised assistant tokens remain at max_seq_len={args.max_seq_len}"
                )
            return effective_tokens

        train_weight_unit_override = (
            None if args.mixture_weight_unit == "config" else args.mixture_weight_unit
        )
        train_dataset = build_dataset(
            sft_mixture_config,
            "train",
            default_local_format=args.local_sft_format,
            effective_token_counter=count_effective_sft_tokens,
            weight_unit_override=train_weight_unit_override,
            token_estimate_samples_override=args.mixture_token_estimate_samples,
        )
        val_dataset = build_dataset(
            sft_mixture_config,
            "val",
            default_local_format=args.local_sft_format,
            effective_token_counter=count_effective_sft_tokens,
            token_estimate_samples_override=args.mixture_token_estimate_samples,
        )
        mixture_summary = summarize_config(sft_mixture_config)
        mixture_config_sha256 = mixture_config_file_contract["sha256"]
        sft_mixture_plan = {
            "config_path": os.path.abspath(args.sft_mixture_config),
            "config_sha256": mixture_config_sha256,
            "train": getattr(train_dataset, "mixture_report", None),
            "val": getattr(val_dataset, "mixture_report", None),
        }
        mixture_data_contract = {
            "schema": "nanochat.sft_mixture_content.v1",
            "config": mixture_config_file_contract,
            "train": sft_mixture_plan["train"],
            "val": sft_mixture_plan["val"],
        }
        print0(f"SFT mixture config: {args.sft_mixture_config}")
        print0(f"  train: {'; '.join(mixture_summary['train'])}")
        print0(f"  val: {'; '.join(mixture_summary['val'])}")
        if split_uses_weights(sft_mixture_config, "train") or split_uses_weights(
            sft_mixture_config, "val"
        ):
            print0(
                f"  weighted mixture: train={split_uses_weights(sft_mixture_config, 'train')} val={split_uses_weights(sft_mixture_config, 'val')}"
            )
        for split in ("train", "val"):
            report = sft_mixture_plan[split]
            if report is None:
                continue
            print0(
                f"  {split} weight unit: {report['weight_unit']} (virtual epoch={report['epoch_size']:,})"
            )
            for source in report["sources"]:
                line = (
                    f"    {source['source']}: target={source['target_fraction']:.2%}, "
                    f"sample={source['expected_sample_fraction']:.2%}"
                )
                token_fraction = source["expected_effective_token_fraction"]
                estimate = source["effective_token_estimate"]
                if token_fraction is not None and estimate is not None:
                    line += (
                        f", effective_tokens={token_fraction:.2%}, "
                        f"mean_valid_tokens={estimate['mean']:.1f} "
                        f"(n={estimate['sample_count']:,})"
                    )
                print0(line)
    else:
        train_dataset = TaskMixture(local_train_tasks)
        val_dataset = TaskMixture(local_val_tasks)

    # Local SFT sources were read once by the audit and once by the concrete
    # dataset constructors above. Re-audit now so a mutation between those reads is
    # rejected; training uses the already materialized dataset objects afterwards.
    if sft_audit_contract is not None:
        final_audit_report = build_audit_report_from_sources(
            audit_train_sources,
            val_sources=audit_val_sources,
            max_chars=sft_audit_contract["max_chars"],
            mixture_config=args.sft_mixture_config,
        )
        final_audit_contract = {
            "report_schema": AUDIT_SCHEMA,
            "max_chars": sft_audit_contract["max_chars"],
            "data_contract": final_audit_report["data_contract"],
        }
        if final_audit_report.get("ok") is not True:
            raise ValueError("current SFT data no longer passes its audit after dataset loading")
        if final_audit_contract != sft_audit_contract:
            raise RuntimeError(
                "SFT local/mixture data changed while constructing the training datasets"
            )

    builtin_data_contracts = collect_hub_dataset_contracts(train_dataset, val_dataset)
    sft_data_contract = build_sft_data_contract(
        builtin_contracts=builtin_data_contracts,
        audit_contract=sft_audit_contract,
        plugin_contract=plugin_data_contract,
        mixture_contract=mixture_data_contract,
    )
    process_contract = None
    process_train = process_val = process_sampler = None
    if process_head is not None:
        process_train = load_process_sft_data(
            args.process_train, tokenizer, max_seq_len=args.max_seq_len, require_both_classes=True,
        )
        process_val = load_process_sft_data(args.process_val, tokenizer, max_seq_len=args.max_seq_len)
        require_disjoint_joint_splits(train_dataset, val_dataset, process_train, process_val)
        process_sampler = ProcessStepSampler(process_train, seed=args.seed)
        process_contract = {
            "protocol": PROCESS_SFT_PROTOCOL,
            "train_sha256": process_train.identity["sha256"],
            "val_sha256": process_val.identity["sha256"],
            "train_steps": len(process_train.steps),
            "val_steps": len(process_val.steps),
        }
        print0(
            f"Joint SFT process labels: train={len(process_train.steps):,}, "
            f"val={len(process_val.steps):,}, loss weight={args.process_loss_weight:g}"
        )
    print0(f"Training mixture: {len(train_dataset):,} rows")
    if args.isolate_conversations:
        print0("SFT attention isolation: one conversation per row for training and validation")
    train_shard_indices, train_padding_examples = padded_distributed_indices(
        len(train_dataset), ddp_world_size, ddp_rank
    )
    val_shard_indices, val_padding_examples = padded_distributed_indices(
        len(val_dataset), ddp_world_size, ddp_rank
    )
    if train_padding_examples:
        print0(
            "WARNING: distributed SFT train sharding repeats "
            f"{train_padding_examples} tail-padding example(s) globally per epoch"
        )
    if val_padding_examples:
        print0(
            "WARNING: distributed SFT validation sharding repeats "
            f"{val_padding_examples} tail-padding example(s) globally per sampler cycle"
        )
    source_indices, training_sources = [], []
    if args.profile_jsonl:
        descriptions = mixture_summary["train"] if args.sft_mixture_config else None
        source_indices, training_sources = sft_source_attribution_plan(train_dataset, descriptions)
    _sft_mutable_resume_fields = {
        "run",
        "device_type",
        "model_source",
        "model_tag",
        "model_step",
        "output_model_tag",
        "save_every",
        "save_best_checkpoint",
        "profile_jsonl",
        "profile_every",
        "profile_batch_fingerprint",
        "throughput_preset",
        "memory_preflight_gib",
        "memory_activation_multiplier",
        "memory_runtime_overhead_gib",
        "local_sft_train",
        "local_sft_val",
        "sft_mixture_config",
        "data_audit_report",
        "resume",
    }
    sft_contract_mixture_plan = (
        None
        if sft_mixture_plan is None
        else {key: value for key, value in sft_mixture_plan.items() if key != "config_path"}
    )
    sft_configuration = vars(args).copy()
    del sft_configuration["attention_backend"]  # the effective backend is recorded in runtime
    del sft_configuration["process_train"], sft_configuration["process_val"]
    if process_head is None:
        for key in ("process_loss_weight", "process_head_lr", "process_pos_weight", "process_steps_per_microbatch"):
            del sft_configuration[key]
    if args.lr_scale == 1.0:
        del sft_configuration["lr_scale"]
    if args.grad_clip_norm == 0:
        del sft_configuration["grad_clip_norm"]
    if not outcome_supervision:
        del sft_configuration["outcome_supervision_weight"]
    if not args.isolate_conversations:
        # Keep exact resumes compatible with checkpoints from the original best-fit loader.
        del sft_configuration["isolate_conversations"]
    sft_training_contract = build_training_contract(
        "chat_sft",
        sft_configuration,
        runtime={
            **({"process_supervision": process_contract} if process_contract is not None else {}),
            "compute_dtype": str(COMPUTE_DTYPE),
            "device_type": device_type,
            "world_size": ddp_world_size,
            "grad_accum_steps": grad_accum_steps,
            "tokenizer_fingerprint": runtime_tokenizer_fingerprint,
            "sft_data_contract": sft_data_contract,
            "sft_mixture_plan": sft_contract_mixture_plan,
            "train_examples": len(train_dataset),
            "validation_examples": len(val_dataset),
            "train_padding_examples": train_padding_examples,
            "validation_padding_examples": val_padding_examples,
            "counter_schema": "nanochat.sft_training_counters.v1",
            "lr_schedule_schema": FRACTIONAL_LR_SCHEDULE_SCHEMA,
            "attention_backend": training_attention_backend,
        },
        mutable_fields=_sft_mutable_resume_fields,
    )
    if args.resume:
        validate_sft_resume_contract(meta.get("training_contract"), sft_training_contract)
        if len(optimizer.param_groups) != len(fresh_base_lrs):
            raise ValueError("SFT optimizer parameter-group count changed during resume")
        for group, base_lr in zip(optimizer.param_groups, fresh_base_lrs, strict=False):
            if group.get("initial_lr") != base_lr:
                raise ValueError(
                    "exact SFT resume optimizer LR anchor is incompatible with "
                    f"{FRACTIONAL_LR_SCHEDULE_SCHEMA}; start a new lineage"
                )
        validate_sft_resume_data_contract(meta.get("sft_data_contract"), sft_data_contract)
    # DataLoader is defined here, it emits inputs, targets : 2D tensors of shape (device_batch_size, max_seq_len)
    # Dataset-driven runs do not know their optimizer-step count in advance. Batch
    # progress is returned alongside each train batch instead of mutating globals;
    # this keeps async prefetch from advancing LR/stop state before a batch is used.
    last_step = False
    current_epoch = 1


    def sft_data_generator_bos_bestfit(split, buffer_size=100):
        """
        ChatML-aligned dataloader for SFT with bestfit-pad packing.

        Conversations are packed using best-fit. When no rendered conversation fits,
        the row is padded instead of being cropped again. Generic chat sources keep
        their configured render-time truncation policy.
        Padding targets use -1 (the cross-entropy ignore index).
        """
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if isinstance(buffer_size, bool) or not isinstance(buffer_size, int) or buffer_size < 1:
            raise ValueError("buffer_size must be a positive integer")
        dataset = train_dataset if split == "train" else val_dataset
        dataset_size = len(dataset)
        if dataset_size <= 0:
            raise ValueError(f"{split} SFT dataset is empty")
        row_capacity = args.max_seq_len + 1  # +1 for target at last position
        pad_token = tokenizer.get_pad_token_id()
        shard_indices = train_shard_indices if split == "train" else val_shard_indices
        shard_size = len(shard_indices)
        dataset_driven = split == "train" and args.num_iterations <= 0
        track_sources = split == "train" and bool(training_sources)
        weight_outcomes = split == "train" and outcome_supervision
        source_counts = [[0, 0, 0, 0] for _source in training_sources] if track_sources else []
        cot_counts = [[0, 0, 0] for _variant in COT_VARIANTS] if track_sources else []

        if args.isolate_conversations:
            buffer_size = 1

        # Buffer whole conversations and their optional profile attribution.
        conv_buffer = []
        cursor = 0
        consumed = 0
        fetched_in_epoch = 0
        epoch_completed = False
        it = 0  # iteration counter

        def refill_buffer():
            nonlocal cursor, fetched_in_epoch
            while len(conv_buffer) < buffer_size:
                # For a dataset-driven run, put each local-shard conversation in
                # the best-fit buffer exactly once before crossing the epoch. This
                # prevents a large buffer from selecting duplicate long rows while
                # shorter unique rows have not been consumed yet.
                if dataset_driven and fetched_in_epoch >= shard_size:
                    break
                dataset_index = shard_indices[cursor]
                source_index = cot_index = None
                if track_sources:
                    conversation, task_index = dataset.example_with_source(dataset_index)
                    source_index = source_indices[task_index]
                    source_counts[source_index][0] += 1
                    options = conversation.get("sft_options", {})
                    cot_index = COT_VARIANT_INDEX.get((options.get("cot_prompt_mode"), options.get("cot_output_format")))
                else:
                    conversation = dataset[dataset_index]
                ids, mask = render_sft_training_targets(
                    tokenizer, conversation, max_tokens=row_capacity, outcome_supervision=weight_outcomes,
                )
                if len(ids) > row_capacity:
                    raise ValueError(
                        f"rendered conversation has {len(ids)} tokens, exceeds row capacity {row_capacity}"
                    )
                if len(ids) < 2 or not any(mask[1:]):
                    source = conversation.get("sft_options", {}).get(
                        "source", f"{split} dataset index {dataset_index}"
                    )
                    raise ValueError(
                        f"{source}: conversation has no supervised assistant target within "
                        f"max_seq_len={args.max_seq_len}; shorten the prompt or raise --max-seq-len"
                    )
                conv_buffer.append((ids, mask, source_index, cot_index))
                cursor = (cursor + 1) % shard_size
                fetched_in_epoch += 1

        while True:
            consumed_before_batch = consumed
            rows = []
            mask_rows = []
            for _ in range(args.device_batch_size):
                row = []
                mask_row = []
                while len(row) < row_capacity:
                    # Ensure the buffer has conversations. In a dataset-driven run
                    # refill may intentionally stop at the epoch boundary.
                    refill_buffer()

                    remaining = row_capacity - len(row)

                    if not conv_buffer:
                        row.extend([pad_token] * remaining)
                        mask_row.extend([0] * remaining)
                        break

                    best_idx = select_sft_conversation(
                        conv_buffer,
                        remaining,
                        row_has_conversation=bool(row),
                        isolate_conversations=args.isolate_conversations,
                    )

                    if best_idx >= 0:
                        # Found a conversation that fits - use it entirely
                        conv, conv_mask, source_index, cot_index = conv_buffer.pop(best_idx)
                        if source_index is not None:
                            shift = int(not row)
                            counts = source_counts[source_index]
                            counts[1] += 1
                            packed = len(conv) - shift
                            supervised = (
                                sum(value != 0 for value in conv_mask[shift:]) if weight_outcomes
                                else sum(conv_mask[shift:])
                            )
                            counts[2] += packed
                            counts[3] += supervised
                            if cot_index is not None:
                                cot = cot_counts[cot_index]
                                cot[0] += 1
                                cot[1] += packed - supervised
                                cot[2] += supervised
                        row.extend(conv)
                        mask_row.extend(conv_mask)
                        consumed += 1
                    else:
                        # No conversation fits - pad the remainder instead of cropping
                        # This ensures we never discard any tokens
                        row.extend([pad_token] * remaining)
                        mask_row.extend([0] * remaining)
                        break  # Row is now full (with padding)

                rows.append(row[:row_capacity])
                mask_rows.append(mask_row[:row_capacity])

            # This generator is advanced once per micro-batch, while
            # --num-iterations is defined in optimizer steps. The outer training
            # loop owns the stopping condition; here we only estimate progress for
            # the LR schedule in micro-batch units.
            it += 1

            # Compute metadata for this exact batch. Returning it is important when
            # maybe_async_prefetch prepares future batches in a background thread.
            batch_meta = None
            if split == "train":
                if args.num_iterations > 0:
                    target_micro_batches = args.num_iterations * grad_accum_steps
                    batch_progress = min(
                        max(it - 1, 0) / max(target_micro_batches - 1, 1),
                        1.0,
                    )
                else:
                    # Intermediate LR progress is based on examples consumed
                    # before this batch. The optimizer loop promotes the globally
                    # completing boundary update to progress=1, while retaining
                    # the peak-LR single-step special case.
                    batch_progress = min(consumed_before_batch / shard_size, 1.0)
                    epoch_completed = epoch_completed or consumed >= shard_size
                batch_meta = {
                    "progress": batch_progress,
                    "epoch": max(1, (max(consumed, 1) - 1) // shard_size + 1),
                    "completes_epoch": dataset_driven and epoch_completed,
                    "examples_consumed_per_rank": consumed,
                    "examples_consumed_before_batch": consumed_before_batch,
                    "epoch_examples_per_rank": shard_size,
                }
                if track_sources:
                    batch_meta["source_counts"] = tuple(tuple(counts) for counts in source_counts)
                    batch_meta["cot_counts"] = tuple(tuple(counts) for counts in cot_counts)

            # Build tensors
            use_cuda = device_type == "cuda"
            batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)
            inputs = (
                batch_tensor[:, :-1]
                .to(device=device, dtype=torch.int32, non_blocking=use_cuda)
                .contiguous()
            )
            targets = (
                batch_tensor[:, 1:]
                .to(device=device, dtype=torch.int64, non_blocking=use_cuda)
                .contiguous()
            )

            # Apply the loss mask from render_conversation (mask=1 for assistant completions,
            # mask=0 for user prompts and structural tokens). mask[1:] aligns
            # with targets (shifted by 1). Unmasked positions get -1 (ignore_index).
            mask_tensor = torch.tensor(mask_rows, dtype=torch.int8)
            mask_targets = mask_tensor[:, 1:].to(device=device)
            targets[mask_targets == 0] = -1

            if split == "train":
                token_weights = (
                    1.0 + args.outcome_supervision_weight * (mask_targets == 2).float()
                    if weight_outcomes else None
                )
                yield inputs, targets, batch_meta, token_weights
            else:
                yield inputs, targets


    resume_dataloader_state = meta.get("dataloader_state_dict") if args.resume else None
    if args.resume:
        resume_dataloader_state = require_mapping(
            resume_dataloader_state,
            "SFT resume dataloader_state_dict",
        )
        required_resume_shape = (args.device_batch_size, args.max_seq_len)
        saved_resume_shape = (
            resume_dataloader_state.get("batch_size"),
            resume_dataloader_state.get("sequence_len"),
        )
        if saved_resume_shape != required_resume_shape:
            raise ValueError(
                f"SFT resume data shape differs: checkpoint={saved_resume_shape}, requested={required_resume_shape}"
            )
        require_matching(
            resume_dataloader_state.get("resume_mode"),
            "deterministic_replay",
            "SFT resume dataloader_state_dict.resume_mode",
            runtime_source="supported resume mode",
        )
        step = require_resume_integer(meta.get("step"), "SFT resume metadata step", minimum=1)
        if (
            require_resume_integer(
                meta.get("completed_updates"),
                "SFT resume completed_updates",
                minimum=1,
            )
            != step
        ):
            raise ValueError("SFT resume completed_updates differs from metadata step")
        if require_resume_integer(source_model_step, "SFT resolved checkpoint step", minimum=1) != step:
            raise ValueError("SFT resolved checkpoint step differs from metadata step")
        loop_state = require_mapping(meta.get("loop_state"), "SFT resume loop_state")
        if (
            require_resume_integer(
                loop_state.get("completed_updates"),
                "SFT resume loop_state.completed_updates",
                minimum=1,
            )
            != step
        ):
            raise ValueError("SFT resume loop_state.completed_updates differs from metadata step")
        resume_micro_batches = require_resume_integer(
            resume_dataloader_state.get("yield_index"),
            "SFT resume dataloader_state_dict.yield_index",
        )
        expected_micro_batches = step * grad_accum_steps
        if resume_micro_batches != expected_micro_batches:
            raise ValueError(
                "SFT resume dataloader cursor differs from completed optimizer updates: "
                f"yield_index={resume_micro_batches}, expected={expected_micro_batches}"
            )
        saved_trained_tokens = require_resume_integer(
            resume_dataloader_state.get("trained_tokens"),
            "SFT resume dataloader_state_dict.trained_tokens",
        )
        expected_trained_tokens = (
            expected_micro_batches * args.device_batch_size * args.max_seq_len * ddp_world_size
        )
        if saved_trained_tokens != expected_trained_tokens:
            raise ValueError(
                "SFT resume trained_tokens differs from the deterministic data cursor: "
                f"checkpoint={saved_trained_tokens}, expected={expected_trained_tokens}"
            )
        total_training_tokens_seen = require_resume_integer(
            loop_state.get("total_training_tokens_seen"),
            "SFT resume loop_state.total_training_tokens_seen",
        )
        if total_training_tokens_seen != step * args.total_batch_size:
            raise ValueError(
                "SFT resume total_training_tokens_seen differs from completed optimizer updates"
            )
        if total_training_tokens_seen != saved_trained_tokens:
            raise ValueError("SFT resume loop and dataloader token counters disagree")
        if args.num_iterations > 0 and step >= args.num_iterations:
            raise ValueError("SFT resume checkpoint already reached --num-iterations")

        saved_min = optional_resume_float(
            loop_state.get("min_val_bpb"),
            "SFT resume loop_state.min_val_bpb",
            minimum=0.0,
        )
        min_val_bpb = float("inf") if saved_min is None else saved_min
        val_bpb = optional_resume_float(meta.get("val_bpb"), "SFT resume val_bpb", minimum=0.0)
        best_step = loop_state.get("best_step")
        if best_step is not None:
            best_step = require_resume_integer(
                best_step,
                "SFT resume loop_state.best_step",
            )
            if best_step > step:
                raise ValueError("SFT resume best_step exceeds completed updates")
        if (saved_min is None) != (best_step is None):
            raise ValueError("SFT resume min_val_bpb and best_step must both be null or both be set")
        if val_bpb is not None and saved_min is None:
            raise ValueError("SFT resume has val_bpb without a best-validation state")
        if meta.get("min_val_bpb") != saved_min or meta.get("best_step") != best_step:
            raise ValueError("SFT resume best-validation fields disagree with loop_state")
        early_stop_bad_evals = require_resume_integer(
            loop_state.get("early_stop_bad_evals"),
            "SFT resume loop_state.early_stop_bad_evals",
        )
        early_stop_triggered = loop_state.get("early_stop_triggered")
        if not isinstance(early_stop_triggered, bool):
            raise ValueError("SFT resume loop_state.early_stop_triggered must be bool")
        stop_reason = loop_state.get("stop_reason")
        if stop_reason is not None and (not isinstance(stop_reason, str) or not stop_reason.strip()):
            raise ValueError("SFT resume stop_reason must be a non-empty string or null")
        if not early_stop_triggered and stop_reason is not None:
            raise ValueError("SFT resume has a stop_reason without an early-stop trigger")
        early_stop_state = meta.get("early_stop")
        if not isinstance(early_stop_state, dict):
            raise ValueError("SFT resume checkpoint has no valid early_stop state")
        if (
            early_stop_state.get("bad_evals") != early_stop_bad_evals
            or early_stop_state.get("triggered") != early_stop_triggered
            or early_stop_state.get("stop_reason") != stop_reason
        ):
            raise ValueError("SFT resume early-stop fields disagree with loop_state")
        if early_stop_state.get("enabled") != (args.early_stop_patience >= 0):
            raise ValueError("SFT resume early_stop.enabled differs from runtime")
        if early_stop_state.get("patience") != args.early_stop_patience:
            raise ValueError("SFT resume early_stop.patience differs from runtime")
        if early_stop_state.get("min_delta") != args.early_stop_min_delta:
            raise ValueError("SFT resume early_stop.min_delta differs from runtime")
        if early_stop_triggered:
            raise ValueError(
                "Cannot resume an SFT checkpoint that already terminated via early stopping; "
                "start a new lineage explicitly if further training is intended"
            )
        smooth_train_loss = optional_resume_float(
            loop_state.get("smooth_train_loss"),
            "SFT resume loop_state.smooth_train_loss",
            minimum=0.0,
        )
        if smooth_train_loss is None:
            raise ValueError("SFT resume loop_state.smooth_train_loss must be set")
        last_train_loss_ema = optional_resume_float(
            loop_state.get("last_train_loss_ema"),
            "SFT resume loop_state.last_train_loss_ema",
            minimum=0.0,
        )
        if meta.get("train_loss_ema") != last_train_loss_ema:
            raise ValueError("SFT resume train_loss_ema disagrees with loop_state")
        total_training_time = optional_resume_float(
            loop_state.get("total_training_time"),
            "SFT resume loop_state.total_training_time",
            minimum=0.0,
        )
        if total_training_time is None:
            raise ValueError("SFT resume loop_state.total_training_time must be set")
        progress = optional_resume_float(
            loop_state.get("progress"),
            "SFT resume loop_state.progress",
            minimum=0.0,
            maximum=1.0,
        )
        if progress is None:
            raise ValueError("SFT resume loop_state.progress must be set")
        if args.num_iterations == -1 and progress >= 1.0:
            raise ValueError("SFT resume checkpoint has already completed its dataset epoch")
        best_checkpoint_bpb = optional_resume_float(
            meta.get("best_checkpoint_bpb", saved_min if best_step else None),
            "SFT resume best_checkpoint_bpb", minimum=0.0,
        )
        early_stop_reference_bpb = optional_resume_float(
            early_stop_state.get("reference_bpb", saved_min),
            "SFT resume early_stop.reference_bpb", minimum=0.0,
        )
        current_epoch = require_resume_integer(
            loop_state.get("current_epoch"),
            "SFT resume loop_state.current_epoch",
            minimum=1,
        )
    else:
        resume_micro_batches = 0
        min_val_bpb = float("inf")
        val_bpb = None
        best_step = None
        best_checkpoint_bpb = None
        early_stop_reference_bpb = None
        early_stop_bad_evals = 0
        early_stop_triggered = False
        stop_reason = None
        smooth_train_loss = 0.0
        last_train_loss_ema = None
        total_training_time = 0.0
        progress = 0.0
        step = 0
    resumed_at_step = step if args.resume else None
    if process_head is not None and args.resume:
        restore_process_sft_state(
            saved_process_state, process_head, cursor=resume_micro_batches * args.process_steps_per_microbatch,
            step=step, device=device, scaler=scaler,
        )
    raw_train_loader = sft_data_generator_bos_bestfit("train")
    resources.callback(raw_train_loader.close)
    for _ in range(resume_micro_batches):
        next(raw_train_loader)
    train_loader = maybe_async_prefetch(
        raw_train_loader,
        enabled=args.async_dataloader,
        max_prefetch=args.dataloader_prefetch,
        name="chat_sft_prefetch",
    )
    if train_loader is not raw_train_loader:
        resources.callback(train_loader.close)
    if args.async_dataloader:
        print0(f"Async dataloader enabled: prefetch={args.dataloader_prefetch}")


    # Learning rate schedule (linear warmup, constant, linear warmdown)
    # Same shape as base_train but uses progress (0→1) instead of absolute step counts,
    # because SFT doesn't always know num_iterations in advance (dataset-driven stopping).
    def get_lr_multiplier(progress, *, dataset_single_step=False):
        return args.lr_scale * fractional_warmup_warmdown_multiplier(
            progress,
            init_fraction=args.init_lr_frac,
            warmup_fraction=args.warmup_ratio,
            warmdown_fraction=args.warmdown_ratio,
            final_fraction=args.final_lr_frac,
            single_step=args.num_iterations == 1 or dataset_single_step,
        )


    # Momentum scheduler for Muon optimizer
    def get_muon_momentum(it):
        frac = min(it / 300, 1)
        return (1 - frac) * 0.85 + frac * 0.95


    def sync_replicated_gradients():
        """Synchronize replicated gradients before clipping or an AdamW update."""
        needs_sync = args.optimizer_impl == "adamw" or args.grad_clip_norm > 0
        return average_gradients(
            (param for param in training_parameters if param.requires_grad),
            world_size=ddp_world_size,
            enabled=needs_sync and is_ddp_initialized(),
            strategy=args.gradient_sync,
            bucket_size_mb=args.gradient_sync_bucket_mb,
        )


    # -----------------------------------------------------------------------------
    # Training loop
    x, y, batch_meta, token_weights = next(train_loader)  # pending batch; replay advances only after backward
    consumed_micro_batches = resume_micro_batches
    ema_beta = 0.9  # EMA decay factor
    pad_token_id = tokenizer.get_pad_token_id() if process_head is not None else None

    def checkpoint_optimizer_state(checkpoint_step):
        state = optimizer.state_dict()
        if process_head is not None:
            # The existing numeric/best optimizer artifact authenticates both
            # the optimizer and the auxiliary training state under one digest.
            state[PROCESS_SFT_STATE] = capture_process_sft_state(
                process_head, cursor=consumed_micro_batches * args.process_steps_per_microbatch,
                step=checkpoint_step, device=device, scaler=scaler,
            )
        return state


    def build_checkpoint_meta(checkpoint_step, checkpoint_kind):
        checkpoint_min_val_bpb = min_val_bpb if best_step is not None else None
        return {
            **({"process_supervision": process_contract} if process_contract is not None else {}),
            "step": checkpoint_step,
            TRAINING_RANDOM_STATE_KEY: capture_training_random_state(
                step=checkpoint_step, device=device, scaler=scaler,
            ),
            "completed_updates": checkpoint_step,
            "phase": "chat_sft",
            "checkpoint_kind": checkpoint_kind,
            "compute_dtype": str(COMPUTE_DTYPE),
            "val_bpb": val_bpb,  # loss at last validation check
            "min_val_bpb": checkpoint_min_val_bpb,
            "best_step": best_step,
            "best_checkpoint_bpb": best_checkpoint_bpb,
            "train_loss_ema": last_train_loss_ema,
            "early_stop": {
                "enabled": args.early_stop_patience >= 0,
                "patience": args.early_stop_patience,
                "min_delta": args.early_stop_min_delta,
                "reference_bpb": early_stop_reference_bpb,
                "bad_evals": early_stop_bad_evals,
                "triggered": early_stop_triggered,
                "stop_reason": stop_reason,
            },
            "model_config": serialize_gpt_config(orig_model.config),
            TOKENIZER_FINGERPRINT_KEY: runtime_tokenizer_fingerprint,
            "parent_checkpoint": parent_checkpoint,
            "conversion_method": (
                "resume_supervised_fine_tuning" if args.resume else "supervised_fine_tuning"
            ),
            "context_length_migration": None
            if source_context_length == orig_model.config.sequence_len
            else {
                "from": source_context_length,
                "to": orig_model.config.sequence_len,
                "method": "set_context_length",
            },
            "training_contract": sft_training_contract,
            "user_config": vars(args).copy(),  # inputs to the training script
            "device_batch_size": args.device_batch_size,
            "max_seq_len": args.max_seq_len,
            "total_batch_size": args.total_batch_size,
            "sft_mixture_plan": sft_mixture_plan,
            "sft_data_contract": sft_data_contract,
            "dataloader_state_dict": {
                "yield_index": consumed_micro_batches,
                "resume_mode": "deterministic_replay",
                "batch_size": args.device_batch_size,
                "sequence_len": args.max_seq_len,
                "trained_tokens": consumed_micro_batches
                * args.device_batch_size
                * args.max_seq_len
                * ddp_world_size,
            },
            "loop_state": {
                "completed_updates": step,
                "min_val_bpb": checkpoint_min_val_bpb,
                "best_step": best_step,
                "early_stop_bad_evals": early_stop_bad_evals,
                "early_stop_triggered": early_stop_triggered,
                "stop_reason": stop_reason,
                "smooth_train_loss": smooth_train_loss,
                "last_train_loss_ema": last_train_loss_ema,
                "total_training_time": total_training_time,
                "total_training_tokens_seen": step * args.total_batch_size,
                "progress": progress,
                "current_epoch": current_epoch,
            },
        }


    # Delay external run/file creation until every state/cursor-resume and data-contract
    # check has accepted the checkpoint and the training loop is ready to start.
    wandb_run = (
        None
        if args.run == "dummy" or not master_process
        else wandb.init(
            project="nanochat-sft",
            name=args.run,
            config=user_config,
        )
    )
    profile_path = resolve_profile_path(args.profile_jsonl, base_dir, "chat_sft", output_dirname)
    if wandb_run is not None:
        resources.callback(wandb_run.finish)
    profile = JsonlProfileWriter(
        profile_path,
        rank=ddp_rank,
        metadata={
            "phase": "chat_sft",
            "model_tag": output_dirname,
            "device_type": device_type,
            "world_size": ddp_world_size,
            "seed": args.seed,
            "resume_from_step": meta.get("step") if args.resume else None,
            "user_config": user_config,
        },
    )
    profile_final_metrics = {}
    completed_source_counts = None
    completed_cot_counts = None
    resources.callback(lambda: profile.close(**profile_final_metrics))
    if profile.enabled:
        print0(f"Writing training profile to: {profile.path}")

    restored_random_state = args.resume and restore_training_random_state(meta, device=device, scaler=scaler)
    while True:
        if args.num_iterations > 0 and step >= args.num_iterations:
            last_step = True
        flops_so_far = num_flops_per_token * args.total_batch_size * step

        # Synchronize last_step across all ranks to avoid hangs in the distributed setting
        if ddp:
            last_step_tensor = torch.tensor(last_step, dtype=torch.int32, device=device)
            dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
            last_step = bool(last_step_tensor.item())

        # once in a while: evaluate the val bpb (all ranks participate)
        if step != resumed_at_step and (
            last_step or (args.eval_every > 0 and step % args.eval_every == 0)
        ):
            model.eval()
            val_loader = sft_data_generator_bos_bestfit("val")
            eval_batch_tokens = args.device_batch_size * args.max_seq_len * ddp_world_size
            eval_steps = eval_steps_for_token_budget(args.eval_tokens, eval_batch_tokens)
            if args.eval_tokens < eval_batch_tokens:
                print0(
                    f"WARNING: --eval-tokens={args.eval_tokens:,} is smaller than one eval batch "
                    f"({eval_batch_tokens:,} tokens); running 1 eval step"
                )
            eval_counts = {}
            val_bpb = evaluate_bpb(
                model,
                val_loader,
                eval_steps,
                token_bytes,
                loss_impl=args.loss_impl,
                loss_chunk_size=args.loss_chunk_size,
                counts=eval_counts,
            )
            if process_head is not None:
                process_metrics = evaluate_sft_process(
                    orig_model, process_head, process_val, batch_size=args.process_steps_per_microbatch,
                    pad_token_id=pad_token_id, pos_weight=args.process_pos_weight,
                )
                eval_counts["process_validation"] = process_metrics
                print0(
                    f"Step {step:05d} | Process BCE: {process_metrics['loss']:.4f} | "
                    f"Step accuracy: {process_metrics['accuracy']:.2%}"
                )
            print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
            exact_improved = val_bpb < min_val_bpb
            meaningful_improved = math.isfinite(val_bpb) and (
                early_stop_reference_bpb is None
                or (
                    val_bpb < early_stop_reference_bpb
                    and val_bpb <= early_stop_reference_bpb - args.early_stop_min_delta
                )
            )
            if exact_improved:
                min_val_bpb = val_bpb
                best_step = step
            if args.early_stop_patience >= 0:
                if meaningful_improved:
                    early_stop_reference_bpb = val_bpb
                    early_stop_bad_evals = 0
                elif not last_step and step > 0 and early_stop_reference_bpb is not None:
                    early_stop_bad_evals += 1
                    print0(
                        f"SFT early-stop watch: {early_stop_bad_evals}/{args.early_stop_patience} "
                        f"evals without val bpb improvement >= {args.early_stop_min_delta:g}"
                    )
                    if early_stop_bad_evals >= args.early_stop_patience:
                        early_stop_triggered = True
                        stop_reason = (
                            f"validation bpb did not improve by >= {args.early_stop_min_delta:g} "
                            f"for {early_stop_bad_evals} eval checks"
                        )
                        print0(f"SFT early stopping triggered at step {step:05d}: {stop_reason}")
            if (
                args.save_best_checkpoint and step > 0
                and math.isfinite(val_bpb)
                and (best_checkpoint_bpb is None or val_bpb < best_checkpoint_bpb)
            ):
                best_checkpoint_bpb = val_bpb
                save_checkpoint(
                    checkpoint_dir,
                    "best",
                    orig_model.state_dict(),
                    checkpoint_optimizer_state(step),
                    build_checkpoint_meta(step, "best"),
                    rank=ddp_rank,
                )
                print0(f"Saved new SFT best checkpoint at step {step:05d} (val bpb {val_bpb:.4f})")
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "total_training_flops": flops_so_far,
                        "total_training_time": total_training_time,
                        "val/bpb": val_bpb,
                        "val/min_bpb": min_val_bpb,
                        "val/best_step": best_step,
                        "early_stop/bad_evals": early_stop_bad_evals,
                    }
                )
            profile.write(
                "eval",
                step=step,
                val_bpb=val_bpb,
                **eval_counts,
                min_val_bpb=min_val_bpb,
                best_step=best_step,
                train_loss_ema=last_train_loss_ema,
                improved=exact_improved,
                meaningful_improved=meaningful_improved,
                early_stop_bad_evals=early_stop_bad_evals,
                early_stop_triggered=early_stop_triggered,
                stop_reason=stop_reason,
            )
            model.train()
            last_step = last_step or early_stop_triggered

        # once in a while: estimate the ChatCORE metric (all ranks participate)
        # use the original uncompiled model because the inputs keep changing shape
        auxiliary_eval_due = (
            not restored_random_state or step != resumed_at_step or meta.get("checkpoint_kind") == "best"
        )
        if auxiliary_eval_due and args.chatcore_every > 0 and (
            last_step or (step > 0 and step % args.chatcore_every == 0)
        ):
            from tasks.sft.chatcore_eval import evaluate_chatcore

            model.eval()
            chatcore_cat, chinese_gate, task_results = evaluate_chatcore(
                orig_model,
                tokenizer,
                batch_size=args.device_batch_size,
                max_cat=args.chatcore_max_cat,
            )
            print0(
                f"Step {step:05d} | ChatCORE_cat: {chatcore_cat:.4f} | "
                f"Chinese gate: {chinese_gate:.4f} (full ChatCORE unavailable)"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "total_training_flops": flops_so_far,
                        "chatcore_cat": chatcore_cat,
                        "chinese_gate_metric": chinese_gate,
                        **{f"chatcore/{task_name}": acc for task_name, acc in task_results.items()},
                    }
                )
            model.train()

        # Periodic full-parameter checkpoints bound deterministic dataloader replay
        # to at most one save interval.
        resumed_without_update = args.resume and step == int(meta["step"])
        periodic_save_due = (
            not last_step and args.save_every > 0 and step > 0 and step % args.save_every == 0
        )
        if (last_step or periodic_save_due) and not resumed_without_update:
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(),
                checkpoint_optimizer_state(step),
                build_checkpoint_meta(step, "final" if last_step else "periodic"),
                rank=ddp_rank,
            )
            if periodic_save_due:
                print0(f"Saved periodic SFT checkpoint at step {step:05d}")
        elif last_step and resumed_without_update:
            print0(
                f"SFT stopping at unchanged resume step {step:05d}; preserving its immutable checkpoint"
            )

        if last_step:
            break

        # -------------------------------------------------------------------------
        # single training step
        # evaluate the gradient
        synchronize()
        t0 = time.time()
        data_wait_time = 0.0
        stop_after_step = False
        loss_nonfinite = torch.zeros((), dtype=torch.bool, device=device)
        local_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_valid_tokens = torch.zeros((), dtype=torch.long, device=device)
        batch_digest = hashlib.sha256() if args.profile_batch_fingerprint else None
        last_consumed_batch_meta = None
        if process_head is not None:
            data_t0 = time.time()
            window = [(x, y, batch_meta, token_weights)]
            window.extend(next(train_loader) for _ in range(grad_accum_steps - 1))
            data_wait_time += time.time() - data_t0
            window_tokens = int(torch.stack([(targets != -1).sum() for _, targets, _, _ in window]).sum())
            if not window_tokens:
                raise RuntimeError("SFT accumulation window contains no supervised assistant tokens")
            process_steps = grad_accum_steps * args.process_steps_per_microbatch
            process_scale = args.process_loss_weight / process_steps
            local_process_loss = torch.zeros((), dtype=torch.float32, device=device)
            process_correct = torch.zeros((), dtype=torch.long, device=device)
            process_positives = 0
            process_input_tokens = 0
        for micro_index in range(grad_accum_steps):
            if process_head is not None:
                x, y, batch_meta, token_weights = window[micro_index]
            if batch_digest is not None:
                for tensor in (x, y) if token_weights is None else (x, y, token_weights):
                    contiguous = tensor.detach().contiguous().cpu()
                    batch_digest.update(str(tuple(contiguous.shape)).encode("ascii"))
                    batch_digest.update(contiguous.numpy().tobytes())
            stop_after_step = stop_after_step or batch_meta["completes_epoch"]
            last_consumed_batch_meta = batch_meta
            current_epoch = max(current_epoch, batch_meta["epoch"])
            loss_options = {
                "loss_impl": args.loss_impl, "loss_chunk_size": args.loss_chunk_size,
                "label_smoothing": args.label_smoothing, "z_loss_coeff": args.z_loss_coeff,
                "token_weights": token_weights,
            }
            if process_head is None:
                loss = model(x, y, loss_reduction="sum", **loss_options)
                backward_loss = loss / local_backward_divisor if scaler is not None else loss
            else:
                prefixes = process_sampler.batch(
                    consumed_micro_batches * args.process_steps_per_microbatch, args.process_steps_per_microbatch,
                )
                loss, process_sum, correct = joint_sft_loss_sums(
                    model, process_head, x, y, prefixes, pad_token_id=pad_token_id,
                    pos_weight=args.process_pos_weight, **loss_options,
                )
                backward_loss = loss / window_tokens + process_scale * process_sum
                local_process_loss += process_sum.detach()
                process_correct += correct.sum()
                process_positives += sum(row.label >= 0.5 for row in prefixes)
                process_input_tokens += sum(len(row.tokens) for row in prefixes)
                if batch_digest is not None:
                    batch_digest.update(json.dumps([(row.tokens, row.label) for row in prefixes]).encode("ascii"))
            local_loss_sum += loss.detach().float()
            local_valid_tokens += (y != -1).sum().detach()
            loss_nonfinite.logical_or_(~torch.isfinite(backward_loss.detach()))
            if scaler is not None:
                scaler.scale(backward_loss).backward()
            else:
                backward_loss.backward()
            consumed_micro_batches += 1
            if process_head is None or micro_index == grad_accum_steps - 1:
                data_t0 = time.time()
                # Prepare the next batch and keep its metadata attached.
                x, y, batch_meta, token_weights = next(train_loader)
                data_wait_time += time.time() - data_t0
        if process_head is not None:
            del window
        if last_consumed_batch_meta is None:
            raise RuntimeError("SFT accumulation window consumed no batches")
        synchronized_progress = float(last_consumed_batch_meta["progress"])
        dataset_epoch_complete = False
        if args.num_iterations > 0:
            # The optimizer schedule is indexed by applied updates. This gives the
            # first fixed-horizon update progress=0 and the last exactly progress=1,
            # independent of gradient-accumulation width.
            synchronized_progress = (
                1.0 if args.num_iterations == 1 else min(step / (args.num_iterations - 1), 1.0)
            )
        else:
            completed_tensor = torch.tensor(int(stop_after_step), dtype=torch.int32, device=device)
            if is_ddp_initialized():
                # Variable-length best-fit packing may cross rank-local shard
                # boundaries on different updates. The endpoint LR is applied only
                # when every rank has consumed its boundary batch.
                dist.all_reduce(completed_tensor, op=dist.ReduceOp.MIN)
            dataset_epoch_complete = bool(completed_tensor.item())
            if is_ddp_initialized():
                consumed_contract = torch.tensor(
                    [
                        float(last_consumed_batch_meta["examples_consumed_before_batch"]),
                        float(last_consumed_batch_meta["epoch_examples_per_rank"]),
                    ],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(consumed_contract, op=dist.ReduceOp.SUM)
                consumed_before = consumed_contract[0].item()
                epoch_examples = consumed_contract[1].item()
            else:
                consumed_before = float(last_consumed_batch_meta["examples_consumed_before_batch"])
                epoch_examples = float(last_consumed_batch_meta["epoch_examples_per_rank"])
            synchronized_progress = dataset_epoch_progress(
                consumed_before,
                epoch_examples,
                completes_epoch=dataset_epoch_complete,
            )
        if args.num_iterations > 0 and is_ddp_initialized():
            progress_tensor = torch.tensor(synchronized_progress, dtype=torch.float64, device=device)
            dist.all_reduce(progress_tensor, op=dist.ReduceOp.MAX)
            synchronized_progress = progress_tensor.item()
        progress = max(progress, synchronized_progress)
        batch_fingerprint = "sha256:" + batch_digest.hexdigest() if batch_digest is not None else None
        train_loss, _, supervised_tokens = reduce_sft_supervised_loss(
            local_loss_sum, local_valid_tokens, distributed=is_ddp_initialized()
        )
        process_batch_metrics = {}
        if process_head is not None:
            process_loss = local_process_loss / process_steps
            token_loss = train_loss
            train_loss = token_loss + args.process_loss_weight * process_loss
            process_batch_metrics = {
                "token_loss": token_loss.item(), "process_loss": process_loss.item(),
                "total_loss": train_loss.item(), "process_steps": process_steps,
                "process_accuracy": process_correct.item() / process_steps,
                "process_positive_steps": process_positives,
                "process_negative_steps": process_steps - process_positives,
                "process_input_tokens": process_input_tokens,
                "process_padded_tokens": process_steps * args.max_seq_len,
            }
        # step the optimizer
        lrm = get_lr_multiplier(
            progress,
            dataset_single_step=(args.num_iterations <= 0 and dataset_epoch_complete and step == 0),
        )
        muon_momentum = get_muon_momentum(step)
        optimizer_group_lrs = apply_lr_multiplier(optimizer.param_groups, lrm)
        for group in optimizer.param_groups:
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum
        if scaler is not None:
            scaler.unscale_(optimizer)
        # Joint SFT already applies the separate CE and BCE divisors in backward.
        if process_head is not None:
            gradient_token_scale = 1 / supervised_tokens
        else:
            gradient_token_scale = scale_gradients_for_token_mean(
                training_parameters, supervised_tokens, world_size=ddp_world_size,
                local_loss_divisor=local_backward_divisor,
            )
        gradients_are_synchronized = sync_replicated_gradients()
        grad_norm = None
        if args.grad_clip_norm > 0:
            grad_norm, bad_grad = clip_grad_norm_and_check_(
                training_parameters, args.grad_clip_norm,
            )
        else:
            bad_grad = nonfinite_grad_flag(training_parameters, device=device)
        found_nonfinite = all_ranks_nonfinite(
            loss_nonfinite | ~torch.isfinite(train_loss) | bad_grad.to(device=device),
            device=device,
            distributed=is_ddp_initialized(),
        )
        if found_nonfinite:
            raise FloatingPointError(f"non-finite SFT loss/gradient synchronized at step {step}")
        step_kwargs = (
            {"gradients_are_synchronized": True}
            if gradients_are_synchronized and args.optimizer_impl == "muon" else {}
        )
        if scaler is not None:
            if is_ddp_initialized():
                for v in scaler._found_inf_per_device(optimizer).values():
                    dist.all_reduce(v, op=dist.ReduceOp.MAX)
            scaler.step(optimizer, **step_kwargs)
            scaler.update()
        else:
            optimizer.step(**step_kwargs)
        model.zero_grad(set_to_none=True)
        if process_head is not None:
            process_head.zero_grad(set_to_none=True)
        synchronize()
        t1 = time.time()
        dt = t1 - t0
        # -------------------------------------------------------------------------

        # State
        step += 1
        flops_after_step = num_flops_per_token * args.total_batch_size * step
        if args.num_iterations <= 0:
            # Reuse the completion decision synchronized before choosing the LR;
            # the final update and the stop/checkpoint boundary must be identical.
            stop_after_step = dataset_epoch_complete
        if stop_after_step:
            # The boundary-crossing batch has now contributed gradients. Stop on
            # the next loop after final validation and checkpointing.
            last_step = True
        completed_source_counts = last_consumed_batch_meta.get("source_counts")
        completed_cot_counts = last_consumed_batch_meta.get("cot_counts")

        # logging
        train_loss_f = train_loss.item()
        smooth_train_loss = (
            ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        )  # EMA the training loss
        debiased_smooth_loss = smooth_train_loss / (
            1 - ema_beta**step
        )  # step is the number of completed updates
        last_train_loss_ema = debiased_smooth_loss
        pct_done = 100 * progress
        tok_per_sec = int(args.total_batch_size / dt)
        if step > 10:
            total_training_time += dt  # only count the time after the first 10 steps
        print0(
            f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | data: {data_wait_time * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | supervised tok/sec: {supervised_tokens / dt:,.0f} | epoch: {current_epoch} | total time: {total_training_time / 60:.2f}m"
        )
        if profile.should_log(step, args.profile_every, last_step=last_step):
            profile.write(
                "train_step",
                step=step,
                progress=progress,
                loss=debiased_smooth_loss,
                raw_loss=train_loss_f,
                **process_batch_metrics,
                supervised_tokens=supervised_tokens,
                supervised_tokens_per_sec=supervised_tokens / dt,
                gradient_token_scale=gradient_token_scale,
                preclip_grad_norm=None if grad_norm is None else grad_norm.item(),
                batch_fingerprint=batch_fingerprint,
                lrm=lrm,
                optimizer_group_lrs=optimizer_group_lrs,
                dt_sec=dt,
                data_wait_sec=data_wait_time,
                tok_per_sec=tok_per_sec,
                total_training_time_sec=total_training_time,
                total_training_flops=flops_after_step,
                epoch=current_epoch,
                val_bpb=val_bpb,
                min_val_bpb=min_val_bpb,
                best_step=best_step,
                train_loss_ema=last_train_loss_ema,
                early_stop_bad_evals=early_stop_bad_evals,
                early_stop_triggered=early_stop_triggered,
            )
        if step % 10 == 0:
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "total_training_flops": flops_after_step,
                        "total_training_time": total_training_time,
                        "train/loss": debiased_smooth_loss,
                        "train/lrm": lrm,
                        "train/dt": dt,
                        "train/tok_per_sec": tok_per_sec,
                        "train/epoch": current_epoch,
                        "val/min_bpb": min_val_bpb if val_bpb is not None else None,
                        "val/best_step": best_step,
                        "early_stop/bad_evals": early_stop_bad_evals,
                    }
                )

        # Freeze the long-lived setup graph while keeping cyclic GC available for
        # objects created later in this process.
        if step == 1:
            gc.collect()  # manually collect a lot of garbage from setup
            gc.freeze()  # freeze all currently surviving objects and exclude them from GC
        elif step % 5000 == 0:  # every 5000 steps...
            gc.collect()  # manually collect, just to be safe for very long runs

    if completed_source_counts is not None:
        if is_ddp_initialized():
            totals = torch.tensor(completed_source_counts, dtype=torch.int64, device=device)
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            completed_source_counts = totals.tolist()
            totals = torch.tensor(completed_cot_counts, dtype=torch.int64, device=device)
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            completed_cot_counts = totals.tolist()
        profile_final_metrics["data_source_mix"] = summarize_sft_source_counts(
            training_sources, completed_source_counts,
        )
        if any(counts[0] for counts in completed_cot_counts):
            profile_final_metrics["cot_mix"] = [
                {"cot_prompt_mode": prompt, "cot_output_format": output, "consumed_records": consumed,
                 "context_tokens": context, "supervised_tokens": supervised}
                for (prompt, output), (consumed, context, supervised) in zip(
                    COT_VARIANTS, completed_cot_counts, strict=True,
                )
            ]
    if process_contract is not None:
        profile_final_metrics.update(
            process_supervision=process_contract,
            process_train_audit=process_train.audit,
            process_val_audit=process_val.audit,
            process_labeled_steps_consumed=consumed_micro_batches * args.process_steps_per_microbatch,
        )

    # print a few more stats
    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
    print0(f"Total training time: {total_training_time / 60:.2f}m")
    print0(f"Minimum validation bpb: {min_val_bpb:.4f}")
    profile_final_metrics.update(
        phase="chat_sft",
        final_step=step,
        total_training_time_sec=total_training_time,
        min_val_bpb=min_val_bpb,
        best_step=best_step,
        train_loss_ema=last_train_loss_ema,
        early_stop_triggered=early_stop_triggered,
        stop_reason=stop_reason,
        peak_memory_bytes=get_max_memory(),
    )

if __name__ == "__main__":
    with ExitStack() as resources:
        main(resources)
