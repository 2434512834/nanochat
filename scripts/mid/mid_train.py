"""
Continue pretraining a base model on additional text data.

MID is the optional bridge between base pretraining and SFT:

    base_train -> mid_train -> chat_sft --model-source mid

It uses the same parquet pretraining dataloader as base_train, but initializes
from an existing base or mid checkpoint and writes to mid_checkpoints/.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from typing import Any

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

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
from nanochat.runtime.checkpoint_metadata import serialize_gpt_config
from nanochat.runtime.training_random_state import (
    TRAINING_RANDOM_STATE_KEY,
    capture_training_random_state,
    restore_training_random_state,
)
from nanochat.common import (
    COMPUTE_DTYPE,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    is_ddp_initialized,
    print0,
)
from nanochat.data_quality.data_integrity import (
    pin_audited_raw_parquet_files,
    resolved_parquet_file_set,
)
from nanochat.data_loaders.base_data_mix import load_base_data_mix, summarize_packed_targets
from nanochat.data_loaders.dataloader import (
    maybe_async_prefetch,
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.data_loaders.dataloader_checkpoint import (
    build_ranked_dataloader_state,
    select_ranked_dataloader_state,
)
from nanochat.fingerprints import (
    content_file_entries,
    content_file_set_fingerprint_from_entries,
)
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
from nanochat.post_training.rl_objective import scale_gradients_for_token_mean
from nanochat.runtime.paths import get_base_dir
from nanochat.runtime.schedules import (
    FRACTIONAL_LR_SCHEDULE_SCHEMA,
    eval_steps_for_token_budget,
    fractional_warmup_warmdown_multiplier,
)
from nanochat.runtime.training_contract import build_training_contract, validate_training_contract
from nanochat.runtime.training_profile import JsonlProfileWriter, resolve_profile_path
from nanochat.runtime.training_runtime import (
    GRADIENT_SYNC_MODES,
    average_gradients,
    clip_grad_norm_and_check_,
    nonfinite_grad_flag,
    reduce_supervised_token_loss,
    require_mapping,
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
from tasks.p0_contract import load_verified_data_audit_snapshot

MID_LOSS_REDUCTION = "global_valid_token_mean"


def public_args_dict(args):
    return {key: value for key, value in vars(args).items() if not key.startswith("_")}


def parse_args(resources):
    parser = argparse.ArgumentParser(description="MID continued pretraining")
    parser.add_argument(
        "--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb)"
    )
    parser.add_argument(
        "--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)"
    )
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
        default=False,
        help="compile the model with torch.compile; CUDA hardware presets default to compile unless --no-compile is provided",
    )
    parser.add_argument(
        "--compile-mode",
        choices=COMPILE_MODES,
        default="default",
        help="torch.compile runtime mode",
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
    parser.add_argument(
        "--source",
        type=str,
        default="base",
        choices=["base", "mid"],
        help="checkpoint family to initialize from",
    )
    parser.add_argument("--model-tag", type=str, default=None, help="source checkpoint tag to load")
    parser.add_argument(
        "--model-step",
        type=parse_checkpoint_step,
        default=None,
        help="checkpoint step to load (or 'best')",
    )
    parser.add_argument(
        "--output-model-tag",
        type=str,
        default=None,
        help="output MID tag; base-to-MID reuses the source tag, same-family new runs derive a distinct continuation tag, and resume must match the source tag",
    )
    parser.add_argument(
        "--load-optimizer",
        type=int,
        default=1,
        help="warm-start optimizer from source checkpoint (0=no, 1=yes)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume loop/optimizer/dataloader state from --source=mid checkpoint",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="raw-text parquet directory for MID train/val",
    )
    audit_group = parser.add_mutually_exclusive_group(required=True)
    audit_group.add_argument("--data-audit-report", help="P0 audit of the MID raw-text Parquet corpus")
    audit_group.add_argument(
        "--allow-unaudited-data", action="store_true", help="skip the content audit for a diagnostic run",
    )
    parser.add_argument("--num-iterations", type=int, default=1000)
    parser.add_argument(
        "--max-seq-len", type=int, default=None, help="default: inherit from source checkpoint"
    )
    parser.add_argument(
        "--device-batch-size",
        type=int,
        default=None,
        help="default: inherit from source checkpoint",
    )
    parser.add_argument(
        "--total-batch-size", type=int, default=None, help="default: inherit from source checkpoint"
    )
    parser.add_argument(
        "--embedding-lr", type=float, default=None, help="default: inherit from source checkpoint"
    )
    parser.add_argument(
        "--unembedding-lr", type=float, default=None, help="default: inherit from source checkpoint"
    )
    parser.add_argument(
        "--matrix-lr", type=float, default=None, help="default: inherit from source checkpoint"
    )
    parser.add_argument(
        "--optimizer-impl",
        choices=["muon", "adamw"],
        default=None,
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
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--init-lr-frac",
        type=float,
        default=0.2,
        help="initial LR as a fraction of base LR during warmup",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05,
        help="fraction of updates that linearly warm from --init-lr-frac to base LR",
    )
    parser.add_argument("--warmdown-ratio", type=float, default=0.5)
    parser.add_argument(
        "--final-lr-frac", type=float, default=0.05, help="final LR as a fraction of base LR"
    )
    parser.add_argument("--grad-clip-norm", type=float, default=0.0)
    parser.add_argument(
        "--activation-checkpointing",
        action="store_true",
        help="checkpoint each Transformer block during training to reduce activation memory",
    )
    parser.add_argument(
        "--loss-impl",
        type=str,
        default="full",
        choices=["full", "chunked", "chunked_global"],
        help="cross-entropy implementation; chunked checkpoint-recomputes bounded LM-head+CE chunks",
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
        "--z-loss-coeff",
        type=float,
        default=0.0,
        help="coefficient for logit z-loss regularization; 0 disables",
    )
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument(
        "--eval-tokens", type=int, default=524288, help="tokens per recurring validation pass"
    )
    parser.add_argument(
        "--save-every", type=int, default=-1, help="save every N steps (-1 = only at end)"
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
        "--profile-jsonl",
        type=str,
        default="",
        help="write JSONL training profile; 'auto' writes under NANOCHAT_BASE_DIR/profiles",
    )
    parser.add_argument("--profile-every", type=int, default=10)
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
        "--memory-preflight-gib",
        type=float,
        default=None,
        help="per-rank memory budget; omitted auto-detects 95%% of CUDA memory, 0 only reports",
    )
    parser.add_argument("--memory-activation-multiplier", type=float, default=12.0)
    parser.add_argument("--memory-runtime-overhead-gib", type=float, default=1.0)
    parser.add_argument(
        "--data-mix-config",
        help="weighted training shard manifest for domain adaptation or corpus replay",
    )
    args = parser.parse_args()
    if args.data_mix_config and (not args.data_audit_report or args.allow_unaudited_data):
        parser.error("--data-mix-config requires an authenticated --data-audit-report")
    if not args.data_dir:
        parser.error("--data-dir must be non-empty")
    cli_flags = {token.split("=", 1)[0] for token in sys.argv[1:] if token.startswith("--")}
    provisional_device_type = (
        autodetect_device_type() if args.device_type == "" else args.device_type
    )
    configure_training_attention(args, parser, device_type=provisional_device_type, resources=resources)
    args._hardware_defaults = apply_post_training_hardware_defaults(
        args,
        cli_flags=cli_flags,
        device_type=provisional_device_type,
        supports_async_dataloader=True,
    )
    args._cli_flags = cli_flags
    args._device_type = provisional_device_type
    if args.num_iterations <= 0:
        parser.error("--num-iterations must be positive")
    if args.load_optimizer not in (0, 1):
        parser.error("--load-optimizer must be 0 or 1")
    if args.resume and (args.source != "mid" or not args.load_optimizer):
        parser.error("--resume requires --source=mid and --load-optimizer=1")
    if not math.isfinite(args.init_lr_frac) or not 0.0 < args.init_lr_frac <= 1.0:
        parser.error("--init-lr-frac must be finite and in (0, 1]")
    try:
        validate_fractional_lr_schedule(
            args.warmup_ratio,
            args.warmdown_ratio,
            args.final_lr_frac,
        )
        require_positive_int(args.dataloader_prefetch, "--dataloader-prefetch")
        require_positive_int(args.loss_chunk_size, "--loss-chunk-size")
        validate_loss_regularization(args.label_smoothing, args.z_loss_coeff)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_early_stop(
            args.early_stop_patience,
            args.early_stop_min_delta,
            available=args.eval_every > 0,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.eval_tokens <= 0:
        parser.error("--eval-tokens must be positive")
    if args.adamw_lr is not None and (not math.isfinite(args.adamw_lr) or args.adamw_lr <= 0):
        parser.error("--adamw-lr must be positive and finite")
    if args.optimizer_impl == "muon" and args.adamw_lr is not None:
        parser.error("--adamw-lr is only valid with --optimizer-impl=adamw")
    if args.optimizer_impl == "muon" and args.adamw_fused not in {None, "off"}:
        parser.error("--adamw-fused is only valid with --optimizer-impl=adamw")
    try:
        validate_memory_preflight(
            args.memory_preflight_gib,
            args.memory_activation_multiplier,
            args.memory_runtime_overhead_gib,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return args


def build_mid_raw_data_freeze(data_dir):
    """Create the authenticated raw-data snapshot used by MID loaders."""
    parquet_paths = resolved_parquet_file_set(data_dir)
    entries = content_file_entries(parquet_paths, root=data_dir)
    fingerprint = content_file_set_fingerprint_from_entries(entries)
    freeze = pin_audited_raw_parquet_files(data_dir, entries, fingerprint)
    return fingerprint, freeze


def verify_mid_data(data_dir, report_path):
    if report_path is None:
        fingerprint, freeze = build_mid_raw_data_freeze(data_dir)
        return fingerprint, freeze, None
    report, report_identity = load_verified_data_audit_snapshot(report_path, require_p0=True)
    if os.path.realpath(report["data_dir"]) != data_dir:
        raise ValueError("--data-audit-report covers a different MID corpus directory")
    fingerprint = report["data_fingerprint"]
    freeze = pin_audited_raw_parquet_files(data_dir, report["data_fingerprint_files"], fingerprint)
    evidence = {
        "report_identity": report_identity,
        "report_fingerprint": report["report_fingerprint"],
        "tokenizer_fingerprint": report["tokenizer_fingerprint"],
    }
    return fingerprint, freeze, evidence


def _run_training(resources):
    args = parse_args(resources)
    hardware_defaults = args._hardware_defaults
    cli_flags = args._cli_flags
    device_type = args._device_type
    user_config = public_args_dict(args)

    _ddp, ddp_rank, _ddp_local_rank, ddp_world_size, device = compute_init(
        device_type, seed=args.seed
    )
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
    if COMPUTE_DTYPE == torch.float16 and device_type != "cuda":
        raise SystemExit("float16 MID training requires CUDA; use float32 on CPU/MPS")

    def synchronize_gradients_for_clipping():
        """Average gradients before global-norm clipping on replicated ranks."""
        return average_gradients(
            model.parameters(),
            world_size=ddp_world_size,
            enabled=is_ddp_initialized(),
            strategy=args.gradient_sync,
            bucket_size_mb=args.gradient_sync_bucket_mb,
        )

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
    resolved_data_dir = os.path.realpath(args.data_dir)
    data_identity_payload: list[dict[str, Any] | None] = [None]
    if master_process:
        try:
            data_fingerprint, raw_data_freeze, audit_evidence = verify_mid_data(
                resolved_data_dir, args.data_audit_report,
            )
            data_mix = None
            if args.data_mix_config:
                data_mix = load_base_data_mix(
                    args.data_mix_config,
                    data_root=resolved_data_dir,
                    allowed_train_paths=raw_data_freeze["split_paths"]["train"],
                )
            data_identity_payload[0] = {
                "ok": True,
                "fingerprint": data_fingerprint,
                "freeze": raw_data_freeze,
                "audit": audit_evidence,
                "mix": data_mix,
            }
        except Exception as exc:
            data_identity_payload[0] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    if is_ddp_initialized():
        dist.broadcast_object_list(data_identity_payload, src=0)
    data_identity_result = data_identity_payload[0]
    if not isinstance(data_identity_result, dict):
        raise RuntimeError("MID data admission returned no result")
    if data_identity_result.get("ok") is not True:
        raise RuntimeError(
            "MID data admission failed: "
            + str(data_identity_result.get("error", "unknown error"))
        )
    data_fingerprint = data_identity_result.get("fingerprint")
    if not isinstance(data_fingerprint, str):
        raise RuntimeError("MID raw Parquet fingerprint result is invalid")
    raw_data_freeze = data_identity_result.get("freeze")
    if not isinstance(raw_data_freeze, dict):
        raise RuntimeError("MID raw Parquet freeze result is invalid")
    audit_evidence = data_identity_result["audit"]
    data_mix = data_identity_result["mix"]
    train_parquet_paths = raw_data_freeze["split_paths"]["train"]
    train_path_weights = (1,) * len(train_parquet_paths)
    train_shard_components = None
    mix_metadata = {}
    if data_mix is not None:
        train_parquet_paths = data_mix["train_paths"]
        train_path_weights = data_mix["train_path_weights"]
        train_shard_components = {
            os.path.realpath(os.path.join(resolved_data_dir, shard)): component["name"]
            for component in data_mix["config"]["components"]
            for shard in component["train_shards"]
        }
        mix_metadata = {
            "data_mix_fingerprint": data_mix["fingerprint"],
            "data_mix_weight_semantics": data_mix["weight_semantics"],
            "data_mix_config": data_mix["config"],
        }
        user_config.update(mix_metadata)
    user_config.update(
        {
            "data_audit": audit_evidence,
            "data_dir_resolved": resolved_data_dir,
            "data_fingerprint": data_fingerprint,
        }
    )
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
    gpu_device_index = None
    if device_type == "cuda":
        gpu_device_index = device.index if device.index is not None else torch.cuda.current_device()
    if gpu_device_index is not None:
        print0(f"GPU: {torch.cuda.get_device_name(gpu_device_index)}")
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE}")

    model, tokenizer, meta = load_model(
        args.source,
        device,
        phase="train",
        model_tag=args.model_tag,
        step=args.model_step,
    )
    training_attention_backend, attention_backend_reason = validate_training_attention(
        args.attention_backend, model_config=model.config, device=device, dtype=COMPUTE_DTYPE
    )
    print0(f"Attention backend: {training_attention_backend} ({attention_backend_reason})")
    if audit_evidence is not None:
        mismatch = meta[TOKENIZER_FINGERPRINT_KEY] != audit_evidence["tokenizer_fingerprint"]
        if is_ddp_initialized():
            mismatch_count = torch.tensor(int(mismatch), device=device)
            dist.all_reduce(mismatch_count, op=dist.ReduceOp.MAX)
            mismatch = bool(mismatch_count.item())
        if mismatch:
            raise ValueError("--data-audit-report tokenizer fingerprint does not match the MID tokenizer")
    parent_checkpoint = dict(meta[RESOLVED_CHECKPOINT_KEY])
    source_model_tag = parent_checkpoint["model_tag"]
    output_dirname = resolve_training_output_model_tag(
        output_family="mid",
        source_family=args.source,
        source_model_tag=source_model_tag,
        requested_output_model_tag=args.output_model_tag,
        resume=args.resume,
    )
    base_dir = get_base_dir()
    checkpoint_dir = checkpoint_family_directory(
        "mid",
        output_dirname,
        base_dir=base_dir,
    )
    preflight_training_checkpoint_dir(checkpoint_dir, resume=args.resume)
    if args.resume:
        require_latest_resume_checkpoint(checkpoint_dir, parent_checkpoint["step"])
    args.output_model_tag = output_dirname
    user_config["output_model_tag"] = output_dirname
    source_context_length = model.config.sequence_len
    source_config = meta.get("model_config", {})
    saved_user_config = meta.get("user_config", {})
    if args.resume and not isinstance(saved_user_config, dict):
        raise ValueError("MID resume checkpoint has no valid user_config")
    if args.resume and saved_user_config.get("seed", 42) != args.seed:
        raise ValueError("MID resume requires the checkpoint seed")
    if args.resume and meta.get("training_loss_reduction") != MID_LOSS_REDUCTION:
        raise ValueError(
            "MID resume training_loss_reduction must match the runtime objective: "
            f"checkpoint={meta.get('training_loss_reduction')!r}, runtime={MID_LOSS_REDUCTION!r}; "
            "use this checkpoint as a model-only parent for a new MID run"
        )
    if args.resume and meta.get("compute_dtype") != str(COMPUTE_DTYPE):
        raise ValueError(
            "MID state/cursor resume requires the same recorded compute dtype: "
            f"checkpoint={meta.get('compute_dtype')!r}, runtime={str(COMPUTE_DTYPE)!r}"
        )
    if args.resume and meta.get("data_fingerprint") != data_fingerprint:
        raise ValueError(
            "Cannot resume MID with different raw Parquet content: "
            f"checkpoint={meta.get('data_fingerprint')!r}, runtime={data_fingerprint!r}"
        )
    source_user_config = saved_user_config if isinstance(saved_user_config, dict) else {}
    requested_optimizer_impl = args.optimizer_impl
    optimizer_selection = resolve_optimizer_selection(
        optimizer_impl=args.optimizer_impl,
        adamw_lr=args.adamw_lr,
        adamw_fused=args.adamw_fused,
        source_user_config=source_user_config,
        stage="MID",
    )
    args.optimizer_impl = optimizer_selection["optimizer_impl"]
    args.adamw_lr = optimizer_selection["adamw_lr"]
    args.adamw_fused = optimizer_selection["adamw_fused"]
    if args.resume:
        inherit_adamw_decay_overrides(args, source_user_config)
    apply_post_training_optimizer_defaults(
        args,
        hardware_defaults,
        cli_flags=cli_flags,
        device_type=device_type,
    )
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    if requested_optimizer_impl is None:
        print0(f"Inherited optimizer_impl={args.optimizer_impl} from {args.source} checkpoint")
    else:
        print0(f"Using optimizer_impl={args.optimizer_impl}")
    for name, fallback, source, source_key in [
        ("max_seq_len", 2048, source_config, "sequence_len"),
        ("device_batch_size", 32, meta, None),
        ("total_batch_size", 524288, meta, None),
        ("embedding_lr", 0.3, source_user_config, None),
        ("unembedding_lr", 0.008, source_user_config, None),
        ("matrix_lr", 0.02, source_user_config, None),
    ]:
        current = getattr(args, name)
        inherited = source.get(source_key or name)
        if current is None:
            setattr(args, name, inherited if inherited is not None else fallback)
            print0(f"Inherited {name}={getattr(args, name)} from {args.source} checkpoint")
        else:
            print0(f"Using {name}={current}")

    for name in ("max_seq_len", "device_batch_size", "total_batch_size"):
        require_positive_int(getattr(args, name), f"resolved {name}")
    validate_learning_rates(
        tuple(
            (f"resolved {name}", getattr(args, name))
            for name in ("embedding_lr", "unembedding_lr", "matrix_lr")
        ),
        subject="MID",
    )
    validate_finite_nonnegative_fields(
        (
            ("--weight-decay", args.weight_decay),
            ("--grad-clip-norm", args.grad_clip_norm),
        )
    )

    if args.max_seq_len != model.config.sequence_len:
        print0(f"Migrating context length from {model.config.sequence_len} to {args.max_seq_len}")
        model.set_context_length(args.max_seq_len)
    memory_preflight_report = estimate_training_memory(
        model.config,
        device_batch_size=args.device_batch_size,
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
            "muon_zero2" if args.optimizer_impl == "muon" and ddp_world_size > 1 else "replicated"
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
    if args.loss_impl in {"chunked", "chunked_global"}:
        print0(
            "Checkpoint-recomputed chunked cross entropy: enabled with "
            f"{args.loss_chunk_size} token rows/chunk (not a Triton fused kernel)"
        )
    user_config.update(public_args_dict(args))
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

    tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    if args.total_batch_size % world_tokens_per_fwdbwd != 0:
        raise ValueError(
            f"total_batch_size ({args.total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}"
        )
    grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd
    nominal_local_tokens = tokens_per_fwdbwd * grad_accum_steps
    print0(
        f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}"
    )
    print0(
        f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}"
    )

    _mid_mutable_resume_fields = {
        "run",
        "device_type",
        "source",
        "model_tag",
        "model_step",
        "output_model_tag",
        "data_dir",
        "save_every",
        "save_best_checkpoint",
        "profile_jsonl",
        "profile_every",
        "profile_batch_fingerprint",
        "memory_preflight_gib",
        "memory_activation_multiplier",
        "memory_runtime_overhead_gib",
        "resume",
    }
    mid_training_contract = build_training_contract(
        "mid_train",
        {
            key: value for key, value in public_args_dict(args).items()
            if key not in {"data_audit_report", "allow_unaudited_data", "data_mix_config", "attention_backend"}
        },
        runtime={
            "compute_dtype": str(COMPUTE_DTYPE),
            "device_type": device_type,
            "world_size": ddp_world_size,
            "grad_accum_steps": grad_accum_steps,
            "data_fingerprint": data_fingerprint,
            **mix_metadata,
            "tokenizer_fingerprint": meta[TOKENIZER_FINGERPRINT_KEY],
            "sequence_len": model.config.sequence_len,
            "counter_schema": "nanochat.mid_training_counters.v1",
            "lr_schedule_schema": FRACTIONAL_LR_SCHEDULE_SCHEMA,
            "attention_backend": training_attention_backend,
        },
        mutable_fields=_mid_mutable_resume_fields,
    )
    if args.resume:
        # A fresh MID run may initialize its own optimizer. State/cursor resume
        # must load that saved optimizer regardless of how it was initialized.
        validate_training_contract(
            meta.get("training_contract"),
            mid_training_contract,
            ignored_paths=("configuration.load_optimizer",),
        )

    adamw_group_decay = adamw_decay_overrides(args)
    if args.optimizer_impl == "adamw":
        optimizer = build_adamw_optimizer(
            model,
            lr=args.adamw_lr,
            group_weight_decay=adamw_group_decay,
            weight_decay=args.weight_decay,
            fused=args.adamw_fused,
        )
    else:
        optimizer = build_muon_optimizer(
            model,
            unembedding_lr=args.unembedding_lr,
            embedding_lr=args.embedding_lr,
            matrix_lr=args.matrix_lr,
            matrix_weight_decay=args.weight_decay,
            non_matrix_weight_decay=args.weight_decay,
            compile_optimizer=args.compile,
        )
    fresh_base_lrs = [float(group["initial_lr"]) for group in optimizer.param_groups]
    optimizer_restored = False
    if args.load_optimizer:
        optimizer_data = load_optimizer_state(
            args.source,
            device,
            rank=ddp_rank,
            model_tag=source_model_tag,
            step=parent_checkpoint["step"],
            resolved_best_version=meta.get(RESOLVED_BEST_VERSION_KEY),
            require_contract=args.resume,
            expected_checkpoint_sha256=meta.get(CHECKPOINT_SHA256_KEY),
        )
        if optimizer_data is not None:
            fresh_group_options = capture_optimizer_group_options(optimizer)
            if restore_optimizer_state(optimizer, optimizer_data):
                optimizer_restored = True
                if not args.resume:
                    restore_optimizer_group_options(optimizer, fresh_group_options)
                print0(f"Loaded optimizer state from {args.source} checkpoint")
        else:
            print0("WARNING: optimizer checkpoint not found; starting MID with fresh optimizer")
    if args.resume and not optimizer_restored:
        raise ValueError("MID resume requires a compatible optimizer state")
    if args.resume:
        if len(optimizer.param_groups) != len(fresh_base_lrs):
            raise ValueError("MID optimizer parameter-group count changed during resume")
        for group, base_lr in zip(optimizer.param_groups, fresh_base_lrs, strict=False):
            if group.get("initial_lr") != base_lr:
                raise ValueError(
                    "exact MID resume optimizer LR anchor is incompatible with "
                    f"{FRACTIONAL_LR_SCHEDULE_SCHEMA}; start a new lineage"
                )

    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
    token_bytes = get_token_bytes_for_tokenizer(tokenizer, device=device)

    dataloader_resume_state = (
        None
        if not args.resume
        else select_ranked_dataloader_state(
            meta,
            rank=ddp_rank,
            world_size=ddp_world_size,
        )
    )
    if args.resume:
        if dataloader_resume_state.get("batch_size") != args.device_batch_size:
            raise ValueError("MID resume dataloader batch_size differs from runtime")
        if dataloader_resume_state.get("sequence_len") != args.max_seq_len:
            raise ValueError("MID resume dataloader sequence_len differs from runtime")
        resume_contract = dataloader_resume_state["resume_contract"]
        if (
            not isinstance(resume_contract.get("parquet_paths"), (list, tuple))
            or not resume_contract["parquet_paths"]
            or not isinstance(
                resume_contract.get("parquet_path_weights"),
                (list, tuple),
            )
            or len(resume_contract["parquet_paths"]) != len(resume_contract["parquet_path_weights"])
        ):
            raise ValueError(
                "MID resume checkpoint lacks explicit parquet paths/weights; "
                "start a new training lineage"
            )

        step = require_resume_integer(meta.get("step"), "MID resume metadata step", minimum=1)
        if (
            require_resume_integer(
                meta.get("completed_updates"),
                "MID resume completed_updates",
                minimum=1,
            )
            != step
        ):
            raise ValueError("MID resume completed_updates differs from metadata step")
        if (
            require_resume_integer(
                parent_checkpoint.get("step"),
                "MID resolved checkpoint step",
                minimum=1,
            )
            != step
        ):
            raise ValueError("MID resolved checkpoint step differs from metadata step")
        loop_state = require_mapping(meta.get("loop_state"), "MID resume loop_state")
        if (
            require_resume_integer(
                loop_state.get("completed_updates"),
                "MID resume loop_state.completed_updates",
                minimum=1,
            )
            != step
        ):
            raise ValueError("MID resume loop_state.completed_updates differs from metadata step")
        expected_yield_index = step * grad_accum_steps
        saved_yield_index = require_resume_integer(
            dataloader_resume_state.get("yield_index"),
            "MID resume dataloader_state_dict.yield_index",
        )
        if saved_yield_index != expected_yield_index:
            raise ValueError(
                "MID resume dataloader cursor differs from completed optimizer updates: "
                f"yield_index={saved_yield_index}, expected={expected_yield_index}"
            )
        saved_trained_tokens = require_resume_integer(
            dataloader_resume_state.get("trained_tokens"),
            "MID resume dataloader_state_dict.trained_tokens",
        )
        expected_local_trained_tokens = (
            expected_yield_index * args.device_batch_size * args.max_seq_len
        )
        if saved_trained_tokens != expected_local_trained_tokens:
            raise ValueError("MID resume dataloader trained_tokens differs from its exact cursor")
        total_training_tokens_seen = require_resume_integer(
            loop_state.get("total_training_tokens_seen"),
            "MID resume loop_state.total_training_tokens_seen",
        )
        if total_training_tokens_seen != step * args.total_batch_size:
            raise ValueError(
                "MID resume total_training_tokens_seen differs from completed optimizer updates"
            )
        if total_training_tokens_seen != saved_trained_tokens * ddp_world_size:
            raise ValueError("MID resume loop and dataloader token counters disagree")
        if step >= args.num_iterations:
            raise ValueError("MID resume checkpoint already reached --num-iterations")

        saved_min = optional_resume_float(
            loop_state.get("min_val_bpb"),
            "MID resume loop_state.min_val_bpb",
            minimum=0.0,
        )
        min_val_bpb = float("inf") if saved_min is None else saved_min
        val_bpb = optional_resume_float(meta.get("val_bpb"), "MID resume val_bpb", minimum=0.0)
        best_step = loop_state.get("best_step")
        if best_step is not None:
            best_step = require_resume_integer(best_step, "MID resume loop_state.best_step")
            if best_step > step:
                raise ValueError("MID resume best_step exceeds completed updates")
        if (saved_min is None) != (best_step is None):
            raise ValueError(
                "MID resume min_val_bpb and best_step must both be null or both be set"
            )
        if val_bpb is not None and saved_min is None:
            raise ValueError("MID resume has val_bpb without a best-validation state")
        if meta.get("min_val_bpb") != saved_min or meta.get("best_step") != best_step:
            raise ValueError("MID resume best-validation fields disagree with loop_state")
        early_stop_bad_evals = require_resume_integer(
            loop_state.get("early_stop_bad_evals"),
            "MID resume loop_state.early_stop_bad_evals",
        )
        early_stop_triggered = loop_state.get("early_stop_triggered")
        if not isinstance(early_stop_triggered, bool):
            raise ValueError("MID resume loop_state.early_stop_triggered must be bool")
        stop_reason = loop_state.get("stop_reason")
        if stop_reason is not None and (
            not isinstance(stop_reason, str) or not stop_reason.strip()
        ):
            raise ValueError("MID resume stop_reason must be a non-empty string or null")
        if not early_stop_triggered and stop_reason is not None:
            raise ValueError("MID resume has a stop_reason without an early-stop trigger")
        early_stop_state = meta.get("early_stop")
        if not isinstance(early_stop_state, dict):
            raise ValueError("MID resume checkpoint has no valid early_stop state")
        if (
            early_stop_state.get("bad_evals") != early_stop_bad_evals
            or early_stop_state.get("triggered") != early_stop_triggered
            or early_stop_state.get("stop_reason") != stop_reason
        ):
            raise ValueError("MID resume early-stop fields disagree with loop_state")
        if early_stop_state.get("enabled") != (args.early_stop_patience >= 0):
            raise ValueError("MID resume early_stop.enabled differs from runtime")
        if early_stop_state.get("patience") != args.early_stop_patience:
            raise ValueError("MID resume early_stop.patience differs from runtime")
        if early_stop_state.get("min_delta") != args.early_stop_min_delta:
            raise ValueError("MID resume early_stop.min_delta differs from runtime")
        if early_stop_triggered:
            raise ValueError(
                "Cannot resume a MID checkpoint that already terminated via early stopping; "
                "start a new lineage explicitly if further training is intended"
            )
        smooth_train_loss = optional_resume_float(
            loop_state.get("smooth_train_loss"),
            "MID resume loop_state.smooth_train_loss",
            minimum=0.0,
        )
        if smooth_train_loss is None:
            raise ValueError("MID resume loop_state.smooth_train_loss must be set")
        last_train_loss_ema = optional_resume_float(
            loop_state.get("last_train_loss_ema"),
            "MID resume loop_state.last_train_loss_ema",
            minimum=0.0,
        )
        if meta.get("train_loss_ema") != last_train_loss_ema:
            raise ValueError("MID resume train_loss_ema disagrees with loop_state")
        total_training_time = optional_resume_float(
            loop_state.get("total_training_time"),
            "MID resume loop_state.total_training_time",
            minimum=0.0,
        )
        if total_training_time is None:
            raise ValueError("MID resume loop_state.total_training_time must be set")
    else:
        min_val_bpb = float("inf")
        val_bpb = None
        best_step = None
        early_stop_bad_evals = 0
        early_stop_triggered = False
        stop_reason = None
        smooth_train_loss = 0.0
        last_train_loss_ema = None
        total_training_time = 0.0
        total_training_tokens_seen = 0
        step = 0

    train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer,
        args.device_batch_size,
        args.max_seq_len,
        split="train",
        device=device,
        data_dir=resolved_data_dir,
        parquet_paths=train_parquet_paths,
        parquet_path_weights=train_path_weights,
        parquet_components=train_shard_components,
        file_contracts=raw_data_freeze["file_contracts"],
        directory_contract=raw_data_freeze["directory_contract"],
        resume_state_dict=dataloader_resume_state,
        data_order_seed=args.seed,
    )
    train_loader = maybe_async_prefetch(
        train_loader,
        enabled=args.async_dataloader,
        max_prefetch=args.dataloader_prefetch,
        name="mid_train_prefetch",
    )
    if args.async_dataloader:
        print0(f"Async dataloader enabled: prefetch={args.dataloader_prefetch}")

    def build_val_loader():
        return tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer,
            args.device_batch_size,
            args.max_seq_len,
            split="val",
            device=device,
            data_dir=resolved_data_dir,
            parquet_paths=raw_data_freeze["split_paths"]["val"],
            parquet_path_weights=((1,) * len(raw_data_freeze["split_paths"]["val"])),
            file_contracts=raw_data_freeze["file_contracts"],
            directory_contract=raw_data_freeze["directory_contract"],
            data_order_seed=args.seed,
        )

    x, y, dataloader_pending_state_dict = next(train_loader)
    dataloader_state_dict = dataloader_resume_state

    def lr_multiplier(step):
        progress = 1.0 if args.num_iterations == 1 else min(step / (args.num_iterations - 1), 1.0)
        return fractional_warmup_warmdown_multiplier(
            progress,
            init_fraction=args.init_lr_frac,
            warmup_fraction=args.warmup_ratio,
            warmdown_fraction=args.warmdown_ratio,
            final_fraction=args.final_lr_frac,
            single_step=args.num_iterations == 1,
        )

    def build_checkpoint_meta(checkpoint_step, checkpoint_kind):
        checkpoint_min_val_bpb = min_val_bpb if math.isfinite(min_val_bpb) else None
        if is_ddp_initialized():
            dataloader_states = [None] * ddp_world_size
            dist.all_gather_object(dataloader_states, dataloader_state_dict)
        else:
            dataloader_states = [dataloader_state_dict]
        ranked_dataloader_state = build_ranked_dataloader_state(dataloader_states)
        component_attribution = {}
        if data_mix is not None:
            summary = summarize_packed_targets(dataloader_states, data_mix["config"]["components"])
            component_attribution["data_mix_target_tokens"] = summary
            print0(f"MID mixture packed target tokens: {summary}")
        return {
            **component_attribution,
            "step": checkpoint_step,
            TRAINING_RANDOM_STATE_KEY: capture_training_random_state(
                step=checkpoint_step, device=device, scaler=scaler,
            ),
            "completed_updates": checkpoint_step,
            "checkpoint_kind": checkpoint_kind,
            "compute_dtype": str(COMPUTE_DTYPE),
            "training_loss_reduction": MID_LOSS_REDUCTION,
            "phase": "mid_train",
            "source": args.source,
            "source_model_tag": source_model_tag,
            "source_step": meta.get("step"),
            "parent_checkpoint": parent_checkpoint,
            "conversion_method": "resume_continued_pretraining"
            if args.resume
            else "continued_pretraining",
            "context_length_migration": None
            if source_context_length == orig_model.config.sequence_len
            else {
                "from": source_context_length,
                "to": orig_model.config.sequence_len,
                "method": "set_context_length",
            },
            "val_bpb": val_bpb,
            "min_val_bpb": checkpoint_min_val_bpb,
            "best_step": best_step,
            "train_loss_ema": last_train_loss_ema,
            "data_dir": resolved_data_dir,
            "data_fingerprint": data_fingerprint,
            "data_audit": audit_evidence,
            **mix_metadata,
            "early_stop": {
                "enabled": args.early_stop_patience >= 0,
                "patience": args.early_stop_patience,
                "min_delta": args.early_stop_min_delta,
                "bad_evals": early_stop_bad_evals,
                "triggered": early_stop_triggered,
                "stop_reason": stop_reason,
            },
            "model_config": serialize_gpt_config(orig_model.config),
            TOKENIZER_FINGERPRINT_KEY: meta[TOKENIZER_FINGERPRINT_KEY],
            "training_contract": mid_training_contract,
            "user_config": public_args_dict(args),
            "device_batch_size": args.device_batch_size,
            "max_seq_len": args.max_seq_len,
            "total_batch_size": args.total_batch_size,
            "dataloader_state_by_rank": ranked_dataloader_state,
            "loop_state": {
                "completed_updates": checkpoint_step,
                "min_val_bpb": checkpoint_min_val_bpb,
                "best_step": best_step,
                "early_stop_bad_evals": early_stop_bad_evals,
                "early_stop_triggered": early_stop_triggered,
                "stop_reason": stop_reason,
                "smooth_train_loss": smooth_train_loss,
                "last_train_loss_ema": last_train_loss_ema,
                "total_training_time": total_training_time,
                "total_training_tokens_seen": total_training_tokens_seen,
            },
        }

    # Do not create external runs or profile files for a resume that is going
    # to be rejected by its contract, optimizer, precision, or loop-state guard.
    wandb_run = (
        None
        if args.run == "dummy" or not master_process
        else wandb.init(
            project="nanochat-mid",
            name=args.run,
            config=user_config,
        )
    )
    profile_path = resolve_profile_path(args.profile_jsonl, base_dir, "mid_train", output_dirname)
    profile = JsonlProfileWriter(
        profile_path,
        rank=ddp_rank,
        metadata={
            "phase": "mid_train",
            "model_tag": output_dirname,
            "device_type": device_type,
            "world_size": ddp_world_size,
            "source": args.source,
            "source_model_tag": source_model_tag,
            "source_step": meta.get("step"),
            "seed": args.seed,
            "resume_from_step": meta.get("step") if args.resume else None,
            "data_dir": resolved_data_dir,
            "data_fingerprint": data_fingerprint,
            "user_config": user_config,
        },
    )

    restored_random_state = args.resume and restore_training_random_state(meta, device=device, scaler=scaler)
    while True:
        last_step = early_stop_triggered or step == args.num_iterations
        resumed_without_update = args.resume and step == int(meta["step"])
        if (
            not (restored_random_state and resumed_without_update)
            and args.eval_every > 0
            and (last_step or step % args.eval_every == 0)
        ):
            model.eval()
            eval_batch_tokens = args.device_batch_size * args.max_seq_len * ddp_world_size
            eval_steps = eval_steps_for_token_budget(args.eval_tokens, eval_batch_tokens)
            val_bpb = evaluate_bpb(
                model,
                build_val_loader(),
                eval_steps,
                token_bytes,
                loss_impl=args.loss_impl,
                loss_chunk_size=args.loss_chunk_size,
            )
            print0(f"Step {step:05d} | MID validation bpb: {val_bpb:.6f}")
            previous_min_val_bpb = min_val_bpb
            exact_improved = val_bpb < min_val_bpb
            meaningful_improved = val_bpb < (min_val_bpb - args.early_stop_min_delta)
            if exact_improved:
                min_val_bpb = val_bpb
                best_step = step
            if args.early_stop_patience >= 0:
                if meaningful_improved or (args.early_stop_min_delta == 0 and exact_improved):
                    early_stop_bad_evals = 0
                elif step > 0 and previous_min_val_bpb < float("inf"):
                    early_stop_bad_evals += 1
                    print0(
                        f"MID early-stop watch: {early_stop_bad_evals}/{args.early_stop_patience} "
                        f"evals without val bpb improvement >= {args.early_stop_min_delta:g}"
                    )
                    if early_stop_bad_evals >= args.early_stop_patience:
                        early_stop_triggered = True
                        stop_reason = (
                            f"validation bpb did not improve by >= {args.early_stop_min_delta:g} "
                            f"for {early_stop_bad_evals} eval checks"
                        )
                        print0(f"MID early stopping triggered at step {step:05d}: {stop_reason}")
            if exact_improved and args.save_best_checkpoint and step > 0:
                save_checkpoint(
                    checkpoint_dir,
                    "best",
                    orig_model.state_dict(),
                    optimizer.state_dict(),
                    build_checkpoint_meta(step, "best"),
                    rank=ddp_rank,
                )
                print0(f"Saved new MID best checkpoint at step {step:05d} (val bpb {val_bpb:.6f})")
            profile.write(
                "eval",
                step=step,
                total_steps=args.num_iterations,
                val_bpb=val_bpb,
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

        if (last_step and not resumed_without_update) or (
            step > 0
            and not resumed_without_update
            and args.save_every > 0
            and step % args.save_every == 0
        ):
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(),
                optimizer.state_dict(),
                build_checkpoint_meta(step, "final" if last_step else "periodic"),
                rank=ddp_rank,
            )
        elif last_step and resumed_without_update:
            print0(
                f"MID stopping at unchanged resume step {step:05d}; "
                "preserving its immutable checkpoint"
            )
        if last_step:
            break

        synchronize()
        t0 = time.time()
        data_wait_time = 0.0
        train_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        valid_tokens = torch.zeros((), dtype=torch.long, device=device)
        batch_digest = hashlib.sha256() if args.profile_batch_fingerprint else None
        for _ in range(grad_accum_steps):
            if batch_digest is not None:
                for tensor in (x, y):
                    contiguous = tensor.detach().contiguous().cpu()
                    batch_digest.update(str(tuple(contiguous.shape)).encode("ascii"))
                    batch_digest.update(contiguous.numpy().tobytes())
            loss = model(
                x,
                y,
                loss_impl=args.loss_impl,
                loss_chunk_size=args.loss_chunk_size,
                label_smoothing=args.label_smoothing,
                z_loss_coeff=args.z_loss_coeff,
                loss_reduction="sum",
            )
            train_loss_sum += loss.detach().float()
            valid_tokens += (y != -1).sum()
            # Keep backward magnitudes near the usual mean-loss scale for GradScaler.
            loss = loss / nominal_local_tokens
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            data_t0 = time.time()
            dataloader_state_dict = dataloader_pending_state_dict
            x, y, dataloader_pending_state_dict = next(train_loader)
            data_wait_time += time.time() - data_t0
        batch_fingerprint = (
            "sha256:" + batch_digest.hexdigest() if batch_digest is not None else None
        )
        distributed = is_ddp_initialized()
        train_loss, _, supervised_tokens = reduce_supervised_token_loss(
            train_loss_sum, valid_tokens, distributed=distributed,
            empty_message=f"MID accumulation window at step {step} contains no supervised tokens",
        )

        if scaler is not None:
            scaler.unscale_(optimizer)
        scale_gradients_for_token_mean(
            orig_model.parameters(),
            supervised_tokens,
            world_size=ddp_world_size,
            local_loss_divisor=nominal_local_tokens,
        )
        gradients_are_synchronized = (
            synchronize_gradients_for_clipping()
            if distributed and (args.grad_clip_norm > 0 or args.optimizer_impl == "adamw")
            else False
        )
        if args.grad_clip_norm > 0:
            _, bad_grad = clip_grad_norm_and_check_(model.parameters(), args.grad_clip_norm)
        else:
            bad_grad = nonfinite_grad_flag(model.parameters(), device=device)
        if scaler is not None:
            for found_inf in scaler._found_inf_per_device(optimizer).values():
                bad_grad = bad_grad | (found_inf.to(device=device) != 0)
        # Muon enters collectives during step(), so all ranks must reject the
        # update together if any rank has a non-finite loss or gradient.
        if all_ranks_nonfinite(
            ~torch.isfinite(train_loss) | bad_grad, device=device, distributed=distributed,
        ):
            raise FloatingPointError(
                f"non-finite MID loss/gradient synchronized at step {step}; "
                "stopping before optimizer update"
            )

        lrm = lr_multiplier(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        step_kwargs = (
            {"gradients_are_synchronized": True}
            if gradients_are_synchronized and args.optimizer_impl == "muon"
            else {}
        )
        if scaler is not None:
            scaler.step(optimizer, **step_kwargs)
            scaler.update()
        else:
            optimizer.step(**step_kwargs)
        model.zero_grad(set_to_none=True)
        synchronize()
        dt = time.time() - t0
        total_training_tokens_seen += args.total_batch_size
        completed_step = step + 1
        flops_after_step = num_flops_per_token * args.total_batch_size * completed_step

        train_loss_f = train_loss.item()
        smooth_train_loss = 0.9 * smooth_train_loss + 0.1 * train_loss_f
        debiased_loss = smooth_train_loss / (1 - 0.9**completed_step)
        last_train_loss_ema = debiased_loss
        tok_per_sec = int(args.total_batch_size / dt)
        if completed_step > 10:
            total_training_time += dt
        if dataloader_state_dict is None:
            raise RuntimeError("MID dataloader state was not advanced before step logging")
        epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
        print0(
            f"mid step {completed_step:05d}/{args.num_iterations:05d} | loss: {debiased_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | data: {data_wait_time * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | epoch: {epoch}"
        )
        if profile.should_log(completed_step, args.profile_every, last_step=last_step):
            profile.write(
                "train_step",
                step=completed_step,
                total_steps=args.num_iterations,
                loss=debiased_loss,
                raw_loss=train_loss_f,
                supervised_tokens=supervised_tokens,
                grad_accum_steps=grad_accum_steps,
                batch_fingerprint=batch_fingerprint,
                lrm=lrm,
                dt_sec=dt,
                data_wait_sec=data_wait_time,
                tok_per_sec=tok_per_sec,
                total_training_time_sec=total_training_time,
                total_training_flops=flops_after_step,
                epoch=epoch,
                val_bpb=val_bpb,
                min_val_bpb=min_val_bpb if val_bpb is not None else None,
                best_step=best_step,
                train_loss_ema=last_train_loss_ema,
                early_stop_bad_evals=early_stop_bad_evals,
                early_stop_triggered=early_stop_triggered,
            )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "step": completed_step,
                    "train/loss": debiased_loss,
                    "train/supervised_tokens": supervised_tokens,
                    "train/lrm": lrm,
                    "val/bpb": val_bpb,
                    "val/min_bpb": min_val_bpb if val_bpb is not None else None,
                    "val/best_step": best_step,
                    "early_stop/bad_evals": early_stop_bad_evals,
                }
            )
        step = completed_step
        if step == 1:
            gc.collect()
            gc.freeze()

    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
    print0(f"Minimum MID validation bpb: {min_val_bpb:.6f}")
    profile.close(
        phase="mid_train",
        final_step=step,
        total_training_time_sec=total_training_time,
        min_val_bpb=min_val_bpb,
        best_step=best_step,
        train_loss_ema=last_train_loss_ema,
        early_stop_triggered=early_stop_triggered,
        stop_reason=stop_reason,
        peak_memory_bytes=get_max_memory(),
    )
    if wandb_run is not None:
        wandb_run.finish()


COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


def main():
    with ExitStack() as resources:
        _run_training(resources)


if __name__ == "__main__":
    main()
