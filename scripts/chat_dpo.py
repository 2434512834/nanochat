"""
Direct Preference Optimization (DPO) on local chosen/rejected data.

Example:
NANOCHAT_BASE_DIR=/path/to/nanochat-data
python -m scripts.chat_dpo \
  --preference-train "${NANOCHAT_BASE_DIR}/preferences/train.jsonl" \
  --preference-val "${NANOCHAT_BASE_DIR}/preferences/val.jsonl"
"""

import argparse
import math
import os
from functools import lru_cache

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import random
import sys
import time

import torch
import torch.distributed as dist
import wandb

from nanochat.checkpoint_manager import (
    CHECKPOINT_SHA256_KEY,
    RESOLVED_BEST_VERSION_KEY,
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    checkpoint_family_directory,
    load_model,
    load_optimizer_state,
    parse_checkpoint_step,
    preflight_training_checkpoint_dir,
    require_latest_resume_checkpoint,
    resolve_training_output_model_tag,
    restore_optimizer_state,
    save_checkpoint,
    serialize_gpt_config,
    validate_model_config_compatibility,
)
from nanochat.common import (
    COMPUTE_DTYPE,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    print0,
)
from nanochat.data_integrity import (
    local_data_content_identity,
    validate_local_data_content_identity,
)
from nanochat.dpo_reference_cache import load_reference_logprob_cache
from nanochat.flash_attention import resolve_attention_backend
from nanochat.gpt_optimizer import build_adamw_optimizer, build_muon_optimizer
from tools.hardware_presets.hardware_optimizations import (
    HARDWARE_PRESETS,
    apply_post_training_hardware_defaults,
    apply_post_training_optimizer_defaults,
)
from nanochat.optimizer_config import resolve_optimizer_selection
from nanochat.paths import get_base_dir
from nanochat.preference import build_preference_batch, compute_dpo_loss, shard_indices
from nanochat.training_contract import build_training_contract, validate_training_contract
from nanochat.training_profile import JsonlProfileWriter, resolve_profile_path
from nanochat.training_runtime import (
    GRADIENT_SYNC_MODES,
    average_gradients,
    host_to_device_tensor,
    nonfinite_grad_flag,
    optional_finite_float,
    require_mapping,
    require_matching,
    require_resume_cursor,
)
from nanochat.training_stability import all_ranks_nonfinite, update_min_metric
from nanochat.training_validation import (
    require_positive_int,
    validate_early_stop,
    validate_finite_nonnegative_fields,
    validate_learning_rates,
)
from tasks.preference import (
    LocalPreferenceDataset,
    require_disjoint_preference_prompts,
)

CHECKPOINT_SOURCES = ["base", "mid", "sft", "dpo", "rl"]
DPO_SAMPLER_SCHEMA = "nanochat.dpo_epoch_permutation.v1"


parser = argparse.ArgumentParser(
    description="Direct Preference Optimization on local preference pairs"
)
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
    "--throughput-preset",
    type=str,
    default="off",
    choices=["off", "balanced", "memory"],
    help="apply opt-in DPO throughput defaults without overriding explicitly provided CLI flags",
)
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument(
    "--hardware-preset",
    default="off",
    choices=HARDWARE_PRESETS,
    help="explicit GPU optimization preset; off is portable, auto resolves A800/A100 from CUDA device name",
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
    "--pinned-host-transfer",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="stage CPU-built preference batches in pinned memory before CUDA transfer",
)
parser.add_argument(
    "--seed", type=int, default=42, help="global training/model initialization seed"
)
parser.add_argument(
    "--model-source",
    type=str,
    default="sft",
    choices=["sft", "dpo", "rl"],
    help="policy checkpoint family to train from",
)
parser.add_argument("--model-tag", type=str, default=None, help="policy model tag")
parser.add_argument(
    "--model-step",
    type=parse_checkpoint_step,
    default=None,
    help="policy checkpoint step (or 'best')",
)
parser.add_argument(
    "--reference-model-source",
    type=str,
    default="",
    choices=["", *CHECKPOINT_SOURCES],
    help="frozen reference checkpoint family; empty follows --model-source",
)
parser.add_argument(
    "--reference-model-tag",
    type=str,
    default=None,
    help="reference model tag; default follows --model-tag",
)
parser.add_argument(
    "--reference-model-step",
    type=parse_checkpoint_step,
    default=None,
    help="reference checkpoint step; default follows --model-step",
)
parser.add_argument(
    "--output-model-tag",
    type=str,
    default=None,
    help="output DPO tag; cross-family runs reuse the source tag, same-family new runs derive a distinct continuation tag, and resume must match the source tag",
)
parser.add_argument(
    "--preference-train",
    type=str,
    required=True,
    help="local JSON/JSONL/dir preference-pair training data",
)
parser.add_argument(
    "--preference-val",
    type=str,
    default="",
    help="optional local JSON/JSONL/dir preference-pair validation data",
)
parser.add_argument(
    "--preference-format",
    type=str,
    default="auto",
    choices=["auto", "messages", "prompt", "prompt_completion"],
    help="local preference record format",
)
parser.add_argument(
    "--reference-logprobs-cache",
    type=str,
    default="",
    help="optional precomputed reference logprobs for --preference-train",
)
parser.add_argument(
    "--reference-val-logprobs-cache",
    type=str,
    default="",
    help="optional precomputed reference logprobs for --preference-val",
)
parser.add_argument(
    "--num-epochs",
    type=int,
    default=1,
    help="epochs over the preference-pair data when --num-iterations <= 0",
)
parser.add_argument(
    "--num-iterations", type=int, default=-1, help="optimization steps (-1 = full epochs)"
)
parser.add_argument(
    "--examples-per-step", type=int, default=16, help="global preference pairs per optimizer step"
)
parser.add_argument(
    "--device-batch-size", type=int, default=4, help="per-rank microbatch size for forward/backward"
)
parser.add_argument(
    "--max-seq-len",
    type=int,
    default=None,
    help="max prompt+response tokens; default inherits the policy checkpoint",
)
parser.add_argument(
    "--allow-response-truncation",
    action="store_true",
    help="explicitly allow overlong responses to be clipped; collapsed chosen/rejected pairs still fail",
)
parser.add_argument("--beta", type=float, default=0.1, help="DPO inverse-temperature coefficient")
parser.add_argument(
    "--dpo-label-smoothing",
    type=float,
    default=0.0,
    help="conservative DPO preference-label smoothing in [0, 0.5); 0 preserves standard DPO",
)
parser.add_argument(
    "--length-normalize",
    action="store_true",
    help="compare average logprob instead of summed logprob",
)
parser.add_argument(
    "--embedding-lr", type=float, default=0.02, help="learning rate for embedding parameters"
)
parser.add_argument(
    "--unembedding-lr", type=float, default=0.001, help="learning rate for unembedding parameters"
)
parser.add_argument(
    "--matrix-lr", type=float, default=0.002, help="learning rate for matrix parameters"
)
parser.add_argument(
    "--optimizer-impl",
    choices=["muon", "adamw"],
    default=None,
    help="full-parameter optimizer; default inherits the policy checkpoint",
)
parser.add_argument(
    "--adamw-lr",
    type=float,
    default=None,
    help="global AdamW LR; required or inherited when --optimizer-impl=adamw",
)
parser.add_argument(
    "--adamw-fused",
    choices=["off", "on", "auto"],
    default=None,
    help="standard AdamW fused CUDA policy; default inherits AdamW sources, otherwise off",
)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument(
    "--grad-clip-norm",
    type=float,
    default=1.0,
    help="clip global grad norm before optimizer step (0 = disabled)",
)
parser.add_argument(
    "--activation-checkpointing",
    action="store_true",
    help="checkpoint each policy Transformer block during training",
)
parser.add_argument(
    "--loss-impl",
    type=str,
    default="valid_only",
    choices=["valid_only", "chunked_valid_only", "liger_fused"],
    help="token NLL implementation; liger_fused requires optional liger-kernel",
)
parser.add_argument(
    "--loss-chunk-size", type=int, default=1024, help="maximum valid token rows projected per chunk"
)
parser.add_argument(
    "--eval-every",
    type=int,
    default=100,
    help="validate every N steps when --preference-val is set; <=0 disables",
)
parser.add_argument("--eval-examples", type=int, default=256, help="max validation pairs")
parser.add_argument(
    "--save-every",
    type=int,
    default=200,
    help="save checkpoint every N steps; <=0 saves final only",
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
    help="stop after this many validation checks without a meaningful loss improvement (-1 disables)",
)
parser.add_argument(
    "--early-stop-min-delta",
    type=float,
    default=0.0,
    help="minimum validation loss improvement that resets patience",
)
parser.add_argument(
    "--resume",
    action="store_true",
    help="resume loop/optimizer state from --model-source=dpo --model-step",
)
if __name__ == "__main__":
    args = parser.parse_args()
    cli_flags = {token.split("=", 1)[0] for token in sys.argv[1:] if token.startswith("--")}
    provisional_device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    hardware_defaults = apply_post_training_hardware_defaults(
        args,
        cli_flags=cli_flags,
        device_type=provisional_device_type,
        supported_loss_impls=("liger_fused",),
        supports_pinned_transfer=True,
    )
    user_config = vars(args).copy()
    user_config["hardware_preset_requested"] = hardware_defaults.requested
    user_config["hardware_preset_resolved"] = hardware_defaults.resolved
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied


    def apply_dpo_throughput_preset():
        def not_provided(*names):
            return not any(name in cli_flags for name in names)

        if args.throughput_preset == "off":
            return
        if not_provided("--profile-jsonl") and not args.profile_jsonl:
            args.profile_jsonl = "auto"
        if not_provided("--profile-every"):
            args.profile_every = 5 if args.throughput_preset == "memory" else 10
        if not_provided("--eval-examples"):
            args.eval_examples = 512
        if args.throughput_preset == "memory":
            if not_provided("--loss-impl"):
                args.loss_impl = "chunked_valid_only"
            if not_provided("--loss-chunk-size"):
                args.loss_chunk_size = 2048
            if not_provided("--activation-checkpointing"):
                args.activation_checkpointing = True


    apply_dpo_throughput_preset()


    def validate_args():
        def validate(rule, *values, **kwargs):
            try:
                return rule(*values, **kwargs)
            except ValueError as exc:
                parser.error(str(exc))

        if args.resume and args.model_source != "dpo":
            parser.error("--resume requires --model-source=dpo")
        if args.num_epochs < 1:
            parser.error("--num-epochs must be >= 1")
        if args.num_iterations == 0 or args.num_iterations < -1:
            parser.error("--num-iterations must be -1 or positive")
        if args.examples_per_step < 1:
            parser.error("--examples-per-step must be >= 1")
        if args.device_batch_size < 1:
            parser.error("--device-batch-size must be >= 1")
        if args.profile_every < 1:
            parser.error("--profile-every must be >= 1")
        if args.max_seq_len is not None and args.max_seq_len < 4:
            parser.error("--max-seq-len must be >= 4")
        if not math.isfinite(args.beta) or args.beta <= 0:
            parser.error("--beta must be positive and finite")
        if not math.isfinite(args.dpo_label_smoothing) or not 0.0 <= args.dpo_label_smoothing < 0.5:
            parser.error("--dpo-label-smoothing must be finite and in [0, 0.5)")
        validate(
            validate_finite_nonnegative_fields,
            (("--grad-clip-norm", args.grad_clip_norm), ("--weight-decay", args.weight_decay)),
        )
        learning_rates = (
            ("--embedding-lr", args.embedding_lr),
            ("--unembedding-lr", args.unembedding_lr),
            ("--matrix-lr", args.matrix_lr),
        )
        validate(validate_learning_rates, learning_rates, subject="DPO")
        if args.adamw_lr is not None and (not math.isfinite(args.adamw_lr) or args.adamw_lr <= 0):
            parser.error("--adamw-lr must be positive and finite")
        if args.optimizer_impl == "muon" and args.adamw_lr is not None:
            parser.error("--adamw-lr is only valid with --optimizer-impl=adamw")
        if args.optimizer_impl == "muon" and args.adamw_fused not in {None, "off"}:
            parser.error("--adamw-fused is only valid with --optimizer-impl=adamw")
        validate(require_positive_int, args.loss_chunk_size, "--loss-chunk-size")
        if args.eval_examples == 0 or args.eval_examples < -1:
            parser.error("--eval-examples must be -1 or positive")
        validate(
            validate_early_stop,
            args.early_stop_patience,
            args.early_stop_min_delta,
            available=bool(args.preference_val) and args.eval_every > 0,
            subject="DPO early stopping",
        )


    validate_args()


    def optional_finite_metric(value, source, *, minimum=0.0, maximum=None):
        return optional_finite_float(value, source, minimum=minimum, maximum=maximum)


    device_type = provisional_device_type
    ddp, ddp_rank, _ddp_local_rank, ddp_world_size, device = compute_init(device_type, seed=args.seed)
    if COMPUTE_DTYPE == torch.float16:
        raise SystemExit(
            "float16 DPO training is unsupported without GradScaler; use bfloat16 or float32"
        )
    master_process = ddp_rank == 0
    print0(
        "Hardware preset: "
        f"requested={hardware_defaults.requested} resolved={hardware_defaults.resolved} "
        f"applied={hardware_defaults.applied}"
    )
    if hardware_defaults.required_extra:
        print0(f"Hardware dependency extra: uv sync --extra {hardware_defaults.required_extra}")

    if args.examples_per_step % ddp_world_size != 0:
        raise ValueError("--examples-per-step must be divisible by world size")
    examples_per_rank = args.examples_per_step // ddp_world_size

    policy_model, tokenizer, meta = load_model(
        args.model_source,
        device,
        phase="train",
        model_tag=args.model_tag,
        step=args.model_step,
    )
    source_user_config = meta.get("user_config")
    if not isinstance(source_user_config, dict):
        source_user_config = {}
    optimizer_selection = resolve_optimizer_selection(
        optimizer_impl=args.optimizer_impl,
        adamw_lr=args.adamw_lr,
        adamw_fused=args.adamw_fused,
        source_user_config=source_user_config,
        stage="DPO",
    )
    args.optimizer_impl = optimizer_selection["optimizer_impl"]
    args.adamw_lr = optimizer_selection["adamw_lr"]
    args.adamw_fused = optimizer_selection["adamw_fused"]
    apply_post_training_optimizer_defaults(
        args,
        hardware_defaults,
        cli_flags=cli_flags,
        device_type=device_type,
    )
    user_config.update(vars(args))
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    parent_checkpoint = dict(meta[RESOLVED_CHECKPOINT_KEY])
    policy_tag = parent_checkpoint["model_tag"]
    output_dirname = resolve_training_output_model_tag(
        output_family="dpo",
        source_family=args.model_source,
        source_model_tag=policy_tag,
        requested_output_model_tag=args.output_model_tag,
        resume=args.resume,
    )
    base_dir = get_base_dir()
    checkpoint_dir = checkpoint_family_directory(
        "dpo",
        output_dirname,
        base_dir=base_dir,
    )
    preflight_training_checkpoint_dir(checkpoint_dir, resume=args.resume)
    if args.resume:
        require_latest_resume_checkpoint(checkpoint_dir, parent_checkpoint["step"])
    args.output_model_tag = output_dirname
    saved_reference_checkpoint = meta.get("reference_checkpoint") if args.resume else None
    if args.resume:
        if not isinstance(saved_reference_checkpoint, dict):
            raise ValueError("DPO resume checkpoint has no frozen reference_checkpoint lineage")
        expected_reference = {
            "source": saved_reference_checkpoint.get("source"),
            "model_tag": saved_reference_checkpoint.get("model_tag"),
            "step": saved_reference_checkpoint.get("step"),
        }
        explicit_reference = {
            "source": args.reference_model_source or None,
            "model_tag": args.reference_model_tag,
            "step": args.reference_model_step,
        }
        mismatches = {
            key: (value, expected_reference[key])
            for key, value in explicit_reference.items()
            if value is not None and value != expected_reference[key]
        }
        if mismatches:
            raise ValueError(
                f"explicit DPO reference override differs from the resume checkpoint: {mismatches}"
            )
        reference_source = expected_reference["source"]
        reference_tag = expected_reference["model_tag"]
        reference_step = expected_reference["step"]
    else:
        reference_source = args.reference_model_source or args.model_source
        reference_follows_policy = (
            reference_source == parent_checkpoint["source"]
            and args.reference_model_step is None
            and args.reference_model_tag in {None, policy_tag}
        )
        if reference_follows_policy:
            # The default reference is the exact immutable policy starting point,
            # not a second resolution of a moving "latest" alias.
            reference_source = parent_checkpoint["source"]
            reference_tag = policy_tag
            reference_step = parent_checkpoint["step"]
        else:
            requested_reference_tag = (
                args.reference_model_tag if args.reference_model_tag is not None else args.model_tag
            )
            reference_tag = (
                policy_tag
                if reference_source == args.model_source and requested_reference_tag is None
                else requested_reference_tag
            )
            reference_step = (
                args.reference_model_step if args.reference_model_step is not None else args.model_step
            )
    reference_model, _reference_tokenizer, _reference_meta = load_model(
        reference_source,
        device,
        phase="eval",
        model_tag=reference_tag,
        step=reference_step,
        optimize_for_inference=True,
    )
    reference_checkpoint = _reference_meta[RESOLVED_CHECKPOINT_KEY]
    reference_tag = reference_checkpoint["model_tag"]
    reference_step = reference_checkpoint["step"]
    validate_model_config_compatibility(
        policy_model.config,
        reference_model.config,
        source="DPO policy/reference models",
    )
    if meta.get(TOKENIZER_FINGERPRINT_KEY) != _reference_meta.get(TOKENIZER_FINGERPRINT_KEY):
        raise ValueError(
            "DPO policy/reference tokenizer mismatch: "
            f"policy={meta.get(TOKENIZER_FINGERPRINT_KEY)!r}, "
            f"reference={_reference_meta.get(TOKENIZER_FINGERPRINT_KEY)!r}"
        )
    if args.max_seq_len is None:
        args.max_seq_len = policy_model.config.sequence_len
    if args.max_seq_len != policy_model.config.sequence_len:
        print0(
            f"Migrating DPO context length from {policy_model.config.sequence_len} "
            f"to {args.max_seq_len}"
        )
        policy_model.set_context_length(args.max_seq_len)
        reference_model.set_context_length(args.max_seq_len)
    user_config.update(vars(args))
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    policy_model.configure_activation_checkpointing(
        "full" if args.activation_checkpointing else "none"
    )
    if args.activation_checkpointing:
        print0("Activation checkpointing: enabled per policy Transformer block")
    if args.loss_impl == "chunked_valid_only":
        print0(
            "Checkpoint-recomputed chunked valid-only cross entropy: enabled with "
            f"{args.loss_chunk_size} token rows/chunk (not a Triton fused kernel)"
        )
    elif args.loss_impl == "liger_fused":
        print0("Liger fused linear cross entropy: enabled for DPO sequence logprobs")
    for param in reference_model.parameters():
        param.requires_grad_(False)
    reference_model.eval()
    print0(f"DPO reference: source={reference_source} tag={reference_tag} step={reference_step}")

    preference_data_identity_before_load = {
        "train": local_data_content_identity(args.preference_train),
        "val": local_data_content_identity(args.preference_val) if args.preference_val else None,
    }
    train_data = LocalPreferenceDataset(args.preference_train, fmt=args.preference_format)
    val_data = (
        LocalPreferenceDataset(args.preference_val, fmt=args.preference_format)
        if args.preference_val
        else None
    )
    if val_data is not None:
        require_disjoint_preference_prompts(
            train_data.rows,
            val_data.rows,
            subject="DPO",
        )
    preference_data_identity = {
        "train": local_data_content_identity(args.preference_train),
        "val": local_data_content_identity(args.preference_val) if args.preference_val else None,
    }
    if preference_data_identity != preference_data_identity_before_load:
        raise RuntimeError(
            "DPO preference data changed while loading; refusing to bind checkpoint "
            "metadata to a different byte snapshot"
        )
    train_reference_cache = None
    val_reference_cache = None
    if args.reference_logprobs_cache:
        train_reference_cache = load_reference_logprob_cache(
            args.reference_logprobs_cache,
            reference_checkpoint=reference_checkpoint,
            tokenizer_fingerprint=meta[TOKENIZER_FINGERPRINT_KEY],
            preference_data_identity=preference_data_identity["train"],
            preference_format=args.preference_format,
            max_seq_len=args.max_seq_len,
            allow_response_truncation=args.allow_response_truncation,
            length_normalize=args.length_normalize,
            expected_num_examples=len(train_data),
        )
        print0(f"Loaded DPO train reference logprob cache: {train_reference_cache.path}")
    if args.reference_val_logprobs_cache:
        if val_data is None or preference_data_identity["val"] is None:
            raise ValueError("--reference-val-logprobs-cache requires --preference-val")
        val_reference_cache = load_reference_logprob_cache(
            args.reference_val_logprobs_cache,
            reference_checkpoint=reference_checkpoint,
            tokenizer_fingerprint=meta[TOKENIZER_FINGERPRINT_KEY],
            preference_data_identity=preference_data_identity["val"],
            preference_format=args.preference_format,
            max_seq_len=args.max_seq_len,
            allow_response_truncation=args.allow_response_truncation,
            length_normalize=args.length_normalize,
            expected_num_examples=len(val_data),
        )
        print0(f"Loaded DPO val reference logprob cache: {val_reference_cache.path}")
    num_steps = args.num_iterations
    if num_steps < 0:
        num_steps = math.ceil((len(train_data) * args.num_epochs) / args.examples_per_step)
    if num_steps <= 0:
        raise ValueError("DPO training horizon is empty")
    print0(
        f"Preference pairs: train={len(train_data)} val={0 if val_data is None else len(val_data)} steps={num_steps}"
    )
    requested_example_draws = (
        len(train_data) * args.num_epochs
        if args.num_iterations < 0
        else num_steps * args.examples_per_step
    )
    sampler_contract = {
        "schema": DPO_SAMPLER_SCHEMA,
        "seed": args.seed,
        "dataset_size": len(train_data),
        "examples_per_step": args.examples_per_step,
        "world_size": ddp_world_size,
        "requested_example_draws": requested_example_draws,
    }

    _dpo_mutable_resume_fields = {
        "run",
        "device_type",
        "model_source",
        "model_tag",
        "model_step",
        "reference_model_source",
        "reference_model_tag",
        "reference_model_step",
        "output_model_tag",
        "preference_train",
        "preference_val",
        "reference_logprobs_cache",
        "reference_val_logprobs_cache",
        "profile_jsonl",
        "profile_every",
        "throughput_preset",
        "save_every",
        "save_best_checkpoint",
        "resume",
    }
    if args.num_iterations >= 0:
        # Explicit steps fully determine the draw count; num_epochs has no runtime
        # effect and must not cause a false state/cursor-resume rejection.
        _dpo_mutable_resume_fields.add("num_epochs")
    dpo_training_contract = build_training_contract(
        "chat_dpo",
        vars(args),
        runtime={
            "compute_dtype": str(COMPUTE_DTYPE),
            "device_type": device_type,
            "world_size": ddp_world_size,
            "examples_per_rank": examples_per_rank,
            "num_steps": num_steps,
            "reference_checkpoint": reference_checkpoint,
            "preference_data_identity": preference_data_identity,
            "reference_logprob_cache": None
            if train_reference_cache is None
            else train_reference_cache.manifest,
            "reference_val_logprob_cache": None
            if val_reference_cache is None
            else val_reference_cache.manifest,
            "sampler_contract": sampler_contract,
            "counter_schema": "nanochat.dpo_training_counters.v2",
            "attention_backend": resolve_attention_backend(
                device=device,
                dtype=COMPUTE_DTYPE,
                head_dim=policy_model.config.n_embd // policy_model.config.n_head,
            ),
        },
        mutable_fields=_dpo_mutable_resume_fields,
    )

    if args.optimizer_impl == "adamw":
        optimizer = build_adamw_optimizer(
            policy_model,
            lr=args.adamw_lr,
            weight_decay=args.weight_decay,
            fused=args.adamw_fused,
        )
    else:
        optimizer = build_muon_optimizer(
            policy_model,
            unembedding_lr=args.unembedding_lr,
            embedding_lr=args.embedding_lr,
            matrix_lr=args.matrix_lr,
            matrix_weight_decay=args.weight_decay,
            non_matrix_weight_decay=args.weight_decay,
        )
    start_step = 0
    total_training_tokens_seen = 0
    total_training_examples_seen = 0
    best_val_loss = float("inf")
    best_step = None
    last_val_loss = None
    last_val_accuracy = None
    early_stop_bad_evals = 0
    early_stop_triggered = False
    stop_reason = None
    if args.resume:
        validate_training_contract(meta.get("training_contract"), dpo_training_contract)
        start_step = require_resume_cursor(
            meta.get("completed_updates"),
            "DPO resume completed_updates",
        )
        for cursor_source, cursor_value in (
            ("DPO metadata step", meta.get("step")),
            ("DPO resolved checkpoint step", parent_checkpoint.get("step")),
        ):
            if require_resume_cursor(cursor_value, cursor_source) != start_step:
                raise ValueError(f"{cursor_source} does not match completed_updates")
        saved_config = meta.get("user_config", {})
        if not isinstance(saved_config, dict):
            raise ValueError("DPO resume checkpoint has no valid user_config")
        if saved_config.get("seed", 42) != args.seed:
            raise ValueError("DPO resume requires the checkpoint seed")
        if meta.get("compute_dtype") != str(COMPUTE_DTYPE):
            raise ValueError(
                "DPO state/cursor resume requires the same recorded compute dtype: "
                f"checkpoint={meta.get('compute_dtype')!r}, runtime={str(COMPUTE_DTYPE)!r}"
            )
        validate_local_data_content_identity(
            meta.get("preference_data_identity"),
            preference_data_identity,
            source="DPO preference data",
        )
        saved_dataloader_state = require_mapping(
            meta.get("dataloader_state_dict"), "DPO resume dataloader_state_dict"
        )
        if saved_dataloader_state.get("sampler_contract") != sampler_contract:
            raise ValueError(
                "DPO resume sampler contract differs from the checkpoint: "
                f"checkpoint={saved_dataloader_state.get('sampler_contract')!r}, "
                f"runtime={sampler_contract!r}"
            )
        if saved_dataloader_state.get("yield_index") != start_step:
            raise ValueError("DPO resume dataloader yield_index does not match completed updates")
        require_matching(
            saved_dataloader_state.get("resume_mode"),
            "deterministic_replay",
            "DPO resume dataloader_state_dict.resume_mode",
            runtime_source="supported resume mode",
        )
        if saved_dataloader_state.get("batch_size") != args.examples_per_step:
            raise ValueError("DPO resume dataloader batch_size differs from runtime")
        if saved_dataloader_state.get("sequence_len") != args.max_seq_len:
            raise ValueError("DPO resume dataloader sequence_len differs from runtime")
        if (
            saved_reference_checkpoint is not None
            and saved_reference_checkpoint != reference_checkpoint
        ):
            raise ValueError("DPO resume reference checkpoint differs from the checkpoint metadata")
        saved_optimizer = load_optimizer_state(
            "dpo",
            device,
            ddp_rank,
            model_tag=policy_tag,
            step=parent_checkpoint["step"],
            resolved_best_version=meta.get(RESOLVED_BEST_VERSION_KEY),
            require_contract=True,
            expected_checkpoint_sha256=meta.get(CHECKPOINT_SHA256_KEY),
        )
        if saved_optimizer is None or not restore_optimizer_state(optimizer, saved_optimizer):
            raise ValueError("DPO resume requires a compatible optimizer checkpoint")
        loop_state = require_mapping(meta.get("loop_state"), "DPO resume loop_state")
        if (
            require_resume_cursor(
                loop_state.get("completed_updates"),
                "DPO resume loop_state.completed_updates",
            )
            != start_step
        ):
            raise ValueError("DPO resume loop_state.completed_updates does not match metadata")
        for counter_name in (
            "total_training_tokens_seen",
            "total_training_examples_seen",
        ):
            counter_value = loop_state.get(counter_name)
            if (
                isinstance(counter_value, bool)
                or not isinstance(counter_value, int)
                or counter_value < 0
            ):
                raise ValueError(f"DPO resume loop_state.{counter_name} must be a non-negative integer")
        total_training_tokens_seen = loop_state["total_training_tokens_seen"]
        total_training_examples_seen = loop_state["total_training_examples_seen"]
        expected_training_examples = min(
            start_step * args.examples_per_step,
            requested_example_draws,
        )
        if total_training_examples_seen != expected_training_examples:
            raise ValueError(
                "DPO resume total_training_examples_seen does not match the deterministic sampler cursor"
            )
        if saved_dataloader_state.get("trained_tokens") != total_training_tokens_seen:
            raise ValueError(
                "DPO resume token counters disagree between dataloader_state_dict and loop_state"
            )
        if saved_dataloader_state.get("trained_examples") != total_training_examples_seen:
            raise ValueError(
                "DPO resume example counters disagree between dataloader_state_dict and loop_state"
            )
        saved_best_val_loss = optional_finite_metric(
            loop_state.get("best_val_loss"),
            "DPO resume loop_state.best_val_loss",
        )
        best_step = loop_state.get("best_step")
        if best_step is not None and (
            isinstance(best_step, bool)
            or not isinstance(best_step, int)
            or not 0 <= best_step <= start_step
        ):
            raise ValueError(
                "DPO resume loop_state.best_step must be an integer in [0, completed_updates]"
            )
        if (saved_best_val_loss is None) != (best_step is None):
            raise ValueError("DPO resume best_val_loss and best_step must both be null or both be set")
        best_val_loss = float("inf") if saved_best_val_loss is None else saved_best_val_loss
        last_val_loss = optional_finite_metric(
            loop_state.get("last_val_loss"),
            "DPO resume loop_state.last_val_loss",
        )
        last_val_accuracy = optional_finite_metric(
            loop_state.get("last_val_accuracy"),
            "DPO resume loop_state.last_val_accuracy",
            maximum=1.0,
        )
        if (last_val_loss is None) != (last_val_accuracy is None):
            raise ValueError(
                "DPO resume last validation loss and accuracy must both be null or both be set"
            )
        if meta.get("min_val_dpo_loss") != saved_best_val_loss or meta.get("best_step") != best_step:
            raise ValueError(
                "DPO resume best-validation fields disagree between metadata and loop_state"
            )
        if (
            meta.get("val_dpo_loss") != last_val_loss
            or meta.get("val_preference_accuracy") != last_val_accuracy
        ):
            raise ValueError(
                "DPO resume last-validation fields disagree between metadata and loop_state"
            )
        early_stop_state = meta.get("early_stop")
        if not isinstance(early_stop_state, dict):
            raise ValueError("DPO resume checkpoint has no valid early_stop state")
        early_stop_bad_evals = early_stop_state.get("bad_evals")
        if (
            isinstance(early_stop_bad_evals, bool)
            or not isinstance(early_stop_bad_evals, int)
            or early_stop_bad_evals < 0
        ):
            raise ValueError("DPO resume early_stop.bad_evals must be a non-negative integer")
        early_stop_triggered = early_stop_state.get("triggered")
        if not isinstance(early_stop_triggered, bool):
            raise ValueError("DPO resume early_stop.triggered must be bool")
        stop_reason = early_stop_state.get("stop_reason")
        if stop_reason is not None and (not isinstance(stop_reason, str) or not stop_reason.strip()):
            raise ValueError("DPO resume early_stop.stop_reason must be a non-empty string or null")
        if not early_stop_triggered and stop_reason is not None:
            raise ValueError("DPO resume has a stop_reason without an early-stop trigger")
        if early_stop_state.get("enabled") != (args.early_stop_patience >= 0):
            raise ValueError("DPO resume early_stop.enabled differs from runtime")
        if early_stop_state.get("patience") != args.early_stop_patience:
            raise ValueError("DPO resume early_stop.patience differs from runtime")
        if early_stop_state.get("min_delta") != args.early_stop_min_delta:
            raise ValueError("DPO resume early_stop.min_delta differs from runtime")
        duplicate_early_stop = {
            "bad_evals": loop_state.get("early_stop_bad_evals"),
            "triggered": loop_state.get("early_stop_triggered"),
            "stop_reason": loop_state.get("stop_reason"),
        }
        if duplicate_early_stop != {
            "bad_evals": early_stop_bad_evals,
            "triggered": early_stop_triggered,
            "stop_reason": stop_reason,
        }:
            raise ValueError("DPO resume early-stop fields disagree between loop_state and early_stop")
        if early_stop_triggered:
            raise ValueError(
                "Cannot resume a DPO checkpoint that already terminated via early stopping; "
                "start a new lineage explicitly if further training is intended"
            )
        print0(f"Resuming DPO from completed update {start_step}")
    if start_step >= num_steps:
        raise ValueError(
            f"DPO resume step {start_step} must be below total --num-iterations/derived steps {num_steps}"
        )

    wandb_run = (
        None
        if args.run == "dummy" or not master_process
        else wandb.init(project="nanochat-dpo", name=args.run, config=user_config)
    )
    profile_path = resolve_profile_path(args.profile_jsonl, base_dir, "chat_dpo", output_dirname)
    profile = JsonlProfileWriter(
        profile_path,
        rank=ddp_rank,
        metadata={
            "phase": "chat_dpo",
            "model_tag": output_dirname,
            "device_type": device_type,
            "world_size": ddp_world_size,
            "seed": args.seed,
            "resume_from_step": start_step if args.resume else None,
            "user_config": user_config,
        },
    )
    if profile.enabled:
        print0(f"Writing training profile to: {profile.path}")
    training_started_at = time.time()


    @lru_cache(maxsize=4)
    def epoch_permutation(epoch):
        indices = list(range(len(train_data)))
        random.Random(f"nanochat-dpo:{args.seed}:{epoch}").shuffle(indices)
        return tuple(indices)


    def select_examples(dataset, step):
        if dataset is not train_data:
            raise ValueError("select_examples is reserved for the shuffled training dataset")
        global_start = step * args.examples_per_step + ddp_rank * examples_per_rank
        examples = []
        valid = []
        indices = []
        for offset in range(examples_per_rank):
            absolute_index = global_start + offset
            is_valid = absolute_index < requested_example_draws
            replay_index = absolute_index if is_valid else requested_example_draws - 1
            epoch, position = divmod(replay_index, len(dataset))
            dataset_index = epoch_permutation(epoch)[position]
            examples.append(dataset[dataset_index])
            valid.append(is_valid)
            indices.append(dataset_index)
        return examples, valid, indices


    def sync_gradients_for_clipping():
        """Average gradients once so every rank applies the same global-norm clip."""
        return average_gradients(
            policy_model.parameters(),
            world_size=ddp_world_size,
            enabled=ddp,
            strategy=args.gradient_sync,
            bucket_size_mb=args.gradient_sync_bucket_mb,
        )


    def reduce_weighted_mean(total, count):
        if count < 0:
            raise ValueError("metric count must be non-negative")
        metric_dtype = torch.float32 if device.type == "mps" else torch.float64
        packed = torch.tensor([float(total), float(count)], dtype=metric_dtype, device=device)
        if ddp:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        global_count = int(packed[1].item())
        if global_count == 0:
            raise RuntimeError("cannot reduce a metric with zero examples")
        return (packed[0] / packed[1]).item(), global_count


    def reduce_sum(value):
        metric_dtype = torch.float32 if device.type == "mps" else torch.float64
        packed = torch.tensor(float(value), dtype=metric_dtype, device=device)
        if ddp:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        return packed.item()


    def reduce_int_sum(value):
        packed = torch.tensor(int(value), dtype=torch.long, device=device)
        if ddp:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        return int(packed.item())


    @torch.no_grad()
    def evaluate_preferences(dataset, max_examples):
        if dataset is None or max_examples == 0:
            return None
        limit = len(dataset) if max_examples < 0 else min(max_examples, len(dataset))
        if limit <= 0:
            return None
        losses = []
        accuracies = []
        local_indices = shard_indices(limit, ddp_rank, ddp_world_size)
        truncated_responses = 0
        for start in range(0, len(local_indices), args.device_batch_size):
            indices = local_indices[start : start + args.device_batch_size]
            examples = [dataset[index] for index in indices]
            batch = build_preference_batch(
                tokenizer,
                examples,
                max_seq_len=args.max_seq_len,
                device=device,
                allow_response_truncation=args.allow_response_truncation,
            )
            truncated_responses += batch.truncated_response_count
            cache = val_reference_cache if dataset is val_data else None
            cached_reference = (
                (None, None)
                if cache is None
                else cache.get_many(indices, batch.example_fingerprints, device=device)
            )
            result = compute_dpo_loss(
                policy_model,
                reference_model,
                batch,
                beta=args.beta,
                label_smoothing=args.dpo_label_smoothing,
                length_normalize=args.length_normalize,
                loss_impl=args.loss_impl,
                loss_chunk_size=args.loss_chunk_size,
                reference_chosen_logps=cached_reference[0],
                reference_rejected_logps=cached_reference[1],
            )
            losses.extend(result.losses.detach().cpu().tolist())
            accuracies.extend(result.accuracy.detach().cpu().tolist())
        local_count = len(losses)
        mean_loss, global_count = reduce_weighted_mean(sum(losses), local_count)
        mean_accuracy, _ = reduce_weighted_mean(sum(accuracies), local_count)
        global_truncated = int(reduce_sum(truncated_responses))
        return {
            "loss": mean_loss,
            "accuracy": mean_accuracy,
            "count": global_count,
            "response_truncation_rate": global_truncated / (2 * global_count),
        }


    def train_microbatch(examples, valid_mask, example_indices, loss_scale=1.0):
        batch = build_preference_batch(
            tokenizer,
            examples,
            max_seq_len=args.max_seq_len,
            device=device,
            allow_response_truncation=args.allow_response_truncation,
            pinned_host_transfer=args.pinned_host_transfer,
        )
        cached_reference = (
            (None, None)
            if train_reference_cache is None
            else train_reference_cache.get_many(
                example_indices, batch.example_fingerprints, device=device
            )
        )
        result = compute_dpo_loss(
            policy_model,
            reference_model,
            batch,
            beta=args.beta,
            label_smoothing=args.dpo_label_smoothing,
            length_normalize=args.length_normalize,
            loss_impl=args.loss_impl,
            loss_chunk_size=args.loss_chunk_size,
            reference_chosen_logps=cached_reference[0],
            reference_rejected_logps=cached_reference[1],
        )
        weights = host_to_device_tensor(
            valid_mask,
            dtype=result.losses.dtype,
            device=result.losses.device,
            pin_memory=args.pinned_host_transfer,
            non_blocking=args.pinned_host_transfer,
        )
        integer_weights = host_to_device_tensor(
            valid_mask,
            dtype=torch.long,
            device=result.losses.device,
            pin_memory=args.pinned_host_transfer,
            non_blocking=args.pinned_host_transfer,
        )
        valid_count = int(weights.sum().item())
        trained_tokens = int(
            ((batch.chosen_token_counts + batch.rejected_token_counts).to(torch.long) * integer_weights)
            .sum()
            .item()
        )
        truncated_responses = int((batch.truncated_response_counts * integer_weights).sum().item())
        loss_sum = (result.losses * weights).sum()
        (loss_sum * loss_scale).backward()
        denominator = max(valid_count, 1)
        return {
            "loss": (loss_sum.detach().item() / denominator),
            "accuracy": ((result.accuracy * weights).sum().detach().item() / denominator),
            "chosen_reward": ((result.chosen_rewards * weights).sum().detach().item() / denominator),
            "rejected_reward": (
                (result.rejected_rewards * weights).sum().detach().item() / denominator
            ),
            "margin": ((result.policy_margin * weights).sum().detach().item() / denominator),
            "count": valid_count,
            "trained_tokens": trained_tokens,
            "truncated_response_count": truncated_responses,
        }


    saved_numeric_selectors = set()


    def save_dpo_checkpoint(selector, completed_updates, checkpoint_kind):
        if isinstance(selector, int) and selector in saved_numeric_selectors:
            print0(
                f"DPO checkpoint step {selector} is already committed; preserving its immutable artifacts"
            )
            return False
        save_checkpoint(
            checkpoint_dir,
            selector,
            policy_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": completed_updates,
                "phase": "chat_dpo",
                "completed_updates": completed_updates,
                "checkpoint_kind": checkpoint_kind,
                "compute_dtype": str(COMPUTE_DTYPE),
                "val_dpo_loss": last_val_loss,
                "val_preference_accuracy": last_val_accuracy,
                "min_val_dpo_loss": None if not math.isfinite(best_val_loss) else best_val_loss,
                "best_step": best_step,
                "model_config": serialize_gpt_config(policy_model.config),
                TOKENIZER_FINGERPRINT_KEY: meta[TOKENIZER_FINGERPRINT_KEY],
                "parent_checkpoint": parent_checkpoint,
                "reference_checkpoint": reference_checkpoint,
                "conversion_method": "direct_preference_optimization",
                "training_contract": dpo_training_contract,
                "user_config": user_config,
                "preference_train": os.path.abspath(args.preference_train),
                "preference_val": os.path.abspath(args.preference_val) if args.preference_val else "",
                "preference_data_identity": preference_data_identity,
                "dataloader_state_dict": {
                    "yield_index": completed_updates,
                    "resume_mode": "deterministic_replay",
                    "sampler_contract": sampler_contract,
                    "batch_size": args.examples_per_step,
                    "sequence_len": args.max_seq_len,
                    "trained_tokens": total_training_tokens_seen,
                    "trained_examples": total_training_examples_seen,
                },
                "loop_state": {
                    "completed_updates": completed_updates,
                    "best_val_loss": None if not math.isfinite(best_val_loss) else best_val_loss,
                    "best_step": best_step,
                    "last_val_loss": last_val_loss,
                    "last_val_accuracy": last_val_accuracy,
                    "early_stop_bad_evals": early_stop_bad_evals,
                    "early_stop_triggered": early_stop_triggered,
                    "stop_reason": stop_reason,
                    "total_training_tokens_seen": total_training_tokens_seen,
                    "total_training_examples_seen": total_training_examples_seen,
                },
                "early_stop": {
                    "enabled": args.early_stop_patience >= 0,
                    "patience": args.early_stop_patience,
                    "min_delta": args.early_stop_min_delta,
                    "bad_evals": early_stop_bad_evals,
                    "triggered": early_stop_triggered,
                    "stop_reason": stop_reason,
                },
            },
            rank=ddp_rank,
        )
        if isinstance(selector, int):
            saved_numeric_selectors.add(selector)
        print0(f"Saved DPO {checkpoint_kind} checkpoint to {checkpoint_dir}")
        return True


    def has_nonfinite_grad():
        return nonfinite_grad_flag(policy_model.parameters(), device=device)


    def run_validation(completed_updates, *, final=False):
        global best_val_loss, best_step, last_val_loss, last_val_accuracy
        global early_stop_bad_evals, early_stop_triggered, stop_reason
        policy_model.eval()
        metrics = evaluate_preferences(val_data, args.eval_examples)
        if metrics is None:
            return False
        last_val_loss = metrics["loss"]
        last_val_accuracy = metrics["accuracy"]
        prefix = "Final step" if final else "Step"
        print0(
            f"{prefix} {completed_updates}/{num_steps} | val_dpo_loss={metrics['loss']:.6f} "
            f"| val_pref_acc={metrics['accuracy']:.4f} "
            f"| val_response_truncation_rate={metrics['response_truncation_rate']:.2%}"
        )
        if (
            isinstance(early_stop_bad_evals, bool)
            or not isinstance(early_stop_bad_evals, int)
            or early_stop_bad_evals < 0
        ):
            raise RuntimeError("DPO early-stop bad-eval counter is invalid")
        decision = update_min_metric(
            metrics["loss"],
            completed_updates,
            best_value=best_val_loss,
            best_step=best_step,
            bad_evals=early_stop_bad_evals,
            patience=args.early_stop_patience,
            min_delta=args.early_stop_min_delta,
        )
        best_val_loss = decision.best_value
        best_step = decision.best_step
        early_stop_bad_evals = decision.bad_evals
        if wandb_run is not None:
            wandb_run.log(
                {
                    "step": completed_updates,
                    "val_dpo_loss": metrics["loss"],
                    "val_pref_acc": metrics["accuracy"],
                    "val_response_truncation_rate": metrics["response_truncation_rate"],
                    "val_best_dpo_loss": best_val_loss,
                    "val_best_step": best_step,
                    "early_stop_bad_evals": early_stop_bad_evals,
                }
            )
        profile.write(
            "eval",
            step=completed_updates,
            val_dpo_loss=metrics["loss"],
            val_preference_accuracy=metrics["accuracy"],
            val_response_truncation_rate=metrics["response_truncation_rate"],
            best_val_dpo_loss=best_val_loss,
            best_step=best_step,
            early_stop_bad_evals=early_stop_bad_evals,
            early_stop_triggered=early_stop_triggered,
            final=final,
        )
        should_stop = not final and decision.should_stop
        if should_stop:
            early_stop_triggered = True
            stop_reason = (
                f"validation DPO loss did not improve by >= {args.early_stop_min_delta:g} "
                f"for {early_stop_bad_evals} eval checks"
            )
        if decision.exact_improved and args.save_best_checkpoint and completed_updates > 0:
            save_dpo_checkpoint("best", completed_updates, "best")
            print0(
                f"Saved new DPO best checkpoint at step {completed_updates} "
                f"(val loss {best_val_loss:.6f})"
            )
        if args.early_stop_patience >= 0 and not decision.meaningful_improved and completed_updates > 0:
            print0(
                f"DPO early-stop watch: {early_stop_bad_evals}/{args.early_stop_patience} "
                f"evals without val loss improvement >= {args.early_stop_min_delta:g}"
            )
        if should_stop:
            print0(f"DPO early stopping triggered at step {completed_updates}: {stop_reason}")
            return True
        return False


    completed_updates = start_step
    last_eval_step = None
    if start_step == 0 and val_data is not None and args.eval_every > 0:
        last_eval_step = 0
        run_validation(0)

    for step in range(start_step, num_steps):
        step_started_at = time.time()

        policy_model.train()
        policy_model.zero_grad(set_to_none=True)
        examples, valid_examples, example_indices = select_examples(train_data, step)
        valid_count_tensor = torch.tensor(sum(valid_examples), dtype=torch.float32, device=device)
        if ddp:
            dist.all_reduce(valid_count_tensor, op=dist.ReduceOp.SUM)
        global_valid_examples = int(valid_count_tensor.item())
        if global_valid_examples <= 0:
            raise RuntimeError("DPO optimizer step contains no valid preference examples")
        micro_metrics = []
        for start in range(0, len(examples), args.device_batch_size):
            micro = examples[start : start + args.device_batch_size]
            micro_valid = valid_examples[start : start + args.device_batch_size]
            micro_indices = example_indices[start : start + args.device_batch_size]
            # Scaling each local sum by world_size/global_count yields the exact
            # global valid-example mean: Muon averages inside step(), while
            # standard AdamW is explicitly averaged below.
            scale = ddp_world_size / global_valid_examples
            metrics = train_microbatch(micro, micro_valid, micro_indices, loss_scale=scale)
            micro_metrics.append(metrics)

        found_nonfinite = all_ranks_nonfinite(
            any(not math.isfinite(item["loss"]) for item in micro_metrics) or has_nonfinite_grad(),
            device=device,
            distributed=ddp,
        )
        if found_nonfinite:
            raise FloatingPointError(f"non-finite DPO loss/gradient synchronized at step {step}")

        gradients_are_synchronized = ddp and (args.grad_clip_norm > 0 or args.optimizer_impl == "adamw")
        if gradients_are_synchronized:
            sync_gradients_for_clipping()
        grad_norm = None
        if args.grad_clip_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                policy_model.parameters(), args.grad_clip_norm
            ).item()
        if args.optimizer_impl == "adamw":
            optimizer.step()
        else:
            optimizer.step(gradients_are_synchronized=gradients_are_synchronized)

        local_count = sum(item["count"] for item in micro_metrics)
        metric_keys = ("loss", "accuracy", "chosen_reward", "rejected_reward", "margin")
        mean_metrics = {}
        global_count = None
        for key in metric_keys:
            mean_metrics[key], reduced_count = reduce_weighted_mean(
                sum(item[key] * item["count"] for item in micro_metrics),
                local_count,
            )
            global_count = reduced_count if global_count is None else global_count
        if isinstance(global_count, bool) or not isinstance(global_count, int) or global_count <= 0:
            raise RuntimeError("DPO metric reduction produced no global examples")
        global_truncated = reduce_int_sum(
            sum(item["truncated_response_count"] for item in micro_metrics)
        )
        truncation_rate = global_truncated / (2 * global_count)
        global_trained_tokens = reduce_int_sum(sum(item["trained_tokens"] for item in micro_metrics))
        total_training_tokens_seen += global_trained_tokens
        total_training_examples_seen += global_count
        completed_steps = step + 1
        completed_updates = completed_steps
        log_payload = {
            "step": completed_steps,
            "dpo_loss": mean_metrics["loss"],
            "preference_accuracy": mean_metrics["accuracy"],
            "chosen_reward": mean_metrics["chosen_reward"],
            "rejected_reward": mean_metrics["rejected_reward"],
            "policy_margin": mean_metrics["margin"],
            "response_truncation_rate": truncation_rate,
        }
        if grad_norm is not None:
            log_payload["grad_norm"] = grad_norm
        if wandb_run is not None:
            wandb_run.log(log_payload)
        step_elapsed = time.time() - step_started_at
        if profile.should_log(
            completed_steps, args.profile_every, last_step=completed_steps == num_steps
        ):
            profile.write(
                "train",
                step=completed_steps,
                num_steps=num_steps,
                dpo_loss=mean_metrics["loss"],
                preference_accuracy=mean_metrics["accuracy"],
                chosen_reward=mean_metrics["chosen_reward"],
                rejected_reward=mean_metrics["rejected_reward"],
                policy_margin=mean_metrics["margin"],
                response_truncation_rate=truncation_rate,
                grad_norm=grad_norm,
                trained_tokens=global_trained_tokens,
                trained_examples=global_count,
                total_training_tokens_seen=total_training_tokens_seen,
                total_training_examples_seen=total_training_examples_seen,
                step_time_sec=step_elapsed,
                examples_per_sec=global_count / step_elapsed if step_elapsed > 0 else 0.0,
                tokens_per_sec=global_trained_tokens / step_elapsed if step_elapsed > 0 else 0.0,
            )
        print0(
            f"Step {completed_steps}/{num_steps} | dpo_loss={mean_metrics['loss']:.6f} "
            f"| pref_acc={mean_metrics['accuracy']:.4f} "
            f"| chosen_reward={mean_metrics['chosen_reward']:.4f} "
            f"| rejected_reward={mean_metrics['rejected_reward']:.4f} "
            f"| response_truncation_rate={truncation_rate:.2%}"
        )

        should_stop_after_eval = False
        if (
            val_data is not None
            and args.eval_every > 0
            and (completed_steps == num_steps or completed_steps % args.eval_every == 0)
        ):
            last_eval_step = completed_steps
            should_stop_after_eval = run_validation(
                completed_steps,
                final=completed_steps == num_steps,
            )

        # Validation and early-stop state must be finalized before the immutable
        # numeric generation is committed. Otherwise save_every==eval_every can
        # leave a resumable checkpoint with the pre-validation counter state.
        should_save = (
            completed_steps == num_steps
            or should_stop_after_eval
            or (args.save_every > 0 and completed_steps % args.save_every == 0)
        )
        if should_save:
            save_dpo_checkpoint(
                completed_steps,
                completed_steps,
                (
                    "last"
                    if completed_steps == num_steps
                    else "early_stop"
                    if should_stop_after_eval
                    else "periodic"
                ),
            )
        if should_stop_after_eval:
            break

    if (
        not early_stop_triggered
        and val_data is not None
        and args.eval_every > 0
        and last_eval_step != completed_updates
    ):
        run_validation(completed_updates, final=True)

    if wandb_run is not None:
        wandb_run.finish()
    profile.close(
        completed_updates=completed_updates,
        num_steps=num_steps,
        total_training_time=time.time() - training_started_at,
        early_stop_triggered=early_stop_triggered,
        stop_reason=stop_reason,
        best_step=best_step,
        best_val_dpo_loss=None if not math.isfinite(best_val_loss) else best_val_loss,
    )
    compute_cleanup()
