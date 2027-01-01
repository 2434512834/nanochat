"""
Reinforcement learning on GSM8K via "GRPO".

I put GRPO in quotes because we actually end up with something a lot
simpler and more similar to just REINFORCE:

1) Delete trust region, so there is no KL regularization to a reference model
2) We are on policy, so there's no need for PPO ratio+clip.
3) We use DAPO style normalization that is token-level, not sequence-level.
4) Center rewards by default. --advantage also supports group normalization and RLOO.

For local online tasks use python -m scripts.chat_rl --multi-task --help (RLVR stage arguments).

1 GPU:
python -m scripts.chat_rl

8 GPUs:
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl -- --run=default
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
import math
import time
import re
import sys
from pathlib import Path
from nanochat.training_routes.decay import lr_number, scaled_lr
if __name__ == "__main__" and "--multi-task" in sys.argv[1:]:
    from scripts.stage_train import main as train_verified
    sys.argv.remove("--multi-task")
    sys.argv.insert(1, "--verifier=mixed")
    train_verified("rlvr")
    raise SystemExit(0)

import wandb
import torch
import torch.distributed as dist
from nanochat.common import (print0, get_base_dir, DummyWandb, autodetect_device_type,
                             resolve_precision_policy, apply_precision_policy, saved_fp32_matmul_mode)
from nanochat.checkpoint_manager import (CHECKPOINT_FAMILIES, save_checkpoint, load_model, load_optimizer_checkpoint,
                                         optimizer_restore_guard, publish_checkpoint_labels, tokenizer_sha256)
from nanochat.engine import Engine
from nanochat.cooperative_stop import StopSignals, stop_requested_across_ranks
from nanochat.run_identity import RunRecorder, fingerprint_manifested_parquet, local_device_topology, record_run_event
from nanochat.offline import offline_enabled, preflight_offline
from nanochat.context_policy import render_completion_prompt
from nanochat.training_generation import (
    add_training_cache_argument, positive_int, resolve_training_cache, training_context, training_generation,
)
from nanochat.runtime_consistency import validate_runtime_signature
from scripts.training_cli import add_fp32_matmul_options, cli_supplied
from nanochat.flash_attention import ATTENTION_BACKENDS, add_attention_backend_argument
from nanochat.training_config import validate_distributed_launch
from nanochat.training.dispatcher import create_engine
from scripts.chat_sft_core import split_task_holdout
from nanochat.training_routes.experts import finish_routing
from scripts.chat_rl_config import validate_optimizer_lrs, validate_sampling_config, validate_runtime_config
from scripts.chat_rl_rollout import policy_logp, tensorize_rollouts
from scripts.chat_rl_diagnostics import (
    ActionTrace, PolicyAudit, WindowStats, classify_failure, reduce_action_stats, score_group,
    validate_rank_settings,
)
from scripts.chat_rl_state import (
    RL_RESUME_VERSION, capture_training_rng, restore_training_rng,
    capture_parameter_samples, capture_policy_logits, derive_rollout_seed,
    example_index, full_policy_kl, parameter_sample_update_ratio,
    partition_view_fingerprint, policy_probe_hash, update_decision,
    validate_resume_state, verify_sft_validation_partition, verify_stage_partition,
    parse_resume_launch_hint,
)
from eval.gsm8k import GSM8K
from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding, require_training_chat_binding

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Reinforcement learning on GSM8K",
                                 allow_abbrev="--require-explicit-source" not in sys.argv[1:])
add_attention_backend_argument(parser, training=True)
from nanochat.gpu_profiles import cli, detect, attention as gpu_attention
cli.add_gpu_model(parser)
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--training-mode", choices=("auto", "single", "multi"), default="auto",
                    help="select direct single-device or torchrun multi-device runtime")
parser.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float32"),
                    default=os.getenv("NANOCHAT_TRAIN_DTYPE"))
add_fp32_matmul_options(parser)
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
parser.add_argument("--resume-from-step", type=int, default=-1,
                    help="resume an exact RL checkpoint step (-1 starts from SFT)")
parser.add_argument("--require-explicit-source", action="store_true", help=argparse.SUPPRESS)
# Training horizon
parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over GSM8K")
# Batch sizes / sampling
parser.add_argument("--device-batch-size", type=int, default=8, help="max batch size per forward pass")
parser.add_argument("--examples-per-step", type=int, default=None, help="global prompts per update (default: one per rank)")
parser.add_argument("--num-samples", type=int, default=None, help="samples per prompt (default: one device batch, minimum 2)")
# Generation
parser.add_argument("--max-new-tokens", type=positive_int, default=256,
                    help="Training rollout budget per sample")
parser.add_argument("--rollout-context-len", type=positive_int)
parser.add_argument("--eval-context-len", type=positive_int)
add_training_cache_argument(parser, "rollout")
add_training_cache_argument(parser, "eval")
parser.add_argument("--eval-max-new-tokens", type=positive_int, help="Defaults to the rollout token budget")
parser.add_argument("--eval-temperature", type=float, default=1.0)
parser.add_argument("--eval-top-k", type=int, default=50)
parser.add_argument("--eval-seed", type=int, default=42)
parser.add_argument("--eval-tools", choices=("off", "calculator"), help="Defaults to the rollout tools")
parser.add_argument("--tools", choices=("off", "calculator"), default="off")
parser.set_defaults(temperature=1.0, top_k=0)
parser.add_argument("--sampling-base-seed", type=int, default=42,
                    help="base seed for versioned deterministic rollout seed derivation")
# Optimization
parser.add_argument("--embedding-lr", type=lr_number, default=0.2, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=lr_number, default=0.004, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--matrix-lr", type=lr_number, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for Muon matrix parameters")
parser.add_argument("--adamw-weight-decay", type=float, default=None,
                    help="override AdamW weight decay for all groups (default: model group defaults)")
parser.add_argument("--init-lr-frac", type=lr_number, default=0.05, help="positive initial LR fraction of base LR")
# Evaluation / checkpointing
parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
parser.add_argument("--eval-samples", type=int, help="fixed pass@k sample count up to device batch size")
parser.add_argument("--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation")
parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
parser.add_argument("--policy-probe-every", type=int, default=60,
                    help="successful updates between fixed-policy diagnostics")
parser.add_argument("--policy-probe-examples", type=int, default=2,
                    help="number of fixed validation prompts for policy diagnostics")
parser.add_argument("--audit-logp", action="store_true",
                    help="Compare sampled and training logp using the existing training forward")
parser.add_argument("--audit-logp-update", action="store_true",
                    help="Replay the microbatch in eval mode before and after the update (requires --audit-logp)")
parser.add_argument("--audit-trajectories", action="store_true",
                    help="Write local per-rank response text, token IDs, masks and scores for offline review")
parser.add_argument("--max-no-signal-windows", type=int, default=16,
                    help="abort after this many consecutive rollout windows without mixed rewards")
parser.add_argument("--init-source", choices=("sft", "dpo", "distill"), default="sft")
from nanochat.training_routes.advantages import group_advantages
parser.add_argument("--advantage", choices=("center", "grpo", "rloo"), default="center")
parser.add_argument("--rl-active-only", action="store_true",
                    help="Project sampled action positions only, using full-vocabulary sparse LM head CE")
from scripts.optimization_profile import add_stage_budget, stage_budget
add_stage_budget(parser)
parser.add_argument("--continual-config")
from nanochat.gpu_profiles.execution_mode import add_execution_mode, model_execution, resolve_execution_args
parser.add_argument("--cuda-graph", choices=("on", "off"), default="on")
add_execution_mode(parser)
parser.add_argument("--resume", action="store_true", help="Recover exactly one verified RL run")
parser.add_argument("--run-id", help="Select a specific RL run when using --resume")
parser.add_argument("--strict-data-isolation", action="store_true")
args = parser.parse_args()
if args.strict_data_isolation or os.getenv("NANOCHAT_STRICT_DATA_ISOLATION") == "1":
    parser.error("Strict data isolation requires registered RL data and checkpoint ancestry. Use scripts.rlvr.")
try:
    resolve_execution_args(args)
except ValueError as error:
    parser.error(str(error))
if args.run_id is not None and not args.resume:
    parser.error("--run-id requires --resume")
if args.resume and cli_supplied("model_step"):
    parser.error("--model-step selects a fresh RL source; use --resume-from-step with --resume")
if not args.resume and args.resume_from_step < 0 and args.init_source != "sft" and (not args.model_tag or args.model_step is None):
    parser.error("post-training initialization requires --model-tag and --model-step")
if args.require_explicit_source and not args.resume:
    if not args.model_tag or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.model_tag):
        parser.error("Explicit-source RL requires an explicit --model-tag for the selected run")
    if cli_supplied("model_step") == cli_supplied("resume_from_step"):
        parser.error("Explicit-source RL requires exactly one of --model-step or --resume-from-step")
    source_step = args.resume_from_step if cli_supplied("resume_from_step") else args.model_step
    if source_step is None or source_step < 0:
        parser.error("Explicit-source RL requires a nonnegative checkpoint step")

if args.resume_from_step < -1 or (not args.resume and args.resume_from_step >= 0 and args.model_tag is None):
    parser.error("--resume-from-step must be -1 or require --model-tag")
if args.sampling_base_seed < 0 or args.policy_probe_every < 1 or args.policy_probe_examples < 1:
    parser.error("RL sampling seed and policy-probe settings are invalid")
from nanochat.run_manager import prepare_training_run, record_lock_owner, validate_selected_checkpoint
rl_root = Path(get_base_dir()) / "chatrl_checkpoints"
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
if device_type not in ("cuda", "cpu", "mps"):
    parser.error("--device-type must be cuda, cpu, or mps")
try:
    training_engine = create_engine(
        args.training_mode, environ=os.environ, device_type=device_type,
        cuda_device_count=torch.cuda.device_count() if device_type == "cuda" else None,
        distributed_initialized=dist.is_initialized())
except ValueError as error:
    parser.error(str(error))
selected_run = None
training_lock = None
# Keep ownership through validation, updates and final publication, even on in-process retries.
try:
    if args.resume:
        try:
            validate_distributed_launch(os.environ, device_type)
        except ValueError as error:
            parser.error(str(error))
        ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = training_engine.initialize()
        selected_run, selection_error, training_lock = prepare_training_run(
            rl_root, "rl", rank=ddp_rank, distributed=ddp, resume=True, run_id=args.run_id,
            step=None if args.resume_from_step < 0 else args.resume_from_step, model_tag=args.model_tag,
        )
        if selection_error:
            parser.error(selection_error)
        args.model_tag = selected_run["model_tag"]
        args.resume_from_step = selected_run["checkpoint_step"]
    if args.resume_from_step >= 0:
        # Use the requested checkpoint's actual policy to bind the device/backend
        # before loading weights. The verified loader below remains authoritative.
        metadata_path = (Path(get_base_dir()) / "chatrl_checkpoints" / args.model_tag
                         / f"meta_{args.resume_from_step:06d}.json")
        try:
            metadata_hint = json.loads(metadata_path.read_text(encoding="utf-8"))
            saved_policy_hint, saved_rl_hint = parse_resume_launch_hint(metadata_hint)
            saved_matmul_mode = saved_fp32_matmul_mode(saved_policy_hint)
        except (OSError, ValueError) as error:
            parser.error(f"cannot read RL resume metadata: {error}")
        if args.compute_dtype is None:
            args.compute_dtype = saved_policy_hint.get("compute_dtype")
        if not cli_supplied("strict_fp32"):
            args.strict_fp32 = saved_policy_hint.get("strict_fp32", False)
        if args.fp32_matmul_mode is None:
            args.fp32_matmul_mode = saved_matmul_mode
        if args.attention_backend is None:
            args.attention_backend = saved_rl_hint.get("attention_backend")
    if args.resume_from_step < 0:
        # Resume validates both dimensions together after restoring the frozen config.
        if args.num_samples is None:
            args.num_samples = args.device_batch_size
        try:
            num_sampling_steps = validate_sampling_config(args.num_samples, args.device_batch_size)
        except ValueError as error:
            parser.error(str(error))
    # -----------------------------------------------------------------------------

    # Init compute/precision
    try:
        world_size = validate_distributed_launch(os.environ, device_type)
        if args.examples_per_step is None:
            args.examples_per_step = world_size
        validate_runtime_config(args, world_size)
    except ValueError as error:
        parser.error(str(error))
    requested_backend = args.attention_backend or os.getenv("NANOCHAT_TRAIN_ATTENTION_BACKEND")
    if requested_backend is not None and requested_backend not in ATTENTION_BACKENDS:
        parser.error(f"attention backend must be one of {', '.join(ATTENTION_BACKENDS)}")
    if requested_backend not in (None, "auto", "sdpa") and device_type != "cuda":
        parser.error(f"attention backend {requested_backend} requires CUDA")
    if offline_enabled():
        offline_base = Path(get_base_dir())
        offline_model_paths = []
        if args.resume_from_step >= 0:
            source_dir = offline_base / "chatrl_checkpoints" / args.model_tag
            label = f"{args.resume_from_step:06d}"
            offline_model_paths = [source_dir / f"meta_{label}.json",
                                   source_dir / f"model_{label}.pt"]
            offline_model_paths.extend(source_dir / f"optim_{label}_rank{rank}.pt"
                                       for rank in range(world_size))
        elif args.model_tag is not None and args.model_step is not None:
            source_dir = offline_base / CHECKPOINT_FAMILIES[args.init_source] / args.model_tag
            label = f"{args.model_step:06d}"
            offline_model_paths = [source_dir / f"meta_{label}.json",
                                   source_dir / f"model_{label}.pt"]
        missing = preflight_offline(
            model_paths=offline_model_paths,
            task_caches=(("openai/gsm8k", "main", "train"),),
            attention_backend=requested_backend, base_dir=offline_base,
        )
        if missing:
            parser.error("Offline resources are missing:\n" + "\n".join(missing))
    if not args.resume:
        ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = training_engine.initialize()
    gpu_profile = detect.select(args, device, parser)
    guard = stage_budget(args, ddp_world_size)
    try:
        precision = resolve_precision_policy(
            device, args.compute_dtype or "auto", strict_fp32=args.strict_fp32,
            fp32_matmul_mode=args.fp32_matmul_mode,
        )
        apply_precision_policy(precision)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if requested_backend in ("fa2", "fa2-torch", "fa3") and precision.dtype != torch.bfloat16:
        parser.error(f"attention backend {requested_backend} requires BF16 compute dtype")
    if requested_backend == "fa3" and precision.dtype != torch.bfloat16:
        parser.error("attention backend fa3 requires BF16 compute dtype")
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.

    # Init model and tokenizer
    resuming = args.resume_from_step >= 0
    explicit_precision = args.compute_dtype is not None or args.strict_fp32 or args.fp32_matmul_mode is not None
    model, tokenizer, meta = load_model(
        "rl" if resuming else args.init_source, device, phase="train", model_tag=args.model_tag,
        step=args.resume_from_step if resuming else args.model_step,
        attention_backend=requested_backend,
        precision_policy=precision if explicit_precision else None,
        **gpu_attention.stage_selector(gpu_profile, requested_backend),
    )
    if selected_run:
        with optimizer_restore_guard("RL checkpoint selection"):
            validate_selected_checkpoint(selected_run, meta)
    else:
        _, lock_error, training_lock = prepare_training_run(
            rl_root, "rl", rank=ddp_rank, distributed=ddp, resume=False, run_id=None,
            step=args.resume_from_step if resuming else None,
            model_tag=args.model_tag, default_tag=f"d{model.config.n_layer}",
        )
        if lock_error:
            parser.error(lock_error)
    saved_rl_resume = meta.get("rl_resume") if resuming else None
    chat_binding = chat_resume_binding(tokenizer_sha256(tokenizer))
    source_state = "sft_resume" if args.init_source == "sft" else "stage_training"
    require_training_chat_binding(meta, "rl_resume" if resuming else source_state,
                                  chat_binding["tokenizer_sha256"])
    # Keep the RL initialization source stable across attempts. A newly loaded
    # SFT/DPO/distill checkpoint may itself name an earlier training stage.
    source_checkpoint_id = meta.get("source_checkpoint_id") if resuming else meta["checkpoint_id"]
    if not isinstance(source_checkpoint_id, str) or not source_checkpoint_id.strip():
        raise ValueError("Missing RL source checkpoint ID")
    if resuming:
        if not isinstance(saved_rl_resume, dict):
            raise ValueError("RL checkpoint is model-only and cannot be resumed exactly")
        saved_config = saved_rl_resume.get("config")
        if not isinstance(saved_config, dict):
            raise ValueError("RL checkpoint has no frozen training configuration")
        if "tools" in saved_config and saved_config["tools"] not in ("off", "calculator"):
            raise ValueError("Invalid RL checkpoint tools setting")
        # Earlier checkpoints used the rollout budget and tools for validation.
        saved_config = {
            "audit_logp_update": saved_config.get("audit_logp", False),
            "rl_active_only": False,
            "advantage": "center", "audit_logp": False, "rollout_context_len": None, "eval_context_len": None,
            "eval_max_new_tokens": saved_config.get("max_new_tokens"), "eval_temperature": 1.0,
            "eval_top_k": 50, "eval_seed": 42, "eval_tools": saved_config.get("tools"),
            **saved_config,
        }
        if type(saved_config["rl_active_only"]) is not bool:
            raise ValueError("Invalid RL checkpoint rl_active_only setting")
        frozen_options = (
            "advantage", "audit_logp", "audit_logp_update", "rl_active_only",
            "tools",
            "num_epochs", "device_batch_size", "examples_per_step", "num_samples",
            "max_new_tokens", "temperature", "top_k", "sampling_base_seed",
            "rollout_context_len", "eval_context_len", "eval_max_new_tokens",
            "eval_temperature", "eval_top_k", "eval_seed", "eval_tools",
            "embedding_lr", "unembedding_lr", "matrix_lr", "weight_decay",
            "init_lr_frac", "eval_every", "eval_examples", "save_every",
            "policy_probe_every", "policy_probe_examples", "max_no_signal_windows",
        )
        saved_source = saved_config.get("init_source", "sft")
        if cli_supplied("init_source") and args.init_source != saved_source:
            parser.error("--init-source conflicts with the RL checkpoint")
        args.init_source = saved_source
        for option in frozen_options:
            if option not in saved_config:
                raise ValueError(f"RL checkpoint is missing frozen option {option}")
            saved_value = saved_config[option]
            if cli_supplied(option) and getattr(args, option) != saved_value:
                parser.error(f"--{option.replace('_', '-')} conflicts with the RL checkpoint")
            setattr(args, option, saved_value)
        for option in ("model_step", "compute_dtype", "strict_fp32", "attention_backend", "adamw_weight_decay"):
            saved_value = saved_config.get(option)
            if cli_supplied(option) and getattr(args, option) != saved_value:
                parser.error(f"--{option.replace('_', '-')} conflicts with the RL checkpoint")
            setattr(args, option, saved_value)
        validate_runtime_config(args, ddp_world_size)
        if (saved_rl_resume.get("compute_dtype") != str(model.cos.dtype)
                or saved_rl_resume.get("attention_backend") != model.attention_backend
                or saved_rl_resume.get("world_size") != ddp_world_size
                or saved_rl_resume.get("device_type") != device.type
                or saved_rl_resume.get("base_seed") != args.sampling_base_seed):
            raise ValueError("RL checkpoint precision, backend, device, world size or seed changed")
        num_sampling_steps = validate_sampling_config(args.num_samples, args.device_batch_size)
        validate_runtime_config(args, ddp_world_size)
    if not explicit_precision:
        effective_policy = meta["effective_precision_policy"]
        precision = resolve_precision_policy(
            device, effective_policy["compute_dtype"],
            strict_fp32=effective_policy["strict_fp32"],
            fp32_matmul_mode=saved_fp32_matmul_mode(effective_policy),
        )
    args.fp32_matmul_mode = precision.fp32_matmul_mode
    if resuming:
        saved_samples = saved_config.get("eval_samples", args.device_batch_size)
        if args.eval_samples is not None and args.eval_samples != saved_samples:
            parser.error("--eval-samples conflicts with the RL checkpoint")
        args.eval_samples = saved_samples
    if args.eval_samples is None:
        args.eval_samples = args.device_batch_size
    if not 1 <= args.eval_samples <= args.device_batch_size:
        parser.error("--eval-samples must be between 1 and device batch size")
    if args.audit_logp_update and not args.audit_logp:
        parser.error("--audit-logp-update requires --audit-logp")
    if args.eval_max_new_tokens is None:
        args.eval_max_new_tokens = args.max_new_tokens
    if args.eval_tools is None:
        args.eval_tools = args.tools
    eval_settings = training_generation(args, "eval")
    rollout_policy = training_context(model.config, args.rollout_context_len)
    eval_policy = training_context(model.config, args.eval_context_len)
    rollout_paged_cache = resolve_training_cache(args, "rollout", model, meta, resuming=resuming)
    eval_paged_cache = resolve_training_cache(args, "eval", model, meta, resuming=resuming)
    user_config = vars(args).copy()
    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-rl", name=args.run, config=user_config)
    model.eval()
    validate_runtime_signature({
        "compute_dtype": str(precision.dtype),
        "strict_fp32": precision.strict_fp32,
        "tf32_enabled": precision.tf32_enabled,
        "attention_backend": model.attention_backend,
        "fp8_recipe": None,
    }, world_size=ddp_world_size, label="RL runtime")
    if ddp:
        validate_rank_settings(args)
    engine = Engine(model, tokenizer, rollout_policy, qsa_paged_cache=rollout_paged_cache)
    eval_engine = Engine(model, tokenizer, eval_policy, qsa_paged_cache=eval_paged_cache)

    # -----------------------------------------------------------------------------
    # Rollout / sampling generator loop that yields batches of examples for training

    train_task, val_task, gsm_boundary = split_task_holdout(
        GSM8K(subset="main", split="train"), max_holdout=420,
    )
    source_data_fingerprint = fingerprint_manifested_parquet(
        Path(get_base_dir()) / "task_data" / "openai--gsm8k" / "main" / "train" / "manifest.json"
    )
    validation_partition = {
        "version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
        "gsm8k": {"source_split": "train", "source_size": len(train_task) + len(val_task),
                  "train_stop": gsm_boundary, "dev_start": gsm_boundary,
                  "dev_size": len(val_task), "source_fingerprint": source_data_fingerprint},
    }
    user_config["validation_partition"] = validation_partition
    if not use_dummy_wandb:
        wandb_run.config.update({"validation_partition": validation_partition}, allow_val_change=True)
    num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs
    if num_steps <= 0:
        parser.error("RL schedule has zero updates; reduce --examples-per-step or increase --num-epochs")
    print0(f"Calculated number of steps: {num_steps}")
    print0(f"GSM8K dev holdout: {len(val_task)} rows from train indices "
           f"[{gsm_boundary}, {len(train_task) + len(val_task)})")

    examples_per_rank = args.examples_per_step // ddp_world_size
    train_data_fingerprint = partition_view_fingerprint(
        source_data_fingerprint, validation_partition, "train",
    )
    dev_data_fingerprint = partition_view_fingerprint(
        source_data_fingerprint, validation_partition, "dev",
    )
    if resuming:
        eval_fingerprint_lineage_verified = validate_resume_state(
            saved_rl_resume, step=args.resume_from_step, world_size=ddp_world_size,
            num_attempts=num_steps, examples_per_rank=examples_per_rank,
            data_fingerprint=train_data_fingerprint,
            eval_data_fingerprint=dev_data_fingerprint,
            validation_partition=validation_partition,
        )
        source_sft_partition = saved_rl_resume["source_sft_partition"]
        local_resume_state = saved_rl_resume["rank_states"][ddp_rank]
        attempt_start = saved_rl_resume["attempt_step"]
        successful_update_step = saved_rl_resume["successful_update_step"]
        local_example_cursor = local_resume_state["local_example_cursor"]
        if (attempt_start == num_steps
                and saved_rl_resume.get("no_signal_windows", 0) >= args.max_no_signal_windows):
            raise RuntimeError("RL stopped at its final attempt with no learning signal")
    else:
        if args.init_source == "sft":
            source_sft_partition = verify_sft_validation_partition(meta, validation_partition)
        else:
            source_sft_partition = verify_stage_partition(meta, args.init_source, validation_partition, val_task)
        attempt_start = successful_update_step = local_example_cursor = 0
        eval_fingerprint_lineage_verified = True

    @torch.no_grad()
    def get_batch(start_cursor):
        assistant_end = tokenizer.encode_special("<|assistant_end|>") # ok to use this token, it's only for padding and isn't used in the loss.
        from nanochat.stage_prefetch import Transfer, batches
        transfer = Transfer(device)

        def prompts():
            for cursor in range(start_cursor, num_steps * examples_per_rank):
                idx = example_index(ddp_rank, ddp_world_size, len(train_task), cursor)
                item = train_task[idx]
                prompt = render_completion_prompt(
                    tokenizer, item, rollout_policy, model=model,
                    max_new_tokens=args.max_new_tokens, label=f"RL train example {idx}",
                )
                yield (cursor + 1, idx, item, prompt), None

        # Never generate future trajectories against a stale policy.
        for (cursor, example_idx, conversation, tokens), _ in batches(prompts(), device):
            prefix_length = len(tokens)

            # Generate num_samples samples using batched generation, use loop to avoid OOMs
            model.eval() # ensure the model is in eval mode
            generated_token_sequences = []
            rollout_metadata = []
            for sampling_step in range(num_sampling_steps):
                trace = ActionTrace(args.device_batch_size) if audit_due and action_audit.batch is None else None
                seed = derive_rollout_seed(args.sampling_base_seed, attempt_step,
                                           example_idx, sampling_step)
                generated_token_sequences_batch, _, metadata_batch = engine.generate_batch(
                    tokens,
                    num_samples=args.device_batch_size,
                    max_tokens=args.max_new_tokens,
                    enable_tools=args.tools == "calculator",
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=seed, # must make sure to change the seed for each sampling step
                    return_metadata=True,
                    **({"action_logp_observer": trace} if trace is not None else {}),
                )
                if trace is not None:
                    trace.attach(metadata_batch)
                generated_token_sequences.extend(generated_token_sequences_batch)
                rollout_metadata.extend(metadata_batch)

            try:
                if len(rollout_metadata) != args.num_samples:
                    raise ValueError("wrong number of trajectories")
                _, inputs, targets = tensorize_rollouts(tokens, rollout_metadata, assistant_end, device, transfer=transfer)
            except Exception as error:
                raise RuntimeError(f"trajectory/{classify_failure(error)} example={example_idx}: {error}") from error
            try:
                rewards = score_group(train_task, conversation, tokenizer, generated_token_sequences,
                                      prefix_length, rollout_metadata, keep_text=args.audit_trajectories)
            except Exception as error:
                raise RuntimeError(f"reward_parser_error/{classify_failure(error)} example={example_idx}: {error}") from error
            if args.audit_trajectories:
                directory = Path(checkpoint_dir) / "run_records" / run_identity["run_id"] / run_identity["attempt_id"]
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / f"trajectories_rank{ddp_rank}.jsonl").open("a", encoding="utf-8") as stream:
                    group = dict(attempt=attempt_step, rank=ddp_rank, example=example_idx, cursor=cursor - 1,
                                 budget=args.max_new_tokens, prompt_tokens=tokens, rows=rollout_metadata)
                    stream.write(json.dumps(group, ensure_ascii=False, allow_nan=False) + "\n")
            rewards = transfer.stage(torch.tensor(rewards, dtype=torch.float))
            # Use one group per prompt.
            advantages = group_advantages(rewards, args.advantage)
            # yield inputs/targets as (B, T) of ids and rewards as (B,) of floats
            yield generated_token_sequences, inputs, targets, rewards, advantages, rollout_metadata

    # -----------------------------------------------------------------------------
    # Simple evaluation loop for GSM8K pass@k
    from eval.gsm8k import run_gsm8k_eval

    # -----------------------------------------------------------------------------
    # Training loop

    # Init the optimizer
    from nanochat.gpt_compile import compiler_activity
    from nanochat.gpu_profiles.stage_graph import configure_stage_execution
    saved_execution = saved_rl_resume["config"] if resuming else None
    resolve_execution_args(args, saved=saved_execution)
    resolved_mode = configure_stage_execution(model, args, device, ddp_world_size)
    user_config.update(execution_mode=args.execution_mode, cuda_graph=args.cuda_graph,
                       model_execution=model_execution(resolved_mode, saved=saved_execution))
    if getattr(model, "control_embedding", None) is not None:
        # The rollout and replay policy both use unconditioned GSM8K prompts.
        model.control_embedding.requires_grad_(False)
    optimizer = model.setup_optimizer(
        unembedding_lr=args.unembedding_lr,
        embedding_lr=args.embedding_lr,
        matrix_lr=args.matrix_lr,
        weight_decay=args.weight_decay,
        adamw_weight_decay=args.adamw_weight_decay,
    )

    from nanochat.training_routes.mtp import freeze_auxiliary_decoder
    from nanochat.training_routes.update_watch import watch_updates
    freeze_auxiliary_decoder(model, optimizer)
    watch_updates(optimizer)

    # The model may add scalar groups or omit frozen groups. Check the effective
    # schedule, including the initial rates loaded from each optimizer shard.
    with optimizer_restore_guard("RL", checkpoint_id=meta["checkpoint_id"] if resuming else None):
        initial_lrs = [scaled_lr(group["lr"], args.init_lr_frac) for group in optimizer.param_groups]
        if resuming:
            optimizer_state = load_optimizer_checkpoint(
                meta["checkpoint_dir"], args.resume_from_step, device, ddp_rank, required=True,
                expected_checkpoint_id=meta["checkpoint_id"], exact_resume=True,
            )
    with optimizer_restore_guard("RL"):
        if resuming:
            optimizer.load_state_dict(optimizer_state, require_initialized=successful_update_step > 0, synchronize=ddp)
            del optimizer_state
        else:
            for group, rate in zip(optimizer.param_groups, initial_lrs, strict=True):
                group["lr"] = group["initial_lr"] = rate
        validate_optimizer_lrs(optimizer.param_groups, initial_lrs)

    # Learning rate scheduler: simple rampdown to zero over num_steps
    from nanochat.training_routes.continual import create as create_continual
    from nanochat.training_routes.holdout import holdout_keys
    continual_held = holdout_keys(val_task) if args.continual_config else None
    continual_primary = holdout_keys(train_task) if args.continual_config else None
    continual = create_continual(args.continual_config, model, tokenizer, "chat_rl", meta,
                                 meta if resuming else None, held_out=continual_held, primary_train=continual_primary)


    def get_lr_multiplier(it):
        lrm = 1.0 - it / num_steps
        if lrm <= 0:
            raise ValueError("RL learning rate multiplier must stay positive for every scheduled update")
        return lrm

    # Calculate the number of examples each rank handles to achieve the desired examples_per_step
    print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}") # total batch size in sequences/step
    print0(f"Calculated examples per rank: {examples_per_rank}")


    local_topology = local_device_topology(ddp_rank, ddp_local_rank, device)
    topology = [None] * ddp_world_size
    if ddp:
        dist.all_gather_object(topology, local_topology)
    else:
        topology[0] = local_topology
    output_dirname = args.model_tag if args.model_tag else f"d{model.config.n_layer}"
    checkpoint_dir = os.path.join(get_base_dir(), "chatrl_checkpoints", output_dirname)
    run_recorder = None
    run_identity_status = [None]
    if master_process:
        try:
            run_recorder = RunRecorder(
                checkpoint_dir, "rl", source_root=Path(__file__).resolve().parents[1],
                effective_config={
                    "model_config": asdict(model.config),
                    "device_type": device_type, "world_size": ddp_world_size,
                    "device_batch_size": args.device_batch_size,
                    "max_seq_len": model.config.sequence_len,
                    "compute_dtype": str(model.cos.dtype),
                    "attention_backend": model.attention_backend,
                    "num_iterations": num_steps, "train_context_len": model.config.sequence_len,
                    "model_tag": output_dirname,
                    "audit_logp": args.audit_logp, "policy_probe_every": args.policy_probe_every,
                    "audit_logp_update": args.audit_logp_update,
                    "rl_active_only": args.rl_active_only,
                    "eval_max_new_tokens": args.eval_max_new_tokens, "eval_tools": args.eval_tools,
                    "eval_temperature": args.eval_temperature, "eval_top_k": args.eval_top_k,
                    "eval_seed": args.eval_seed,
                    "audit_trajectories": args.audit_trajectories,
                    "rollout_temperature": args.temperature, "rollout_top_k": args.top_k,
                    "rollout_max_new_tokens": args.max_new_tokens, "rollout_tools": args.tools,
                    "validation_partition": validation_partition,
                },
                run_id=saved_rl_resume["run_id"] if resuming else None,
                data_fingerprints={"gsm8k_source": source_data_fingerprint,
                                   "gsm8k_train": train_data_fingerprint,
                                   "gsm8k_dev": dev_data_fingerprint},
                tokenizer_sha256=tokenizer_sha256(tokenizer),
                source_checkpoint={"step": meta["step"], "checkpoint_id": meta.get("checkpoint_id")},
                topology=topology,
            )
            run_identity_status[0] = ({"run_id": run_recorder.run_id,
                                       "attempt_id": run_recorder.attempt_id}, None)
            record_lock_owner(checkpoint_dir, run_identity_status[0][0])
            if resuming:
                run_recorder.log("resumed", step=args.resume_from_step, source_checkpoint=meta["checkpoint_id"],
                                 run_identity_verified=selected_run is not None)
        except Exception as error:
            run_identity_status[0] = (None, f"{type(error).__name__}: {error}")
    if ddp:
        dist.broadcast_object_list(run_identity_status, src=0)
    run_identity, run_identity_error = run_identity_status[0]
    if run_identity_error:
        raise RuntimeError(f"Cannot initialize RL run record: {run_identity_error}")


    def log_run_event(event, *, step, **fields):
        record_run_event(run_recorder, event, "RL run record write failed",
                         step=step, master_process=master_process, ddp=ddp, **fields)


    def raise_if_rank_failed(stage, local_error, *, attempt_step, record_failure=True):
        errors = [local_error] if not ddp else [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(errors, local_error)
        if any(errors):
            model.zero_grad(set_to_none=True)
            failures = {str(rank): error for rank, error in enumerate(errors) if error}
            categories = {}
            for rank, error in failures.items():
                if stage != "rollout":
                    categories[rank] = stage
                elif "reward_parser_error/invalid_reference" in error:
                    categories[rank] = "invalid_reference"
                elif "reward_parser_error/" in error:
                    categories[rank] = "reward_parser_error"
                elif "trajectory/" in error:
                    categories[rank] = "invalid_trajectory"
                else:
                    categories[rank] = "rollout_error"
            if record_failure:
                log_run_event("technical_failure", step=attempt_step,
                              successful_update_step=successful_update_step,
                              stage=stage, failed_rank_count=len(failures), errors=failures, categories=categories)
            raise RuntimeError(
                f"RL {stage} failed: " +
                "; ".join(f"rank {rank}: {error}" for rank, error in failures.items())
            )


    def save_rl_boundary(completed_attempts, successful_updates, no_signal_windows):
        """Atomically publish the model, every optimizer shard and each rank cursor/RNG."""
        local_error = None
        try:
            local_state = {
                "rank": ddp_rank, "local_example_cursor": local_example_cursor,
                "rng": capture_training_rng(device),
            }
            optimizer_state = optimizer.state_dict()
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        raise_if_rank_failed("checkpoint_preparation", local_error,
                             attempt_step=completed_attempts)
        rank_states = [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(rank_states, local_state)
        else:
            rank_states[0] = local_state
        checkpoint_metadata = {
            **(continual.metadata() if continual else {}),
            "model_config": asdict(model.config),
            "chat_protocol": chat_protocol_record(),
            "precision_policy": precision.as_dict(),
            "model_init_seed": meta.get("model_init_seed"),
            "source_checkpoint_id": source_checkpoint_id,
            "parent_checkpoint_id": meta["checkpoint_id"],
            "run_identity": run_identity,
            "user_config": user_config,
            "context_policy": {
                "train_context_len": model.config.sequence_len,
                "validated_context_len": None,
            },
            "rl_resume": {
                "format_version": RL_RESUME_VERSION,
                "chat_binding": chat_binding,
                "step": completed_attempts,
                "attempt_step": completed_attempts,
                "successful_update_step": successful_updates,
                "num_attempts": num_steps,
                "base_seed": args.sampling_base_seed,
                "data_fingerprint": train_data_fingerprint,
                "eval_data_fingerprint": dev_data_fingerprint,
                "validation_partition": validation_partition,
                "source_sft_partition": source_sft_partition,
                "eval_fingerprint_lineage_verified": eval_fingerprint_lineage_verified,
                "policy_probe_sha256": fixed_probe_sha256,
                "no_signal_windows": no_signal_windows,
                "compute_dtype": str(model.cos.dtype),
                "attention_backend": model.attention_backend,
                "device_type": device.type,
                "world_size": ddp_world_size,
                "run_id": run_identity["run_id"],
                "config": user_config,
                "rank_states": rank_states,
            },
        }
        save_checkpoint(
            checkpoint_dir, completed_attempts, model.state_dict(), optimizer_state,
            checkpoint_metadata, rank=ddp_rank, tokenizer=tokenizer,
            tokenizer_verified=meta["tokenizer_verified"],
        )
        # Even the last boundary precedes evaluation and may record a failed run.
        publish_checkpoint_labels(checkpoint_dir, completed_attempts, require_optimizer=True)
        log_run_event("checkpoint", step=completed_attempts,
                      successful_update_step=successful_updates,
                      checkpoint_dir=checkpoint_dir)

    # Check each scheduled prompt before any rank can update weights.
    if attempt_start < num_steps:
        prompt_error = None
        try:
            local_examples = len(range(ddp_rank, len(train_task), ddp_world_size))
            remaining_examples = (num_steps - attempt_start) * examples_per_rank
            for offset in range(min(local_examples, remaining_examples)):
                index = example_index(ddp_rank, ddp_world_size, len(train_task), local_example_cursor + offset)
                render_completion_prompt(
                    tokenizer, train_task[index], rollout_policy,
                    model=model, max_new_tokens=args.max_new_tokens, label=f"RL train example {index}",
                )
            for index in range(ddp_rank, min(args.eval_examples, len(val_task)), ddp_world_size):
                render_completion_prompt(
                    tokenizer, val_task[index], eval_policy,
                    model=model, max_new_tokens=eval_settings.max_new_tokens, label=f"RL dev example {index}",
                )
        except Exception as error:
            prompt_error = f"{type(error).__name__}: {error}"
        raise_if_rank_failed("prompt_preflight", prompt_error, attempt_step=attempt_start)

    fixed_policy_probes = []
    for probe_index in range(min(args.policy_probe_examples, len(val_task))):
        fixed_policy_probes.append(render_completion_prompt(
            tokenizer, val_task[probe_index], eval_policy,
            model=model, max_new_tokens=0, label=f"RL policy probe {probe_index}",
        ))
    if not fixed_policy_probes:
        raise ValueError("RL validation task has no usable fixed policy probes")
    fixed_probe_sha256 = policy_probe_hash(fixed_policy_probes)
    if resuming and saved_rl_resume.get("policy_probe_sha256") != fixed_probe_sha256:
        raise ValueError("RL fixed policy probes differ from checkpoint")

    # Kick off the training loop
    if resuming:
        # Restore after model, optimizer, task, recorder and probe setup so their
        # initialization cannot consume the continuation's RNG stream.
        restore_training_rng(local_resume_state["rng"], device)
    batch_iterator = get_batch(local_example_cursor)
    attempt_step = attempt_start
    no_signal_windows = saved_rl_resume.get("no_signal_windows", 0) if resuming else 0
    last_saved_attempt = attempt_start if resuming else 0
    stop_signals = StopSignals()
    stop_signals.install()
    stopped = False
    budget_stopped = False
    while attempt_step <= num_steps:
        if guard and attempt_step < num_steps:
            budget_stopped = stop_requested_across_ranks(
                not guard.can_start_step(args.budget_expected_step_seconds), device=device, distributed=ddp)
        stopped = budget_stopped or stop_requested_across_ranks(stop_signals.requested, device=device, distributed=ddp)
        if stopped:
            break

        # Evaluate the model once in a while and log to wandb
        if attempt_step == num_steps or attempt_step % args.eval_every == 0:
            evaluation_started = time.monotonic()
            model.eval()
            passk = torch.zeros(args.eval_samples, device=device) # pass@k for k=1..device_batch_size
            eval_error = None
            try:
                records_iter = run_gsm8k_eval(
                    val_task, tokenizer, eval_engine, num_samples=args.eval_samples,
                    ddp_rank=ddp_rank, ddp_world_size=ddp_world_size, eval_policy=eval_policy, model=model,
                    device_batch_size=args.device_batch_size, eval_settings=eval_settings,
                    max_examples=args.eval_examples, max_completion_tokens=eval_settings.max_new_tokens,
                    temperature=eval_settings.temperature, top_k=eval_settings.top_k,
                )
                records = list(records_iter) # collect all records
            except Exception as error:
                eval_error = f"{type(error).__name__}: {error}"
            raise_if_rank_failed("evaluation", eval_error, attempt_step=attempt_step)
            score_error = None
            try:
                for k in range(1, args.eval_samples + 1):
                    passk[k - 1] = sum(any(o["is_correct"] for o in r["outcomes"][:k])
                                       for r in records)
            except Exception as error:
                score_error = f"{type(error).__name__}: {error}"
            raise_if_rank_failed("evaluation_scoring", score_error, attempt_step=attempt_step)
            num_records = torch.tensor(len(records), dtype=torch.long, device=device)
            if ddp:
                dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
                dist.all_reduce(passk, op=dist.ReduceOp.SUM)
            raise_if_rank_failed("evaluation_empty",
                                 "RL evaluation has no valid examples" if not num_records.item() else None,
                                 attempt_step=attempt_step)
            passk = passk / num_records.item() # normalize by the total number of records
            print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.eval_samples + 1)]
            print0(f"Attempt {attempt_step} | {', '.join(print_passk)}")
            log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.eval_samples + 1)}
            wandb_run.log({
                "step": attempt_step,
                "eval/wall_seconds": time.monotonic() - evaluation_started,
                **log_passk,
            })
            log_run_event("evaluation", step=attempt_step, pass_k=log_passk,
                          successful_update_step=successful_update_step,
                          evaluated_examples=int(num_records.item()), max_new_tokens=eval_settings.max_new_tokens)

        if attempt_step == num_steps:
            stopped = stop_requested_across_ranks(stop_signals.requested, device=device, distributed=ddp)
            break
        if guard and stop_requested_across_ranks(
                not guard.can_start_step(args.budget_expected_step_seconds), device=device, distributed=ddp):
            stopped = budget_stopped = True
            break
        stopped = stop_requested_across_ranks(stop_signals.requested, device=device, distributed=ddp)
        if stopped:
            break

        # Forward/Backward on rollouts over multiple examples in the dataset
        cycle_start = time.monotonic()
        rollout_seconds = backward_seconds = 0.0
        rewards_list = []
        sequence_lengths = []
        valid_targets_local = torch.zeros((), dtype=torch.int64, device=device)
        # Groups, zero/full/mixed rewards, true stops, sampled and forced tokens,
        # and sampled tokens in mixed-reward groups.
        rollout_stats = torch.zeros(10, dtype=torch.int64, device=device)
        reward_variance_sum = torch.zeros((), dtype=torch.float64, device=device)
        ran_policy_backward = False
        window = WindowStats()
        probe_due = successful_update_step == 0 or (successful_update_step + 1) % args.policy_probe_every == 0
        audit_due = args.audit_logp and probe_due
        action_audit = PolicyAudit(replay=args.audit_logp_update)
        for example_step in range(examples_per_rank):
            # Get one batch corresponding to one example in the training dataset
            batch_error = None
            rollout_started = time.monotonic()
            try:
                sequences_all, inputs_all, targets_all, rewards_all, advantages_all, metadata_all = next(batch_iterator)
            except Exception as error:
                batch_error = f"{classify_failure(error)}/{type(error).__name__}: {error}"
            rollout_seconds += time.monotonic() - rollout_started
            raise_if_rank_failed("rollout", batch_error, attempt_step=attempt_step)
            local_example_cursor += 1
            compute_error = None
            try:
                rollout_stats[0] += 1
                window.add(metadata_all, args.max_new_tokens)
                reward_min, reward_max = torch.stack((rewards_all.min(), rewards_all.max())).tolist()
                if reward_max == 0:
                    rollout_stats[1] += 1
                elif reward_min == 1:
                    rollout_stats[2] += 1
                elif reward_min != reward_max:
                    rollout_stats[3] += 1
                reward_variance_sum += rewards_all.double().var(unbiased=False)
                sampled_by_row = []
                for metadata in metadata_all:
                    reason = metadata["finish_reason"]
                    rollout_stats[{"eos": 4, "bos": 5, "length": 6}[reason]] += 1
                    sampled = int(sum(metadata["generated_sample_masks"]))
                    sampled_by_row.append(sampled)
                    rollout_stats[8] += len(metadata["generated_sample_masks"]) - sampled
                group_sampled = sum(sampled_by_row)
                rollout_stats[7] += group_sampled
                if inputs_all.size(0) % args.device_batch_size:
                    raise ValueError("RL rollout batch is not divisible by device batch size")
                valid_targets_local += (targets_all >= 0).sum()
                if reward_min != reward_max and group_sampled:
                    backward_started = time.monotonic()
                    rollout_stats[9] += group_sampled
                    model.train()
                    num_passes = inputs_all.size(0) // args.device_batch_size
                    for pass_idx in range(num_passes):
                        b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
                        inputs = inputs_all[b0:b1]
                        targets = targets_all[b0:b1]
                        rewards = rewards_all[b0:b1]
                        advantages = advantages_all[b0:b1]
                        # tensorize_rollouts excludes the prompt, forced tokens and padding.
                        sampled_tokens = sum(sampled_by_row[b0:b1]) if args.rl_active_only else None
                        logp = policy_logp(model, inputs, targets, sampled_tokens=sampled_tokens)
                        if audit_due:
                            action_audit.record(inputs, targets, logp, metadata_all[b0:b1],
                                                sampled_tokens=sampled_tokens)
                        loss = -(logp * advantages.unsqueeze(-1)).sum()
                        if not torch.isfinite(loss):
                            raise ValueError("RL policy loss is non-finite")
                        loss.backward()
                        ran_policy_backward = True
                        raw_num_valid = (targets >= 0).sum()
                        mean_loss = loss.detach() / raw_num_valid.clamp(min=1)
                        print0(f"Attempt {attempt_step}/{num_steps} | Example step {example_step} | Pass {pass_idx} | target mean loss: {mean_loss.item():.6f} | Average reward: {rewards.mean().item()}")
                    backward_seconds += time.monotonic() - backward_started
            except Exception as error:
                compute_error = f"{type(error).__name__}: {error}"
            raise_if_rank_failed("accumulation", compute_error, attempt_step=attempt_step)
            # For logging
            rewards_list.append(rewards_all.mean().item())
            sequence_lengths.extend(len(seq) for seq in sequences_all)

        # A bunch of logging for how the rollouts went this step
        mean_reward = sum(rewards_list) / len(rewards_list)
        mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
        if ddp:
            dist.all_reduce(valid_targets_local, op=dist.ReduceOp.SUM)
            dist.all_reduce(rollout_stats, op=dist.ReduceOp.SUM)
            dist.all_reduce(reward_variance_sum, op=dist.ReduceOp.SUM)
            timing = torch.tensor([rollout_seconds, backward_seconds], dtype=torch.float64, device=device)
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            rollout_seconds, backward_seconds = timing.tolist()
        valid_targets = int(valid_targets_local.item())
        if valid_targets != int(rollout_stats[7].item()):
            raise RuntimeError("RL sampled-token masks and effective policy targets disagree")
        if ddp: # aggregate across ranks
            mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
            mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
            dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
            dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
            mean_reward = mean_reward_tensor.item()
            mean_sequence_length = mean_sequence_length_tensor.item()
        print0(f"Attempt {attempt_step}/{num_steps} | Average reward: {mean_reward} | Average sequence length: {mean_sequence_length:.2f}")
        reward_diagnostics = {
            **window.reduce(device, ddp),
            "reward_groups": int(rollout_stats[0].item()),
            "zero_reward_groups": int(rollout_stats[1].item()),
            "full_reward_groups": int(rollout_stats[2].item()),
            "mixed_reward_groups": int(rollout_stats[3].item()),
            "reward_group_variance": (reward_variance_sum / rollout_stats[0].clamp(min=1)).item(),
            "stop_eos": int(rollout_stats[4].item()),
            "stop_bos": int(rollout_stats[5].item()),
            "stop_length": int(rollout_stats[6].item()),
            "sampled_tokens": int(rollout_stats[7].item()),
            "forced_tokens": int(rollout_stats[8].item()),
            "mixed_group_sampled_tokens": int(rollout_stats[9].item()),
        }
        if (reward_diagnostics["trajectory_generated"] != valid_targets + reward_diagnostics["forced_tokens"]
                or reward_diagnostics["trajectory_rows"] != args.examples_per_step * args.num_samples):
            raise RuntimeError("RL trajectory count or sampled/forced token accounting mismatch")
        reward_diagnostics["mixed_group_fraction"] = reward_diagnostics["mixed_reward_groups"] / args.examples_per_step
        reward_diagnostics["mixed_target_fraction"] = (
            reward_diagnostics["mixed_group_sampled_tokens"] / valid_targets if valid_targets else None)
        wandb_run.log({
            "step": attempt_step,
            "reward": mean_reward,
            "sequence_length": mean_sequence_length,
            "rollout/wall_seconds": rollout_seconds,
            "rollout/generated_tokens_per_second": reward_diagnostics["trajectory_generated"] / max(rollout_seconds, 1e-9),
            "train/forward_backward_wall_seconds": backward_seconds,
            "rollout/mixed_targets_per_second": reward_diagnostics["mixed_group_sampled_tokens"] / max(
                rollout_seconds, 1e-9),
            **{f"rollout/{key}": value for key, value in reward_diagnostics.items()},
        })

        skip_reason = update_decision(valid_targets, reward_diagnostics["mixed_reward_groups"])
        if skip_reason is None and reward_diagnostics["mixed_group_sampled_tokens"] == 0:
            skip_reason = "no_sampled_mixed_reward_targets"
        if skip_reason is not None:
            model.zero_grad(set_to_none=True)
            if model.config.experts:
                finish_routing(model, discard=True)
            no_signal_windows += 1
            log_run_event("rollout_skipped", step=attempt_step + 1, reason=skip_reason,
                          reward=mean_reward, mean_sequence_length=mean_sequence_length,
                          successful_update_step=successful_update_step,
                          valid_targets=int(valid_targets_local.item()),
                          consecutive_windows=no_signal_windows, **reward_diagnostics)
            if no_signal_windows >= args.max_no_signal_windows:
                save_rl_boundary(attempt_step + 1, successful_update_step, no_signal_windows)
                raise RuntimeError("RL rollout reward groups provided no learning signal after "
                                   f"{no_signal_windows} consecutive windows")
        else:
            no_signal_windows = 0
            # The distributed optimizer averages gradients over ranks. Scale the
            # summed policy loss so every sampled token has the same global weight.
            gradient_scale = ddp_world_size / valid_targets
            for parameter in model.parameters():
                if not ran_policy_backward and parameter.requires_grad:
                    parameter.grad = torch.zeros_like(parameter)
                elif parameter.grad is not None:
                    parameter.grad.mul_(gradient_scale)
            lrm = get_lr_multiplier(successful_update_step)
            for group in optimizer.param_groups:
                group["lr"] = scaled_lr(group["initial_lr"], lrm)
            probe_before = None
            parameter_before = None
            if probe_due:
                probe_error = None
                try:
                    probe_before = capture_policy_logits(model, fixed_policy_probes, device)
                    parameter_before = capture_parameter_samples(model)
                    if audit_due:
                        action_audit.capture_before(model, device)
                except Exception as error:
                    probe_error = f"{type(error).__name__}: {error}"
                raise_if_rank_failed("policy_probe_before", probe_error,
                                     attempt_step=attempt_step)
            optimizer_started = time.monotonic()
            if continual:
                continual.mix()
                continual.step(optimizer)
            else:
                optimizer.step()
                if model.config.experts:
                    finish_routing(model)
            step_stats = optimizer.last_step_stats
            optimizer_seconds = time.monotonic() - optimizer_started
            if not isinstance(step_stats, dict):
                raise RuntimeError("RL optimizer did not report global update diagnostics")
            probe_metrics = {}
            if probe_due:
                probe_error = None
                try:
                    probe_after = capture_policy_logits(model, fixed_policy_probes, device)
                    if audit_due:
                        action_stats = action_audit.measure(model, device)
                    probe_metrics = {
                        "fixed_policy_kl_before_after": full_policy_kl(probe_before, probe_after),
                        "policy_probe_sha256": fixed_probe_sha256,
                        "policy_probe_count": len(fixed_policy_probes),
                        **parameter_sample_update_ratio(model, parameter_before),
                    }
                except Exception as error:
                    probe_error = f"{type(error).__name__}: {error}"
                raise_if_rank_failed("policy_probe_after", probe_error,
                                     attempt_step=attempt_step)
                if audit_due:
                    probe_metrics.update(reduce_action_stats(action_stats, ddp))
            successful_update_step += 1
            model.zero_grad(set_to_none=True)
            log_run_event("update", step=attempt_step + 1,
                          successful_update_step=successful_update_step,
                          valid_targets=int(valid_targets_local.item()),
                          reward=mean_reward, mean_sequence_length=mean_sequence_length,
                          global_grad_norm=step_stats["global_grad_norm"],
                          clip_coefficient=step_stats["clip_coefficient"],
                          **reward_diagnostics, **probe_metrics)
            wandb_run.log({
                "step": attempt_step, "successful_update_step": successful_update_step,
                "lrm": lrm, "global_grad_norm": step_stats["global_grad_norm"],
                "train/optimizer_wall_seconds": optimizer_seconds,
                "train/cycle_wall_seconds": time.monotonic() - cycle_start,
                **probe_metrics,
            })

        attempt_step += 1
        if attempt_step % args.save_every == 0 or attempt_step == num_steps:
            save_rl_boundary(attempt_step, successful_update_step, no_signal_windows)
            last_saved_attempt = attempt_step

    if stopped and attempt_step > last_saved_attempt:
        save_rl_boundary(attempt_step, successful_update_step, no_signal_windows)
    run_status = "signal_stopped" if stopped else "complete"
    if budget_stopped:
        run_status = "budget_stopped"
    if not stopped and successful_update_step == 0:
        run_status = "no_learning_signal"
    try:
        shutdown_error = None
        try:
            with ExitStack() as shutdown:
                shutdown.callback(stop_signals.restore)
                if run_recorder is not None:
                    shutdown.callback(run_recorder.close)
                shutdown.callback(wandb_run.finish)
                shutdown.callback(batch_iterator.close)
                log_run_event("finished", step=attempt_step, status=run_status,
                              compiler_activity=compiler_activity(),
                              successful_update_step=successful_update_step)
        except Exception as error:
            shutdown_error = f"{type(error).__name__}: {error}"
        # The recorder is closed. Agree on shutdown before the label broadcast.
        raise_if_rank_failed("shutdown", shutdown_error, attempt_step=attempt_step, record_failure=False)
        if run_status == "complete":
            # Includes retrying just the final evaluation from an immutable boundary.
            publish_checkpoint_labels(checkpoint_dir, attempt_step, final=True, require_optimizer=True)
    finally:
        training_engine.cleanup()
finally:
    if training_lock is not None:
        training_lock.close()
if budget_stopped:
    raise SystemExit(130)
if run_status == "no_learning_signal":
    raise RuntimeError("RL exhausted its scheduled attempts without a successful optimizer update")
