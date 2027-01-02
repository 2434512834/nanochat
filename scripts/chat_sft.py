"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.chat_sft

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --device-batch-size=16
"""

import sys

if __name__ == "__main__" and sys.argv[1:2] == ["instruction-comparison"]:
    from experiments.instruction_comparison.__main__ import main as comparison_main
    raise SystemExit(comparison_main(["train", *sys.argv[2:]]))

import gc
import atexit
import json
import math
from dataclasses import asdict
from functools import partial
import hashlib
import os
import random
from pathlib import Path
from collections import Counter
from bisect import bisect_right
from nanochat.training import FP8_RECIPE, configure_training_environment

# Set cuBLAS options before importing torch during a direct launch.
if __name__ == "__main__":
    configure_training_environment()

import time
launch_started = time.monotonic()
import wandb
import torch
import numpy as np
from torch._dynamo.callback import on_compile_end, on_compile_start
from nanochat.gpt_compile import compile_gpt, compiler_activity
from nanochat.gpu_profiles.execution_mode import COMPILE_OPTIONS, model_execution, resolve_execution_args
from nanochat.gpu_profiles.fp8 import disable_fp8, enable as enable_fp8
from nanochat.common import (print0, DummyWandb, get_base_dir,
                             resolve_precision_policy)
from nanochat.tokenizer import get_token_bytes
from nanochat.chat_protocol import (
    SFT_RESUME_VERSION, chat_protocol_record, chat_resume_binding, require_training_chat_binding,
)
from nanochat.checkpoint_manager import load_model, load_optimizer_checkpoint, publish_checkpoint_labels, save_checkpoint, tokenizer_sha256
from nanochat.checkpoint_manager import _sync_directory, _verify_bound_tokenizer_snapshot, optimizer_restore_guard
from nanochat.dataset_isolation import fingerprint_sft_files
from eval.loss_eval import evaluate_sft_metrics
from nanochat.reasoning.protocol import CHAT_REGION_NAMES, REGION_IDS, REGION_NAMES, REGION_SCHEMA_VERSION
from nanochat.supervised_loss import (
    coefficients_for_window, count_target_regions, regional_metrics, resolve_region_weights, sum_region_losses,
)
from nanochat.cooperative_stop import StopSignals, checkpoint_timer_due_on_primary, stop_flags
from nanochat.run_identity import RunRecorder, _write_json_atomic, fingerprint_manifested_parquet, local_device_topology
from nanochat.training_routes.decay import is_matrix_group, scaled_lr
from nanochat.training_routes.update_watch import watch_updates
from nanochat.training_routes.metric_reduction import max_across_ranks as rank_max
from nanochat.update_diagnostics import capture_update_probe, summarize_update_probe
from nanochat.runtime_consistency import validate_runtime_signature
from nanochat.control import CONTROL_POLICY, control_codes, packed_control_levels
import torch.distributed as dist
from scripts.training_cli import cli_supplied as _cli_supplied, sft_parser
from nanochat.training.batch import accumulation_plan
from nanochat.training import validate_distributed_launch
from scripts.training_cli import training_attention, training_device, training_engine_for
from nanochat.engine import Engine
from nanochat.training_generation import resolve_training_cache, training_context, training_generation
from nanochat.hardware_metrics import (nominal_peaks, modeled_utilization_percent,
                                       training_memory_components)
from nanochat.training_stats import CompileTimer, TrainingStepWindow, report_phase_timings, training_snapshot
from eval.chat_eval import run_chat_eval

from tasks.common import TaskMixture
from eval.gsm8k import GSM8K
from tasks.lccc import LCCC
from eval.mmlu import MMLU
from tasks.smoltalk import SmolTalk
from data.verifiable_tasks import load_sft_splits
from nanochat.mix_calibration import frozen_task_map, normalized_content_hash, summarize_content_exposures
from scripts.chat_sft_core import (
    ConversationPacker, advance_early_stopping,
    base_optimizer_layout, capture_training_rng, inherited_base_lr_scale, initial_early_stop_state,
    update_objective_ema,
    effective_token_scale, peak_learning_rates,
    record_sft_event, resolve_sft_packing_policy, resolve_sft_value, restore_training_rng,
    set_bf16_sft_adamw_epsilon,
    render_sft_example, split_task_holdout, supervision_labels, validate_resume_metadata,
    validation_capacity,
)
from nanochat.training.sft_validation import read_final_report, validate_sft_final_eval_report, validate_sft_context_length
from scripts.chat_sft_offline import require_sft_offline_resources
from nanochat import local_recipe
from nanochat.data_profile import parse_data_profile
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE, lm_head_projection_positions
from scripts.sft_admission import (
    ADMITTED_DATA_POLICY, STEP_DATA_POLICY,
    combine_admission_plans, prepare_examples, validate_data_budget_policy,
)
from nanochat.training_routes.lr_schedule import SFT_LR_POLICY, optimizer_lr_multiplier
from contextlib import nullcontext
from scripts.optimization_profile import BudgetGuard, TrainingStepProfiler


def validate_data_policy(parser, args, *, awaiting_resume=False):
    local_sources = (args.sft_dataset_path, args.verifiable_task_dir, args.reasoning_corpus)
    if sum(bool(path) for path in local_sources) > 1:
        parser.error("--sft-dataset-path, --verifiable-task-dir and --reasoning-corpus are mutually exclusive")
    if args.sft_sampling_recipe and any(local_sources):
        parser.error("--sft-sampling-recipe is a standalone input and cannot be combined with source paths")
    if args.sft_test_tokens < 0 or (not awaiting_resume and args.sft_test_tokens and not any(local_sources[:2])):
        parser.error("--sft-test-tokens requires legacy LCCC or verifiable data; sealed reasoning test is separate")
    if not awaiting_resume and args.reject_cross_split_duplicates and not args.sft_dataset_path:
        parser.error("--reject-cross-split-duplicates requires --sft-dataset-path")
    if args.verifiable_task_dir or args.reasoning_corpus:
        args.mmlu_epochs = 0
        args.gsm8k_epochs = 0
    if args.reasoning_corpus and args.chatcore_every > 0:
        parser.error("--reasoning-corpus uses dev only during SFT. Run public and sealed evaluations separately.")


def validate_sft_options(parser, args, cli_supplied) -> str | None:
    """Validate the schedule and select the parent tag before initializing distributed state."""
    if args.train_profile_steps < 1:
        parser.error("--train-profile-steps must be positive")
    if args.timing_warmup_steps < 0:
        parser.error("--timing-warmup-steps must be nonnegative")

    validate_data_policy(parser, args, awaiting_resume=args.resume or args.resume_step is not None)
    if args.init_model_tag is not None and (not args.init_model_tag.strip() or args.resume or args.resume_step is not None):
        parser.error("--init-model-tag is only for a fresh SFT stage")
    if not args.resume and args.init_source == "sft" and (not args.init_model_tag or not args.model_tag
                                      or args.init_model_tag == args.model_tag or args.load_optimizer):
        parser.error("Fresh SFT from SFT requires distinct parent and output tags and --load-optimizer=0")
    input_tag = args.init_model_tag or args.model_tag
    if (args.diagnostic_init or args.init_checkpoint_id is not None) and (args.resume or args.resume_step is not None):
        parser.error("Parent selection only applies to a fresh SFT stage")
    if args.diagnostic_init and (input_tag is None or args.model_step is None):
        parser.error("--diagnostic-init requires an explicit parent tag and --model-step")
    if not (args.resume or args.resume_step is not None) and args.init_source != "base" and cli_supplied("load_optimizer") and args.load_optimizer:
        parser.error("Optimizer warm start is available for Base parents. Use --load-optimizer=0")
    if args.num_iterations == 0 or args.num_iterations < -1:
        parser.error("--num-iterations must be -1 or positive")
    if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
        parser.error("--max-grad-norm must be positive and finite")
    if args.max_empty_windows_per_update < 1:
        parser.error("--max-empty-windows-per-update must be positive")
    if (not math.isfinite(args.save_every_seconds) or args.save_every_seconds < 0
            or args.gpu_budget_hours is not None and (not math.isfinite(args.gpu_budget_hours) or args.gpu_budget_hours <= 0)
            or args.budget_spent_gpu_hours is not None and (not math.isfinite(args.budget_spent_gpu_hours) or args.budget_spent_gpu_hours < 0)
            or not math.isfinite(args.budget_reserve_seconds) or args.budget_reserve_seconds < 0
            or not math.isfinite(args.budget_expected_step_seconds) or args.budget_expected_step_seconds <= 0):
        parser.error("SFT time and campaign-budget values must be finite and within their documented bounds")
    if (args.early_stop_patience < 0 or not math.isfinite(args.early_stop_min_delta)
            or args.early_stop_min_delta < 0 or any(value is not None and value < 1 for value in
                (args.min_val_examples, args.min_val_targets, args.min_val_task_examples))):
        parser.error("SFT early-stopping thresholds must be finite and nonnegative; validation counts must be positive")
    if args.sparse_lm_head_capacity is not None and args.sparse_lm_head_capacity < 0:
        parser.error("--sparse-lm-head-capacity must be nonnegative")
    if (args.adamw_weight_decay is not None
            and (not math.isfinite(args.adamw_weight_decay) or args.adamw_weight_decay < 0)):
        parser.error("--adamw-weight-decay must be nonnegative and finite")
    if args.save_every < 0 or (args.resume_step is not None and (args.resume_step < 0 or args.model_step is not None)):
        parser.error("--save-every must be nonnegative; --resume-step requires a nonnegative step and no --model-step")
    if args.warmup_steps < 0 or not 0 <= args.warmdown_ratio <= 1:
        parser.error("SFT warmup steps must be nonnegative and warmdown ratio must be in [0, 1]")
    if not math.isfinite(args.sft_lr_multiplier) or args.sft_lr_multiplier <= 0:
        parser.error("--sft-lr-multiplier must be positive and finite")
    if args.final_lr_frac < 0:
        parser.error("SFT learning-rate fractions must be nonnegative")
    if args.mmlu_epochs < 0 or args.gsm8k_epochs < 0:
        parser.error("SFT task repeat counts must be nonnegative")
    if args.max_sft_chars < 1:
        parser.error("--max-sft-chars must be positive")
    if args.conditional_embedding and args.resume_step is None and args.init_source == "base":
        if args.load_optimizer and cli_supplied("load_optimizer"):
            parser.error("Adding conditional embeddings changes the BASE optimizer layout. Use --load-optimizer=0")
        args.load_optimizer = 0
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
    for option in ("warmdown_ratio", "final_lr_frac"):
        if not math.isfinite(getattr(args, option)):
            parser.error(f"--{option.replace('_', '-')} must be finite")
    return input_tag


def main() -> None:
    strict_replay = os.getenv("NANOCHAT_STRICT_REPLAY") == "1"
    # -----------------------------------------------------------------------------
    # CLI arguments
    parser = sft_parser()
    provided_options = set()
    args = parse_data_profile(parser, "sft", provided=provided_options)
    cli_supplied = partial(_cli_supplied, flags=provided_options)
    try:
        resolve_execution_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.run_id is not None and not args.resume:
        parser.error("--run-id requires --resume")
    if strict_replay:
        torch.use_deterministic_algorithms(True)
    from nanochat.training_ops.runtime import Controls, operations, activation_sampling
    ops_config = operations()
    input_tag = validate_sft_options(parser, args, cli_supplied)
    user_config = vars(args).copy()
    # -----------------------------------------------------------------------------

    # Compute init
    device_type = training_device(args, parser)
    from nanochat.cpu_profiles import runtime as cpu_runtime
    cpu_execution = cpu_runtime.prepare(args, device_type, parser)
    cpu_distributed = args.expert_parallel or args.cpu_data_parallel
    try:
        validate_distributed_launch(os.environ, device_type, cpu_distributed=cpu_distributed)
    except ValueError as error:
        parser.error(str(error))
    training_engine = training_engine_for(
        args, parser, device_type, distributed_initialized=dist.is_initialized(), cpu_distributed=cpu_distributed,
    )

    requested_backend = training_attention(args, parser, device_type)
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = training_engine.initialize()
    expert_group = None
    if args.expert_parallel:
        from types import SimpleNamespace
        if ddp_world_size < 2:
            parser.error("--expert-parallel requires at least two ranks")
        expert_group = SimpleNamespace(rank=ddp_rank, size=ddp_world_size)
    from nanochat.run_manager import prepare_training_run, record_lock_owner, validate_selected_checkpoint
    sft_root = Path(get_base_dir()) / "chatsft_checkpoints"
    selected_run = None
    training_lock = None
    if args.resume:
        selected_run, selection_error, training_lock = prepare_training_run(
            sft_root, "sft", rank=ddp_rank, distributed=ddp, resume=True,
            run_id=args.run_id, step=args.resume_step, model_tag=args.model_tag,
        )
        if selection_error:
            parser.error(selection_error)
        args.model_tag = input_tag = selected_run["model_tag"]
        args.resume_step = selected_run["checkpoint_step"]
    from nanochat.gpu_profiles import detect, attention as gpu_attention
    gpu_profile = detect.select(args, device, parser)
    resuming = args.resume_step is not None
    requested_backend = gpu_attention.training_default(gpu_profile, requested_backend, resuming=resuming)
    from nanochat.training import configure_training_precision
    precision = configure_training_precision(
        device, args, parser, requested_backend, cpu_execution=cpu_execution)
    if cpu_execution is not None:
        print0(f"CPU execution {json.dumps(cpu_execution.contract(), ensure_ascii=False)}")
    master_process = ddp_rank == 0
    parent_purpose = "resume" if resuming else "diagnostic" if args.diagnostic_init else "initialize"
    optimizer_world_size = ddp_world_size if args.load_optimizer and not resuming and args.init_source == "base" else None
    offline_base_dir = os.environ.get("NANOCHAT_BASE_DIR") or str(Path.home() / ".cache" / "nanochat")
    recipe_snapshot = {}
    require_sft_offline_resources(
        recipe_snapshot=recipe_snapshot,
        rank=ddp_rank, world_size=ddp_world_size, ddp=ddp,
        base_dir=offline_base_dir,
        source="sft" if args.resume_step is not None else args.init_source,
        model_tag=input_tag,
        purpose=parent_purpose,
        checkpoint_id=selected_run["checkpoint_id"] if selected_run is not None else args.init_checkpoint_id,
        fresh_sft=args.resume_step is None,
        step=args.resume_step if args.resume_step is not None else args.model_step,
        load_optimizer=bool(args.load_optimizer), expert_parallel=args.expert_parallel,
        dataset_path=args.sft_dataset_path,
        verifiable_task_dir=args.verifiable_task_dir,
        reasoning_corpus=args.reasoning_corpus,
        sampling_recipe=args.sft_sampling_recipe,
        need_test_split=bool(args.sft_test_tokens),
        mmlu_epochs=args.mmlu_epochs,
        gsm8k_epochs=args.gsm8k_epochs,
        verify_rl_holdout=args.verify_rl_holdout,
        chatcore_enabled=args.chatcore_every > 0,
        attention_backend=requested_backend,
    )
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    startup_phases = {}
    startup_previous = launch_started
    compile_timer = CompileTimer()
    on_compile_start(compile_timer.start)
    on_compile_end(compile_timer.stop)


    def mark_startup_phase(name):
        nonlocal startup_previous
        synchronize()
        now = time.monotonic()
        startup_phases[name] = now - startup_previous
        startup_previous = now


    if device_type == "cuda":
        gpu_device_name = torch.cuda.get_device_name(device)
    else:
        gpu_device_name = None
    gpu_peaks = None
    gpu_peak_flops = None

    # wandb logging init
    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-sft", name=args.run, config=user_config)
    mark_startup_phase("process_and_resources")

    # Load the model and tokenizer
    explicit_precision = args.compute_dtype is not None or args.strict_fp32 or args.fp32_matmul_mode is not None
    with optimizer_restore_guard("SFT checkpoint load"):
        model, tokenizer, meta = load_model(
            "sft" if resuming else args.init_source, device, phase="train", model_tag=input_tag,
            step=args.resume_step if resuming else args.model_step,
            purpose=parent_purpose, optimizer_world_size=optimizer_world_size,
            checkpoint_id=selected_run["checkpoint_id"] if selected_run is not None else args.init_checkpoint_id,
            attention_backend=requested_backend,
            precision_policy=precision if explicit_precision or not resuming else None,
            allow_precision_change=not resuming,
            preserve_sft_backend=resuming,
            packed_attention=args.isolate_conversations != 0,
            expert_group=expert_group,
            **gpu_attention.stage_selector(gpu_profile, requested_backend),
        )
    chatcore_paged_cache = resolve_training_cache(args, "chatcore", model, meta, resuming=resuming)
    if resuming:
        cpu_runtime.validate_resume(meta, cpu_execution)
    if resuming and (meta.get("user_config") or {}).get("diagnostic_init"):
        args.diagnostic_init = user_config["diagnostic_init"] = True
    if args.diagnostic_init and not resuming:
        print0(f"[SFT] Diagnostic initialization from {meta['checkpoint_dir']} step {meta['step']}")
    with optimizer_restore_guard("SFT checkpoint selection", checkpoint_id=meta["checkpoint_id"]):
        if selected_run:
            validate_selected_checkpoint(selected_run, meta)
    sft_origin = meta["sft_parent_id"] if resuming else meta["checkpoint_id"]
    if resuming and (not isinstance(meta.get("sft_parent"), dict)
                     or meta["sft_parent"].get("checkpoint_id") != sft_origin):
        raise ValueError("Unsupported SFT resume metadata: missing or inconsistent parent binding")
    sft_parent = meta["sft_parent"] if resuming else {
        "stage": args.init_source, "checkpoint_id": sft_origin, "step": meta["step"],
        "checkpoint_dir": meta["checkpoint_dir"],
        "run_id": (meta.get("run_identity") or {}).get("run_id"),
        "model_config_sha256": meta["model_config_sha256"],
        "tokenizer_sha256": meta["tokenizer"]["sha256"],
    }
    # Preserve an automatically selected tag, including nonstandard names such as
    # d12-experiment. An explicit output tag can still differ from the parent tag.
    if args.model_tag is None:
        args.model_tag = Path(meta["checkpoint_dir"]).name
    if selected_run is None:
        _, lock_error, training_lock = prepare_training_run(
            sft_root, "sft", rank=ddp_rank, distributed=ddp, resume=False,
            run_id=None, step=args.resume_step, model_tag=args.model_tag,
        )
        if lock_error:
            parser.error(lock_error)
    if args.isolate_conversations is None:
        saved_sft_config = ((meta.get("sft_resume") or {}).get("config") or {}) if resuming else {}
        args.isolate_conversations = saved_sft_config.get("isolate_conversations", 1)
    if type(args.isolate_conversations) is not int or args.isolate_conversations not in (0, 1):
        parser.error("SFT checkpoint has an invalid conversation isolation policy")
    if args.isolate_conversations and model.attention_backend in ("fa3", "fa2-torch"):
        if requested_backend not in (None, "auto"):
            parser.error("Packed conversation isolation requires SDPA or external FA2")
        model.configure_attention_backend(device, "sdpa")
        print0("[SFT] Using SDPA for packed conversation isolation.")
    if args.conditional_embedding is None:
        args.conditional_embedding = model.config.conditional_embedding
    if args.conditional_embedding != model.config.conditional_embedding:
        if resuming or not args.conditional_embedding:
            parser.error("--conditional-embedding conflicts with the checkpoint architecture")
        model.enable_conditional_embedding()
    if args.conditional_embedding:
        if model.control_embedding.numel() >= 1024 and model.config.n_embd % ddp_world_size:
            parser.error("Conditional AdamW sharding requires model width divisible by world size")
    print0(f"[SFT] {'Resume' if resuming else 'Base source'} | step {meta['step']} | "
           f"checkpoint ID {meta.get('checkpoint_id')} | {meta['checkpoint_dir']}")
    print0(f"[SFT] Model config: {asdict(model.config)}")
    if resuming and not explicit_precision:
        effective_policy = meta["effective_precision_policy"]
        precision = resolve_precision_policy(
            device, effective_policy["compute_dtype"],
            strict_fp32=effective_policy["strict_fp32"],
            fp32_matmul_mode=effective_policy.get("fp32_matmul_mode"),
            cpu_bf16=cpu_execution is not None,
        )
        args.compute_dtype = precision.dtype_name
        args.strict_fp32 = precision.strict_fp32
        args.fp32_matmul_mode = precision.fp32_matmul_mode
    print0(f"COMPUTE_DTYPE: {precision.dtype} ({precision.reason})")
    saved_sft_state = meta.get("sft_resume") if resuming else None
    if resuming and (not isinstance(saved_sft_state, dict) or
                     not isinstance(saved_sft_state.get("config"), dict)):
        raise ValueError("SFT checkpoint is missing effective resume configuration")
    saved_sft_config = saved_sft_state["config"] if resuming else {}
    from nanochat.attention.fla_train import configure_posttrain_backend
    with optimizer_restore_guard("SFT full-sequence backend", checkpoint_id=meta["checkpoint_id"]):
        args.full_sequence_backend = configure_posttrain_backend(
            model, args.full_sequence_backend, saved=saved_sft_config if resuming else None,
        )
    saved_fp8_recipe = saved_sft_config.get("fp8_recipe")
    if saved_fp8_recipe not in (None, FP8_RECIPE):
        parser.error("SFT checkpoint uses an unsupported FP8 recipe")
    if args.fp8 is None:
        args.fp8 = saved_fp8_recipe is not None
    fp8_recipe = FP8_RECIPE if args.fp8 else None
    if resuming and fp8_recipe != saved_fp8_recipe:
        parser.error("--fp8/--no-fp8 conflicts with the SFT checkpoint")
    if args.fp8 and (device_type != "cuda" or ddp_world_size != 1 or precision.dtype != torch.bfloat16):
        parser.error("--fp8 requires single-GPU CUDA with bfloat16 compute")
    fp8_preflight = enable_fp8(model, device, fp8_recipe, print0) if fp8_recipe else None
    lr_source = meta if resuming else meta.get("base_optimizer", meta)
    pretrain_user_config = lr_source.get("user_config", {})
    adamw_parent = not resuming and pretrain_user_config.get("matrix_optimizer", "muon") == "adamw"
    if adamw_parent and args.load_optimizer:
        parser.error("AdamW Base can seed mixed-optimizer SFT with --load-optimizer=0")
    validate_runtime_signature({
        "conditional_embedding": args.conditional_embedding,
        "compute_dtype": str(precision.dtype),
        "strict_fp32": precision.strict_fp32,
        "tf32_enabled": precision.tf32_enabled,
        "attention_backend": model.attention_backend,
        "fp8_recipe": fp8_recipe,
        "full_sequence_backend": args.full_sequence_backend,
    }, world_size=ddp_world_size, label="SFT runtime")
    if device_type == "cuda":
        gpu_peaks = nominal_peaks(gpu_device_name, precision.dtype)
        gpu_peak_flops = gpu_peaks["peak_flops_per_sec"]
        print0(f"GPU: {gpu_device_name} | matching nominal compute peak: "
               f"{gpu_peak_flops:.2e}" if gpu_peak_flops is not None
               else f"GPU: {gpu_device_name} | matching nominal compute peak: N/A")
    source_budget = (meta.get("sft_budget") if resuming
                     else meta.get("optimization_run", {}).get("budget"))
    if source_budget is not None:
        ledger_name = "sft_budget_ledger.json" if resuming else "budget_ledger.json"
        ledger_path = Path(meta["checkpoint_dir"]) / ledger_name
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if not math.isclose(ledger["total_gpu_seconds"], source_budget["total_gpu_seconds"]):
                raise ValueError("Checkpoint and campaign budget ledger disagree")
            source_budget["used_gpu_seconds"] = max(
                source_budget["used_gpu_seconds"], ledger["used_gpu_seconds"],
            )
        saved_cap_hours = source_budget["total_gpu_seconds"] / 3600
        if args.gpu_budget_hours is not None and args.gpu_budget_hours != saved_cap_hours:
            parser.error("--gpu-budget-hours conflicts with the source campaign cap")
        args.gpu_budget_hours = saved_cap_hours
        saved_spent_hours = source_budget["used_gpu_seconds"] / 3600
        if (args.budget_spent_gpu_hours is not None
                and args.budget_spent_gpu_hours < saved_spent_hours):
            parser.error("--budget-spent-gpu-hours cannot reduce charged source usage")
        args.budget_spent_gpu_hours = max(args.budget_spent_gpu_hours or 0.0, saved_spent_hours)
    if args.budget_spent_gpu_hours is not None and args.gpu_budget_hours is None:
        parser.error("--budget-spent-gpu-hours requires a campaign cap")
    user_config.update(vars(args))
    mark_startup_phase("model_and_checkpoint")

    # Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value = override)
    if resuming and saved_sft_config.get("lr_policy") != SFT_LR_POLICY:
        parser.error("SFT checkpoint uses a removed learning-rate schedule")
    if resuming and saved_sft_config.get("strict_replay", False) is not strict_replay:
        parser.error("NANOCHAT_STRICT_REPLAY differs from the SFT checkpoint")
    if resuming:
        for name in ("num_iterations", "warmup_steps", "warmdown_ratio", "final_lr_frac", "sft_lr_multiplier"):
            saved_value = saved_sft_config[name]
            if cli_supplied(name) and getattr(args, name) != saved_value:
                parser.error(f"--{name.replace('_', '-')} conflicts with the SFT checkpoint schedule")
            setattr(args, name, saved_value)
        user_config.update(vars(args))
    chat_binding = chat_resume_binding(tokenizer_sha256(tokenizer))
    if resuming:
        require_training_chat_binding(meta, "sft_resume", chat_binding["tokenizer_sha256"])
        saved_grad_norm = saved_sft_config["max_grad_norm"]
        if args.max_grad_norm is not None and args.max_grad_norm != saved_grad_norm:
            parser.error("--max-grad-norm conflicts with the SFT checkpoint training policy")
        args.max_grad_norm = saved_grad_norm
        user_config["max_grad_norm"] = args.max_grad_norm
    try:
        args.sft_packing_policy = resolve_sft_packing_policy(
            args.sft_packing_policy, saved_sft_config["sft_packing_policy"] if resuming else None)
    except ValueError as error:
        parser.error(str(error))
    if resuming:
        saved_chatcore_every = saved_sft_config["chatcore_every"]
        if cli_supplied("chatcore_every") and args.chatcore_every != saved_chatcore_every:
            parser.error("--chatcore-every conflicts with the SFT checkpoint training policy")
        args.chatcore_every = saved_chatcore_every
        for name in ("sft_dataset_path", "verifiable_task_dir", "reasoning_corpus", "sft_sampling_recipe"):
            saved_value = saved_sft_config[name]
            if cli_supplied(name) and getattr(args, name) != saved_value:
                parser.error(f"--{name.replace('_', '-')} conflicts with the SFT checkpoint")
            setattr(args, name, saved_value)
        for name in (
            "early_stop_patience", "early_stop_min_delta", "chatcore_context_len", "chatcore_max_new_tokens",
            "chatcore_temperature", "chatcore_top_k", "chatcore_seed", "chatcore_tools", "min_val_examples",
            "min_val_targets", "min_val_task_examples", "eval_tokens", "eval_every", "adamw_weight_decay",
            "sparse_lm_head_capacity",
            "budget_reserve_seconds", "budget_expected_step_seconds",
        ):
            saved_value = saved_sft_config[name]
            if cli_supplied(name) and getattr(args, name) != saved_value:
                parser.error(f"--{name.replace('_', '-')} conflicts with the SFT checkpoint training policy")
            setattr(args, name, saved_value)
        user_config.update(vars(args))
        validate_data_policy(parser, args)

    prepared_report = None
    if args.sft_dataset_path:
        prepared_report_path = Path(args.sft_dataset_path) / "coverage.json"
        if prepared_report_path.is_file():
            prepared_report = json.loads(prepared_report_path.read_bytes())
    tool_action_format = (prepared_report or {}).get("tool_action_format")
    if tool_action_format is not None:
        from nanochat.agent.protocol import TOOL_ACTION_FORMAT
        if tool_action_format != TOOL_ACTION_FORMAT:
            parser.error("Structured SFT data has an unsupported tool action format")
    if resuming and meta.get("tool_action_format") != tool_action_format:
        parser.error("The prepared tool action format differs from the SFT checkpoint")

    saved_loss_policy = saved_sft_config.get("loss_policy")
    requested_loss_flags = args.loss_mode is not None or args.region_loss_weight
    try:
        if saved_loss_policy is not None and not requested_loss_flags:
            region_weights = resolve_region_weights(
                saved_loss_policy["mode"], overrides=(
                    [f"{name}={weight}" for name, weight in saved_loss_policy["region_weights"].items()
                     if name != "ignore" and weight != 1.0]
                ),
            )
            args.loss_mode = saved_loss_policy["mode"]
        else:
            args.loss_mode = args.loss_mode or (saved_loss_policy["mode"] if saved_loss_policy else "uniform")
            region_weights = resolve_region_weights(args.loss_mode, overrides=args.region_loss_weight)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(f"Invalid SFT loss policy: {error}")
    loss_policy = {
        "mode": args.loss_mode, "normalization": "global-update-weight-sum-v1",
        "region_schema_version": REGION_SCHEMA_VERSION,
        "region_weights": dict(zip(REGION_NAMES if tool_action_format else CHAT_REGION_NAMES, region_weights)),
    }
    if args.loss_mode != "uniform":
        loss_policy["answer_alignment_version"] = 2
    if resuming and loss_policy != saved_loss_policy:
        parser.error("The effective SFT loss policy differs from the checkpoint")
    recipe = local_recipe.read_recipe(args.sft_sampling_recipe, snapshot=recipe_snapshot)
    del recipe_snapshot
    local_mix = recipe.get("format") == local_recipe.FORMAT
    if local_mix:
        if args.num_iterations != -1 or args.chatcore_every > 0 or args.verify_rl_holdout:
            parser.error("Local recipes require a single epoch, --chatcore-every=-1 and separate RL validation")
        args.mmlu_epochs = args.gsm8k_epochs = 0
    track_regions = bool(tool_action_format or args.reasoning_corpus or local_mix or args.loss_mode == "token_weighted")
    user_config["loss_policy"] = loss_policy
    saved_trim = saved_sft_config.get("sft_eval_trim_padding", False)
    if args.sft_eval_trim_padding is None:
        args.sft_eval_trim_padding = saved_trim
    trim_supported = not (args.expert_parallel or model.config.experts or model.config.dsa_top_k is not None
                          or model.config.qsa_budget is not None or model.config.attention_variant is not None)
    if ddp:
        loss_policies = [None] * ddp_world_size
        dist.all_gather_object(loss_policies, (loss_policy, args.reasoning_corpus, args.sft_eval_trim_padding,
                                              trim_supported, saved_trim))
        if any(policy != loss_policies[0] for policy in loss_policies):
            raise ValueError("SFT ranks disagree on the loss policy, reasoning source or evaluation padding")
    if type(saved_trim) is not bool:
        parser.error("Invalid SFT evaluation padding policy in checkpoint")
    if resuming and args.sft_eval_trim_padding != saved_trim:
        parser.error("--sft-eval-trim-padding conflicts with the SFT checkpoint")
    if args.sft_eval_trim_padding and not trim_supported:
        parser.error("--sft-eval-trim-padding requires dense attention and FFNs without expert parallelism")
    for name, fallback, source in [
        ("max_seq_len",       2048,  {"max_seq_len": meta.get("model_config", {}).get("sequence_len")}),
        ("device_batch_size", 32,    pretrain_user_config),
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

    # A new SFT run starts with one global microbatch regardless of its source schedule.
    args.total_batch_size = resolve_sft_value(
        args.total_batch_size, args.device_batch_size * args.max_seq_len * ddp_world_size,
        None, saved_sft_config if resuming else None, "total_batch_size",
    )

    try:
        if not resuming and args.init_source == "base" and args.max_seq_len > model.config.sequence_len:
            model.extend_training_context(args.max_seq_len)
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
    if args.isolate_conversations:
        with optimizer_restore_guard("SFT packed attention preflight"):
            if model.attention_backend == "fa2":
                from nanochat.attention.fa2_train import preflight_packed_fa2

                checks = preflight_packed_fa2(model, device)
                print0(f"[SFT] Packed FA2 forward/backward preflight passed ({checks} attention configurations).")
            else:
                model.preflight_packed_sdpa(device, args.device_batch_size, sequence_len=args.max_seq_len)
    val_eval_steps = args.eval_tokens // world_tokens_per_fwdbwd
    test_eval_steps = args.sft_test_tokens // world_tokens_per_fwdbwd
    if args.sparse_lm_head_capacity is None:
        args.sparse_lm_head_capacity = 0
    if args.sparse_lm_head_capacity >= tokens_per_fwdbwd:
        parser.error("--sparse-lm-head-capacity must be smaller than the local microbatch")
    if not resuming and args.adamw_weight_decay is None:
        args.adamw_weight_decay = 0.0
    if val_eval_steps == 0:
        parser.error(f"--eval-tokens must cover at least one global batch ({world_tokens_per_fwdbwd} tokens)")
    if args.sft_test_tokens and test_eval_steps == 0:
        parser.error(f"--sft-test-tokens must cover at least one batch ({world_tokens_per_fwdbwd} tokens)")
    user_config = vars(args).copy()  # include inherited, effective training values in checkpoint metadata

    from nanochat.training_routes.parallel import checkpoint_weights
    if expert_group is not None and args.chatcore_every > 0:
        parser.error("Expert parallel training requires disabling periodic generation and CORE/chatcore")
    orig_model = model
    if model.config.position is not None or model.config.qsa_dynamic_rope:
        model.grow_rotary_cache(args.max_seq_len)
    for block in model.transformer.h:
        if hasattr(block.mlp, 'monitor'):
            block.mlp.monitor = True
    from nanochat.gpu_profiles.stage_graph import admit_training_graph, configure_stage_execution, enable_training_graphs
    saved_execution = (meta.get("user_config") or {}) if resuming else None
    try:
        resolve_execution_args(args, saved=saved_execution)
        if strict_replay:
            if args.execution_mode not in (None, "auto", "eager") or args.cuda_graph == "on":
                raise ValueError("SFT strict replay requires eager execution")
            args.execution_mode = "eager"
            args.cuda_graph = "off"
        graph_available = admit_training_graph(args, device, ddp_world_size,
                                               eager_required=activation_sampling(ops_config))
    except ValueError as error:
        parser.error(str(error))
    resolved_mode = "eager"
    if cpu_execution is not None:
        try:
            cpu_execution.configure_model(model)
            cpu_execution.check_model_memory(model, args.device_batch_size, args.max_seq_len)
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
        if args.execution_mode not in (None, "auto"):
            resolved_mode = configure_stage_execution(model, args, device, ddp_world_size,
                                                      eager_required=activation_sampling(ops_config))
        elif cpu_execution.compile == "inductor":
            if args.expert_parallel or activation_sampling(ops_config):
                parser.error("The selected SFT options require eager execution")
            model = compile_gpt(model, dynamic=False, options=COMPILE_OPTIONS)
            resolved_mode = "compile"
    elif args.execution_mode not in (None, "auto"):
        resolved_mode = configure_stage_execution(model, args, device, ddp_world_size,
                                                  eager_required=activation_sampling(ops_config))
    elif graph_available:
        enable_training_graphs(model, required=getattr(args, "_graph_required", False))
        resolved_mode = "inductor-graph"
    elif not args.expert_parallel and not activation_sampling(ops_config):
        model = compile_gpt(model, dynamic=False, options=COMPILE_OPTIONS)
        resolved_mode = "compile"
    user_config.update(execution_mode=args.execution_mode, cuda_graph=args.cuda_graph,
                       model_execution=model_execution(resolved_mode, saved=saved_execution))
    # Variable validation shapes need not create new specializations of the training graph.
    sft_eval_model = orig_model if args.sft_eval_trim_padding else model
    num_flops_per_token = model.estimate_flops(sequence_len=args.max_seq_len)
    print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
    token_bytes = get_token_bytes(device=device, tokenizer=tokenizer)
    assistant_end_id = tokenizer.encode_special("<|assistant_end|>")

    # Explicit SFT overrides use the model-width policy.
    base_lr_scale = 1.0 if resuming else inherited_base_lr_scale(lr_source)
    user_config["muon_ns_steps"] = pretrain_user_config.get("muon_ns_steps", 5)
    user_config["gdn_qkv_split"] = pretrain_user_config.get("gdn_qkv_split", "whole")
    optimizer = model.setup_optimizer(
        muon_ns_steps=user_config["muon_ns_steps"],
        gdn_qkv_split=user_config["gdn_qkv_split"],
        unembedding_lr=args.unembedding_lr * (1.0 if cli_supplied("unembedding_lr") else base_lr_scale),
        embedding_lr=args.embedding_lr * (1.0 if cli_supplied("embedding_lr") else base_lr_scale),
        matrix_lr=args.matrix_lr * (1.0 if cli_supplied("matrix_lr") else base_lr_scale),
        scalar_lr=(0.5 if resuming else pretrain_user_config.get("scalar_lr", 0.5)) * base_lr_scale,
        weight_decay=0.0, adamw_weight_decay=args.adamw_weight_decay,
    )
    if not resuming and model.compute_dtype == torch.bfloat16:
        set_bf16_sft_adamw_epsilon(optimizer)
    base_group_lrs, expert_layout_changed = (None, False) if resuming or adamw_parent else base_optimizer_layout(
        lr_source, optimizer.param_groups, expert_parallel=args.expert_parallel,
    )
    if base_group_lrs is not None:
        explicit_params = set()
        if cli_supplied("unembedding_lr"):
            explicit_params.add(id(orig_model.lm_head.weight))
        if cli_supplied("embedding_lr"):
            explicit_params.add(id(orig_model.transformer.wte.weight))
        for group, peak_lr in zip(optimizer.param_groups, base_group_lrs, strict=True):
            if (is_matrix_group(group) and cli_supplied("matrix_lr")
                    or any(id(param) in explicit_params for param in group["params"])):
                continue
            group["lr"] = peak_lr

    if not resuming:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] = scaled_lr(group["lr"], args.sft_lr_multiplier)

    # Optionally warm-start optimizer from pretrained checkpoint (momentum buffers etc.)
    # A warm start transfers optimizer buffers. A resume retains the committed SFT policy.
    base_dir = get_base_dir()
    if ops_config:
        from nanochat.training_ops.runtime import install_failure_recorder
        install_failure_recorder(base_dir, "sft", ddp_rank, micro_batch=args.device_batch_size,
                                 sequence_len=args.max_seq_len, global_batch_tokens=args.total_batch_size,
                                 world_size=ddp_world_size)
    if not resuming and args.load_optimizer and args.init_source == "base":
        if expert_layout_changed:
            parser.error("Changing expert ownership prevents Base optimizer transfer. Use --load-optimizer=0")
        sft_group_settings = [{key: value for key, value in group.items() if key != "params"}
                              for group in optimizer.param_groups]
        with optimizer_restore_guard("SFT warm start", checkpoint_id=meta["checkpoint_id"]):
            optimizer_data = load_optimizer_checkpoint(
                meta["checkpoint_dir"], meta["step"], device, rank=ddp_rank, required=True,
                expected_checkpoint_id=meta["checkpoint_id"],
            )
        with optimizer_restore_guard("SFT warm start"):
            optimizer.load_state_dict(optimizer_data, allow_muon_precision_change=True, synchronize=ddp)
            del optimizer_data
        for group, settings in zip(optimizer.param_groups, sft_group_settings):
            group.update(settings)
        print0("Loaded Base optimizer buffers and applied SFT group settings")
    from nanochat.training_routes.mtp import freeze_auxiliary_decoder
    freeze_auxiliary_decoder(orig_model, optimizer)
    optimizer.set_gradient_policy(args.max_grad_norm)
    watch_updates(optimizer)

    # SFT data mixture and DataLoader
    prior_admission = (meta.get("local_data_exposure") or {}).get("admission") if resuming else None
    isolation_report_path = args.data_isolation_report or (prior_admission or {}).get("report", {}).get("path")
    strict_data = bool(isolation_report_path or args.strict_data_isolation
                       or os.getenv("NANOCHAT_STRICT_DATA_ISOLATION") == "1")
    if strict_data and (not isolation_report_path or not args.sft_dataset_path or test_eval_steps):
        parser.error("Strict SFT requires a local isolation report and external sealed Test evaluation")
    validation_partition = None
    public_mix = False
    if local_mix:
        train_dataset, val_dataset = local_recipe.replay(recipe, tokenizer, args.max_seq_len + 1)
        if not args.isolate_conversations and any("instruction_phase" in row for row in train_dataset):
            raise ValueError("ISN supervision requires --isolate-conversations=1")
    elif args.reasoning_corpus:
        from data.reasoning_corpus import load_split as load_reasoning_split
        train_dataset = load_reasoning_split(args.reasoning_corpus, "train")
        val_dataset = load_reasoning_split(args.reasoning_corpus, "dev")
        print0(f"Reasoning SFT: {len(train_dataset):,} train rows, {len(val_dataset):,} dev rows")
    elif args.verifiable_task_dir:
        verified = load_sft_splits(args.verifiable_task_dir, include_test=bool(test_eval_steps))
        train_dataset, val_dataset = verified["train"], verified["dev"]
        print0(f"Verifiable SFT: {len(train_dataset):,} train rows, {len(val_dataset):,} dev rows")
    elif args.sft_dataset_path:
        train_dataset = LCCC(args.sft_dataset_path, "train", include_identity=True)
        val_dataset = LCCC(args.sft_dataset_path, "val", include_identity=True)
        if train_dataset.structured != val_dataset.structured:
            raise ValueError("SFT train and validation must use the same dialogue representation")
        if train_dataset.structured:
            if (prepared_report is None or prepared_report["tokenizer_sha256"] != chat_binding["tokenizer_sha256"]
                    or prepared_report["chat_protocol"] != chat_binding["protocol"]
                    or prepared_report["context"] != args.max_seq_len):
                raise ValueError("Structured SFT requires the tokenizer, chat protocol and context used in preparation")
        print0(f"Local LCCC SFT: {len(train_dataset):,} train rows, {len(val_dataset):,} validation rows")
    else:
        public_mix = True
        # Both adapters shuffle their source split with a fixed seed. A shallow
        # Task view shares the Arrow table and permutation, while its index range
        # keeps the development examples out of every training epoch.
        smol_source = SmolTalk(split="train")
        admission_error = [None]
        if master_process:
            try:
                smol_source.preflight_chat_fields()
            except Exception as error:
                admission_error[0] = f"{type(error).__name__}: {error}"
        if ddp:
            dist.broadcast_object_list(admission_error, src=0)
        if admission_error[0] is not None:
            raise ValueError(f"SFT source admission failed: {admission_error[0]}")
        smol_train, smol_dev, smol_boundary = split_task_holdout(smol_source, max_holdout=24_000)
        gsm_train, gsm_dev, gsm_boundary = split_task_holdout(
            GSM8K(subset="main", split="train"), max_holdout=420,
        )
        validation_partition = {
            "version": 1, "shuffle_seed": 42, "holdout_fraction": 0.05,
            "smoltalk": {"source_split": "train", "source_size": len(smol_train) + len(smol_dev),
                         "train_stop": smol_boundary, "dev_start": smol_boundary,
                         "dev_size": len(smol_dev)},
            "mmlu": {"train_split": "auxiliary_train", "dev_split": "validation"},
            "gsm8k": {"source_split": "train", "source_size": len(gsm_train) + len(gsm_dev),
                      "train_stop": gsm_boundary, "dev_start": gsm_boundary,
                      "dev_size": len(gsm_dev),
                      "source_fingerprint": fingerprint_manifested_parquet(
                          Path(base_dir) / "task_data" / "openai--gsm8k" / "main" / "train"
                          / "manifest.json",
                      )},
        }
        train_tasks = [smol_train]
        mmlu_train = (MMLU(subset="all", split="auxiliary_train")
                      if args.mmlu_epochs else None)
        if args.sft_sampling_recipe:
            if args.mmlu_epochs:
                train_tasks.append(mmlu_train)
            if args.gsm8k_epochs:
                train_tasks.append(gsm_train)
        else:
            train_tasks.extend(mmlu_train for _ in range(args.mmlu_epochs))
            train_tasks.extend(gsm_train for _ in range(args.gsm8k_epochs))
        train_dataset = TaskMixture(train_tasks)
        print0(f"Training mixture: {len(train_dataset):,} rows (MMLU x{args.mmlu_epochs}, GSM8K x{args.gsm8k_epochs})")
        val_dataset = TaskMixture([
            smol_dev,
            MMLU(subset="all", split="validation"),
            gsm_dev,
        ])
        print0(f"Development mixture: {len(val_dataset):,} held-out rows; "
               f"SmolTalk train boundary {smol_boundary}, GSM8K train boundary {gsm_boundary}")
    datasets = {"train": train_dataset, "val": val_dataset}
    if isinstance(val_dataset, TaskMixture):
        val_task_names = {type(task).__name__ for task in val_dataset.tasks}
        def val_task_for_index(index):
            return type(val_dataset.tasks[val_dataset.index_map[index][0]]).__name__
    else:
        labelled_validation = (local_mix or args.verifiable_task_dir or args.reasoning_corpus
                               or getattr(val_dataset, "structured", False))
        val_task_names = ({row["task"] for row in val_dataset} if labelled_validation else {type(val_dataset).__name__})
        def val_task_for_index(index):
            return val_dataset[index]["task"] if labelled_validation else type(val_dataset).__name__
    if public_mix:
        datasets["test"] = TaskMixture([
            SmolTalk(split="test"), MMLU(subset="all", split="test"),
            GSM8K(subset="main", split="test"),
        ])
    elif args.verifiable_task_dir and test_eval_steps:
        datasets["test"] = verified["test"]
    elif args.sft_dataset_path and not strict_data and (test_eval_steps or (Path(args.sft_dataset_path) / "test").is_dir()):
        datasets["test"] = LCCC(args.sft_dataset_path, "test", include_identity=True)

    validation_rows = val_eval_steps * args.device_batch_size * ddp_world_size
    max_val_examples, max_val_targets = validation_capacity(validation_rows, args.max_seq_len, len(val_dataset))
    max_val_task_examples = max_val_examples // max(1, len(val_task_names))
    for name, default, maximum in (
        ("min_val_examples", 128, max_val_examples),
        ("min_val_targets", 4096, max_val_targets),
        ("min_val_task_examples", 8, max_val_task_examples),
    ):
        if getattr(args, name) is None:
            setattr(args, name, default)
        requested = getattr(args, name)
        if requested > maximum:
            problem = f"--{name.replace('_', '-')}={requested} exceeds validation capacity {maximum}"
            if resuming:
                print0(f"WARNING: checkpoint training policy has an unreachable threshold: {problem}")
            else:
                parser.error(f"{problem}. Expand validation data or its scoring budget. "
                             "Small smoke runs can explicitly configure --min-val-examples, "
                             "--min-val-targets and --min-val-task-examples.")
    user_config.update(vars(args))
    print0(f"SFT validation qualification: at least {args.min_val_examples} examples, "
           f"{args.min_val_targets} targets, and {args.min_val_task_examples} examples per task")
    if not use_dummy_wandb:
        wandb_run.config.update(user_config, allow_val_change=True)

    def training_data_fingerprint():
        """Hash train and active evaluation shards plus their manifests."""
        if local_mix:
            return recipe["recipe_sha256"]
        if args.reasoning_corpus:
            root = Path(args.reasoning_corpus).resolve()
            paths = [root / name for name in ("manifest.json", "train.jsonl", "dev.jsonl")]
        elif args.verifiable_task_dir:
            root = Path(args.verifiable_task_dir).resolve()
            paths = [root / name for name in ("manifest.json", "train.jsonl", "dev.jsonl", "test.jsonl")]
        elif args.sft_dataset_path:
            paths = [Path(path) for path in {
                path for dataset in datasets.values() for path, _ in dataset._groups
            }]
            root = Path(args.sft_dataset_path).resolve()
            if train_dataset.structured:
                paths.append(root / "coverage.json")
            if args.reject_cross_split_duplicates:
                from data.parquet.quality import verify_manifest
                verify_manifest(root, reject_cross_split=True)
        else:
            root = (Path(base_dir) / "task_data").resolve()
            source_dirs = [
                root / "HuggingFaceTB--smol-smoltalk" / "default" / "train",
                root / "HuggingFaceTB--smol-smoltalk" / "default" / "test",
                root / "openai--gsm8k" / "main" / "train",
                root / "openai--gsm8k" / "main" / "test",
                root / "cais--mmlu" / "all" / "validation",
                root / "cais--mmlu" / "all" / "test",
            ]
            if args.mmlu_epochs:
                source_dirs.append(root / "cais--mmlu" / "all" / "auxiliary_train")
            if args.chatcore_every > 0:
                source_dirs.extend([
                    root / "allenai--ai2_arc" / "ARC-Easy" / "test",
                    root / "allenai--ai2_arc" / "ARC-Challenge" / "test",
                    root / "cais--mmlu" / "all" / "test",
                    root / "openai--gsm8k" / "main" / "test",
                    root / "openai--openai_humaneval" / "openai_humaneval" / "test",
                ])
            paths = [path for directory in dict.fromkeys(source_dirs)
                     for path in (*directory.glob("*.parquet"), directory / "manifest.json")]
        # Only the public partition selects training and validation data.
        # A local RL holdout proof is generated from this fingerprint after admission.
        return fingerprint_sft_files(root, paths, partition=validation_partition if public_mix else None)

    # Same-named shards on separate mounts must have the same contents on every rank.
    try:
        local_fingerprint = (training_data_fingerprint(), None)
    except Exception as error:
        local_fingerprint = (None, f"rank {ddp_rank}: {type(error).__name__}: {error}")
    fingerprints = [local_fingerprint] if not ddp else [None] * ddp_world_size
    if ddp:
        dist.all_gather_object(fingerprints, local_fingerprint)
    fingerprint_errors = [error for _, error in fingerprints if error is not None]
    if fingerprint_errors:
        raise ValueError(f"Could not fingerprint SFT training data: {', '.join(fingerprint_errors)}")
    data_fingerprint = fingerprints[0][0]
    if any(digest != data_fingerprint for digest, _ in fingerprints):
        raise ValueError("SFT training or evaluation data differs across ranks")

    if resuming and (saved_sft_config.get("validation_partition") or {}).get("local_overlap_check"):
        args.verify_rl_holdout = True
    if args.verify_rl_holdout:
        if validation_partition is not None:
            parser.error("--verify-rl-holdout is for local SFT sources only")
        from nanochat.training_routes.holdout import local_proof
        result = [None, None]
        if master_process:
            try:
                _, dev, boundary = split_task_holdout(GSM8K(subset="main", split="train"), max_holdout=420)
                gsm_hash = fingerprint_manifested_parquet(
                    Path(base_dir) / "task_data" / "openai--gsm8k" / "main" / "train" / "manifest.json")
                result[0] = local_proof(datasets, dev, boundary, gsm_hash, data_fingerprint,
                                        continual_path=args.continual_config)
                if training_data_fingerprint() != data_fingerprint:
                    raise ValueError("Local data changed during RL holdout check")
            except Exception as error:
                result[1] = str(error)
        if ddp:
            dist.broadcast_object_list(result, src=0)
        if result[1] is not None:
            raise ValueError(f"RL holdout check failed: {result[1]}")
        validation_partition = result[0]

    sampling_recipe_sha256 = None
    content_cluster_map_sha256 = None
    if local_mix:
        sampling_recipe_sha256 = recipe["recipe_sha256"]
        content_cluster_map_sha256 = local_recipe.digest(recipe["spec"].get("clusters", {}))
    elif args.sft_sampling_recipe:
        labels = [type(task).__name__ for task in train_dataset.tasks]
        cluster_ids = [
            [normalized_content_hash(task[index]) for index in range(len(task))]
            for task in train_dataset.tasks
        ]
        train_dataset.index_map, content_cluster_map_sha256 = frozen_task_map(
            train_dataset.lengths, labels, recipe, source_fingerprint=data_fingerprint,
            cluster_ids=cluster_ids,
        )
        train_dataset.num_conversations = len(train_dataset.index_map)
        sampling_recipe_sha256 = recipe["recipe_sha256"]
        print0(f"Frozen task recipe {sampling_recipe_sha256[:12]}: {len(train_dataset):,} logical exposures")

    chatcore_policy = training_context(model.config, args.chatcore_context_len)
    chatcore_settings = training_generation(args, "chatcore")
    resume_config = {
        name: getattr(args, name) for name in (
            "max_seq_len", "device_batch_size", "total_batch_size",
            "num_iterations", "embedding_lr", "unembedding_lr", "matrix_lr", "max_grad_norm",
            "adamw_weight_decay", "sparse_lm_head_capacity",
            "warmup_steps", "warmdown_ratio", "final_lr_frac", "sft_lr_multiplier",
            "sft_dataset_path", "verifiable_task_dir", "reasoning_corpus", "sft_sampling_recipe",
            "mmlu_epochs", "gsm8k_epochs",
            "attention_backend", "sft_shuffle_seed", "max_sft_chars",
            "sft_packing_policy", "max_empty_windows_per_update",
            "reject_cross_split_duplicates",
            "eval_tokens", "sft_test_tokens", "eval_every",
            "early_stop_patience", "early_stop_min_delta", "min_val_examples",
            "min_val_targets", "min_val_task_examples",
            "budget_reserve_seconds", "budget_expected_step_seconds",
            "chatcore_every", "chatcore_max_cat", "chatcore_max_sample",
            "chatcore_context_len", "chatcore_max_new_tokens", "chatcore_temperature",
            "chatcore_top_k", "chatcore_seed", "chatcore_tools",
        )
    }
    if (resuming and "data_profile_identity" in saved_sft_config) or hasattr(args, "data_profile_identity"):
        resume_config["data_profile_identity"] = getattr(args, "data_profile_identity", None)
    # Bind the continuous-position policy to exact replay.
    resume_config.update(world_size=ddp_world_size, isolate_conversations=args.isolate_conversations,
                         reset_conversation_positions=0)
    if args.sft_eval_trim_padding:
        resume_config["sft_eval_trim_padding"] = True
    if ops_config:
        resume_config["training_ops_sha256"] = local_recipe.digest(ops_config)
    control_by_split = {}
    if args.conditional_embedding:
        control_error = None
        try:
            control_by_split = {split: control_codes(dataset) for split, dataset in datasets.items()}
            if not any(control_by_split["train"]):
                raise ValueError("Training has no first-user 精简等级 0..3 instructions")
            resume_config["control_policy"] = {
                "version": CONTROL_POLICY,
                "codes_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in control_by_split.items()},
            }
        except Exception as error:
            control_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
        local_control = (resume_config.get("control_policy"), control_error)
        control_states = [local_control]
        if ddp:
            control_states = [None] * ddp_world_size
            dist.all_gather_object(control_states, local_control)
        if any(error or policy != local_control[0] for policy, error in control_states):
            raise ValueError(f"Conditional SFT data or rank mismatch: {control_states}")
        print0("SFT control examples (0..3): " + str([control_by_split["train"].count(i) for i in range(1, 5)]))
    resume_config["loss_policy"] = loss_policy
    resume_config["sampling_recipe_sha256"] = sampling_recipe_sha256
    resume_config["content_cluster_map_sha256"] = content_cluster_map_sha256
    resume_config["compute_dtype"] = str(precision.dtype)
    resume_config["strict_fp32"] = precision.strict_fp32
    resume_config["tf32_enabled"] = precision.tf32_enabled
    if fp8_recipe:
        resume_config["fp8_recipe"] = fp8_recipe
    if args.full_sequence_backend:
        resume_config["full_sequence_backend"] = args.full_sequence_backend
    data_budget_policy = (
        saved_sft_config.get("data_budget_policy")
        if resuming else STEP_DATA_POLICY if args.num_iterations > 0 else ADMITTED_DATA_POLICY
    )
    validate_data_budget_policy(data_budget_policy, args.num_iterations)
    resume_config["data_budget_policy"] = data_budget_policy
    resume_config["lr_policy"] = SFT_LR_POLICY
    if validation_partition is not None:
        resume_config["validation_partition"] = validation_partition
    resume_meta = dict(saved_sft_state, config=saved_sft_config) if resuming else None
    resume_config["device_type"] = device_type
    resume_config["actual_attention_backend"] = orig_model.attention_backend
    if strict_replay:
        resume_config["strict_replay"] = True


    def effective_optimizer_groups(saved=None):
        return [{
            "kind": group["kind"],
            "state_dtype": group.get("state_dtype", "param") if group["kind"] == "adamw" else None,
            "initial_lr": group["initial_lr"],
            "weight_decay": group["weight_decay"],
            **({"eps": group["eps"]} if group["kind"] == "adamw" and (saved is None or "eps" in saved[index]) else {}),
        } for index, group in enumerate(optimizer.param_groups)]


    optimizer_group_policy = resume_meta.get("optimizer_groups") if resuming else effective_optimizer_groups()
    if resuming:
        rank_states = validate_resume_metadata(
            resume_meta, meta["step"], data_fingerprint, resume_config,
            ddp_world_size, optimizer_group_policy, device=device,
        )
        expected = {"chat": chat_binding, "data_fingerprint": data_fingerprint, "split": "train"}
        if any(not isinstance(item["packer"], dict) or item["packer"].get("data_binding") != expected
               for item in rank_states):
            raise ValueError("SFT checkpoint contains an unbound or mismatched packed buffer")

    # A logical SFT epoch is the task mixture's index range [0, len(dataset)).
    # Full-epoch mode uses r, r+world_size, ...; repeating mode shuffles each
    # epoch first and then gives disjoint permutation slices to the ranks.
    excluded_train_ids = frozenset()


    def build_packer(split, buffer_size=100, repeat=None, packing_policy=None):
        dataset = datasets[split]
        capacity = args.max_seq_len + 1
        assistant_end = assistant_end_id
        def render(conversation, index):
            if isinstance(dataset, TaskMixture):
                task = type(dataset.tasks[dataset.index_map[index][0]]).__name__
            else:
                task = type(dataset).__name__
            return render_sft_example(tokenizer, conversation, capacity, assistant_end, task=task,
                                      verifiable=bool(args.verifiable_task_dir), reasoning=bool(args.reasoning_corpus),
                                      agent_recipe=bool(local_mix), max_chars=args.max_sft_chars)
        def source_info(index):
            if local_mix:
                row = dataset[index]
                # Frozen recipes encode synthetic split-local ordinals as JSON
                # integers and original sample IDs as strings.
                _, recipe_id = json.loads(row["sample_id"])
                return {"task": row["task"], "task_instance": row["source_id"],
                        "sample_id": row["sample_id"], "source_index": row["source_index"],
                        "sample_id_is_ordinal": type(recipe_id) is int}
            if args.verifiable_task_dir or args.reasoning_corpus:
                row = dataset[index]
                return {"task": row["task"], "task_instance": row["task"],
                        "sample_id": row["sample_id"], "source_index": index}
            if isinstance(dataset, TaskMixture):
                task_index, source_index = dataset.index_map[index]
                task_view = dataset.tasks[task_index]
                task = type(task_view).__name__
                return {
                    "task": task,
                    "task_instance": task_index,
                    "source_index": source_index,
                    "source_identity": [task, task_view.subset, task_view.split,
                                        task_view.start + source_index * task_view.step],
                }
            if isinstance(dataset, LCCC):
                group = bisect_right(dataset._group_ends, index)
                path, row_group = dataset._groups[group]
                start = dataset._group_ends[group - 1] if group else 0
                return {
                    **({"task": dataset[index]["task"]} if dataset.structured else {}),
                    "path": str(path),
                    "row_group": row_group,
                    "row_in_group": index - start,
                }
            return {"logical_index": index}
        return ConversationPacker(
            dataset, render, tokenizer.get_bos_token_id(), capacity,
            args.device_batch_size, rank=ddp_rank, world_size=ddp_world_size,
            buffer_size=1 if local_mix and split == "train" else buffer_size,
            repeat=(split == "train" and args.num_iterations > 0) if repeat is None else repeat,
            seed=args.sft_shuffle_seed,
            source_info=source_info,
            indexed_render=True,
            data_binding={"chat": chat_binding, "data_fingerprint": data_fingerprint, "split": split},
            vocab_size=tokenizer.get_vocab_size(),
            assistant_end=assistant_end,
            packing_policy=packing_policy or (args.sft_packing_policy if split == "train" else "best_fit"),
            excluded_examples=excluded_train_ids if split == "train" else frozenset(),
        )


    from nanochat.stage_prefetch import Supervised, Transfer, host_tensors


    eval_transfer = Transfer(device)


    def packed_to_tensors(packed):
        plan = Supervised(
            packed.rows, packed.masks,
            packed.document_ids if args.isolate_conversations or args.conditional_embedding else None,
            packed.region_ids if track_regions else None,
        )
        inputs, targets, document_ids, regions = eval_transfer(host_tensors(plan))
        exposures = tuple(zip(packed.epoch_ids, packed.item_ids, packed.item_target_counts))
        return inputs, targets, exposures, document_ids, regions


    def packed_answer_mask(packed):
        use_cuda = device_type == "cuda"
        regions = torch.tensor(packed.region_ids, dtype=torch.int8, pin_memory=use_cuda)
        return regions[:, 1:].to(device=device, non_blocking=use_cuda).eq(REGION_IDS["answer"])

    from scripts.sft_admission import audit_sft_parent_source, audit_sft_splits
    from nanochat.training_routes.data_exposure import PROTOCOL, source_record
    audit_status = [None, None, None, None]
    if master_process:
        try:
            admission = None
            if strict_data:
                from nanochat.dataset_isolation import audit_split_isolation
                from nanochat.lifecycle_isolation import bind_report

                admission = bind_report(isolation_report_path, audit_split_isolation(args.sft_dataset_path, check_text=False))
                if resuming and admission != prior_admission:
                    raise ValueError("SFT isolation proof differs from the checkpoint")
            if resuming:
                audit_status[2] = meta.get("sft_base_exposure_audit")
            elif args.sft_dataset_path:
                heldout = {split: {path for path, _ in dataset._groups}
                           for split, dataset in datasets.items() if split != "train"}
                audit_status[2] = audit_sft_parent_source(
                    meta, args.sft_dataset_path, heldout,
                )
                print0(f"SFT Base exposure audit: {audit_status[2]['status']}")
            if args.sft_dataset_path:
                from nanochat.dataset_isolation import checked_sha256
                from nanochat.training_routes.data_exposure import (
                    TEST_ROLES, checkpoint_history, check_sources, require_strict_history, require_test_independence,
                )

                roles = {"train": "STAGE_TRAIN", "val": "STAGE_VALIDATION", "test": "PUBLIC_TEST"}
                sources = [source_record(path, checked_sha256(path)[0], roles[split], "distill",
                                         representation="dialogue_parquet")
                           for split, dataset in datasets.items() for path in sorted({p for p, _ in dataset._groups})]
                if admission is not None:
                    protected = admission["sealed_test_keys"]
                    sources.append(source_record(protected["path"], protected["sha256"], "SEALED_FINAL_TEST", "cpt",
                                                 representation="protected_keys"))
                if not resuming or strict_data:
                    history = checkpoint_history(meta)
                    if strict_data:
                        require_strict_history(history)
                    held = set()
                    check_sources((item for item in sources if item["data_role"] not in TEST_ROLES), held, train=False)
                    reserved = set()
                    check_sources((item for item in [*sources, *history["sources"]] if item["data_role"] in TEST_ROLES),
                                  reserved, train=False)
                    require_test_independence(held, reserved)
                    held.update(reserved)
                    check_sources(history["sources"], held, train=True)
                    check_sources(history["sources"], held, train=False)
                    check_sources(sources, held, train=True)
                audit_status[3] = {"protocol": PROTOCOL, "complete": strict_data or "test" in datasets, "sources": sources,
                                   **({"strict": True, "admission": admission} if strict_data else {})}
            # Detect cross-stage leakage before tokenizing the entire SFT split.
            started = time.monotonic()
            audit_status[0], reused = audit_sft_splits(
                build_packer("train"), build_packer("val"),
                build_packer("test") if "test" in datasets else None, base_dir,
                {"context": args.max_seq_len, "max_chars": args.max_sft_chars,
                 "recipe": sampling_recipe_sha256, "packing": args.sft_packing_policy},
                exclude_train=public_mix and not args.sft_sampling_recipe,
            )
            print0(f"SFT rendered split audit: {'reused' if reused else 'scanned'} "
                   f"in {time.monotonic() - started:.2f}s")
        except Exception as error:
            audit_status[1] = f"{type(error).__name__}: {error}"
    if ddp:
        dist.broadcast_object_list(audit_status, src=0)
    sft_data_audit, overlap_error, base_exposure_audit, local_data_exposure = audit_status
    if overlap_error:
        raise ValueError(f"SFT split check failed: {overlap_error}")
    excluded_train_ids = frozenset(sft_data_audit["excluded_train"])
    audit_summary = sft_data_audit["splits"]
    audit_val = audit_summary["val"]
    if (audit_val["counts"].get("effective_examples", 0) < args.min_val_examples
            or audit_val["counts"].get("supervised_targets", 0) < args.min_val_targets
            or any(audit_val["task_examples"].get(task, 0) < args.min_val_task_examples for task in val_task_names)):
        print0("WARNING: admitted validation data cannot meet SFT qualification thresholds. "
               f"Counts: {audit_val['counts']}; per task: {audit_val['task_examples']}")
    train_packer = build_packer("train")
    admission_store = None
    admission_plan = None
    lr_epoch_examples = len(train_dataset)
    needs_admission_plan = data_budget_policy == ADMITTED_DATA_POLICY or args.reasoning_corpus
    if needs_admission_plan or args.tokenized_cache_dir:
        admission_started = time.monotonic()
        admission_error = None
        try:
            admission_store = prepare_examples(
                train_packer, args.tokenized_cache_dir or Path(base_dir) / "sft_admission",
                {"data_fingerprint": data_fingerprint, "chat": chat_binding,
                 "max_sft_chars": args.max_sft_chars,
                 "mmlu_epochs": args.mmlu_epochs, "gsm8k_epochs": args.gsm8k_epochs,
                 "packing": args.sft_packing_policy, "split_audit": local_recipe.digest(sft_data_audit),
                 "sampling_recipe_sha256": sampling_recipe_sha256,
                 "content_cluster_map_sha256": content_cluster_map_sha256},
            )
            local_admission = {"plan": admission_store.plan, "fingerprint": admission_store.fingerprint}
        except Exception as error:
            local_admission = None
            admission_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
        admissions = [(local_admission, admission_error)] if not ddp else [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(admissions, (local_admission, admission_error))
        errors = [error for _, error in admissions if error is not None]
        if errors:
            if admission_store is not None:
                admission_store.close()
            raise ValueError("SFT admission preparation failed: " + "; ".join(errors))
        plan_error = None
        try:
            plans = [item for item, _ in admissions]
            if train_packer.repeat and any(plan != plans[0] for plan in plans[1:]):
                raise ValueError("SFT ranks disagree on full-corpus admission")
            prepared_plan = combine_admission_plans(plans[:1] if train_packer.repeat else plans, len(train_dataset))
            if local_mix and prepared_plan["accepted_examples"] != len(train_dataset):
                raise ValueError("frozen local mixture lost examples during admission")
            if needs_admission_plan and resuming and resume_meta.get("admission_plan") != prepared_plan:
                raise ValueError("SFT effective admission budget or rendered data differs from the checkpoint")
        except Exception as error:
            plan_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
        plan_errors = [plan_error] if not ddp else [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(plan_errors, plan_error)
        if any(plan_errors):
            admission_store.close()
            raise ValueError("SFT admission plan differs across ranks or resume: " +
                             "; ".join(error for error in plan_errors if error))
        train_packer.prepared_examples = admission_store
        train_packer.bind_admission_plan = bool(needs_admission_plan)
        if needs_admission_plan:
            admission_plan = prepared_plan
            lr_epoch_examples = admission_plan["accepted_examples"]
        atexit.register(admission_store.close)
        print0(f"SFT admission: {prepared_plan['accepted_examples']:,}/{len(train_dataset):,} usable examples; "
               f"local cache {'reused' if admission_store.reused else 'prepared'} in "
               f"{time.monotonic() - admission_started:.2f}s")
        mark_startup_phase("admission_prepare")
    if args.num_iterations > 0:
        lr_total_steps = args.num_iterations
    else:
        # Every emitted finite batch has supervised targets. Only the tail can be
        # absent on a rank, so the longest rank determines the update horizon.
        local_batches, preview_error = 0, None
        try:
            local_batches = train_packer.finite_batch_count()
        except Exception as error:
            preview_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
        rank_previews = [(local_batches, preview_error)] if not ddp else [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(rank_previews, (local_batches, preview_error))
        errors = [error for _, error in rank_previews if error is not None]
        if errors:
            raise ValueError("SFT finite epoch planning failed: " + "; ".join(errors))
        max_batches = max(count for count, _ in rank_previews)
        lr_total_steps = (max_batches + grad_accum_steps - 1) // grad_accum_steps
        if lr_total_steps < 1:
            raise ValueError("SFT finite epoch has no effective optimizer updates")
        mark_startup_phase("epoch_plan")
    if resuming and resume_meta.get("lr_total_steps") != lr_total_steps:
        raise ValueError("SFT learning-rate update budget differs from the checkpoint")
    if resuming:
        packer_error = None
        try:
            train_packer.load_state_dict(rank_states[ddp_rank]["packer"])
        except (ValueError, TypeError, KeyError) as error:
            packer_error = f"rank {ddp_rank}: {error}"
        packer_errors = [packer_error] if not ddp else [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(packer_errors, packer_error)
        if any(packer_errors):
            raise ValueError("SFT resume packing state is invalid: " + "; ".join(filter(None, packer_errors)))
        with optimizer_restore_guard("SFT", checkpoint_id=meta["checkpoint_id"]):
            optimizer_data = load_optimizer_checkpoint(
                meta["checkpoint_dir"], meta["step"], device, rank=ddp_rank, required=True,
                expected_checkpoint_id=meta["checkpoint_id"], exact_resume=True,
            )
        with optimizer_restore_guard("SFT"):
            optimizer.load_state_dict(optimizer_data, require_initialized=meta["step"] > 0, synchronize=ddp)
            del optimizer_data
            if not all("initial_lr" in group for group in optimizer.param_groups):
                raise ValueError("SFT resume optimizer is missing its initial learning rates")
            if effective_optimizer_groups(optimizer_group_policy) != optimizer_group_policy:
                raise ValueError("SFT optimizer group policy differs from the checkpoint")
        print0(f"Restored SFT optimizer from committed step {args.resume_step}")
    from nanochat.training_ops.precision_report import training_precision_report, validate_precision_report
    current_precision_report = partial(
        training_precision_report, precision, orig_model, optimizer,
        fp8_recipe=fp8_recipe, fp8_preflight=fp8_preflight,
    )
    precision_report = current_precision_report()
    if resuming:
        validate_precision_report(meta.get("precision_report"), precision_report)
    print0("SFT precision report: " + json.dumps(precision_report, sort_keys=True))
    # Check the common schedule and restored peak LRs once across ranks. Per-step
    # checks below then need no new collective or device-to-host synchronization.
    lr_setup_error = None
    try:
        peak_lrs = peak_learning_rates(optimizer.param_groups)
        if not math.isfinite(max(peak_lrs) * max(1., args.final_lr_frac)):
            raise ValueError("SFT learning rate overflows at the requested final multiplier")
        lr_setup = (args.warmup_steps, args.warmdown_ratio, args.final_lr_frac, peak_lrs)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        lr_setup = None
        lr_setup_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
    lr_setups = [(lr_setup, lr_setup_error)] if not ddp else [None] * ddp_world_size
    if ddp:
        dist.all_gather_object(lr_setups, (lr_setup, lr_setup_error))
    lr_setup_errors = [error for _, error in lr_setups if error is not None]
    if lr_setup_errors:
        raise ValueError("Invalid SFT learning-rate policy: " + "; ".join(lr_setup_errors))
    if any(setup != lr_setups[0][0] for setup, _ in lr_setups):
        raise ValueError("SFT ranks disagree on warmup policy or optimizer peak learning rates")
    print0("[SFT] Optimizer groups (initial LR, weight decay): " + ", ".join(
        f"{index}:{group['kind']}={group['initial_lr']:.8g},{group['weight_decay']:.8g}"
        for index, group in enumerate(optimizer.param_groups)
    ))
    mark_startup_phase("optimizer_restore")

    from scripts.chat_sft_core import training_batches

    train_loader = training_batches(
        train_packer, device, include_document_ids=bool(args.isolate_conversations or args.conditional_embedding),
        track_regions=track_regions,
        region=lambda name: profile_region(name),
    )
    atexit.register(train_loader.close)
    if args.num_iterations > 0:
        # In repeating mode a rank with no usable conversation would otherwise
        # fail alone during a later collective. Validate every rank first.
        preflight_error = None
        preflight_has_data = False
        try:
            if admission_store is not None:
                preflight_has_data = admission_store.plan["accepted_examples"] > 0
            else:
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
        docs = (torch.full(shape, -1, dtype=torch.int32, device=device)
                if args.isolate_conversations or args.conditional_embedding else None)
        regions = torch.full_like(targets, REGION_IDS["ignore"]) if track_regions else None
        return inputs, targets, (), docs, regions

    def evaluation_batches(split):
        for packed in build_packer(split, repeat=False):
            if args.sft_eval_trim_padding:
                packed = packed.trim_eval_padding()
            x, y, exposures, docs, regions = packed_to_tensors(packed)
            if args.sft_task_diagnostics:
                from eval.task_supervision import describe
                dataset = datasets[split]
                def label(index):
                    if split == "val":
                        return val_task_for_index(index)
                    return dataset[index].get("task", type(dataset).__name__)
                profile = describe(packed, dataset, label, tokenizer)
                answers = regions.eq(REGION_IDS["answer"]) if regions is not None else packed_answer_mask(packed)
                yield x, y, exposures, docs, answers, regions, profile
            elif regions is not None:
                yield x, y, exposures, docs, regions.eq(REGION_IDS["answer"]), regions
            else:
                yield x, y, exposures, docs, packed_answer_mask(packed)

    def build_val_loader():
        return evaluation_batches("val")
    def build_test_loader():
        return evaluation_batches("test")
    last_step = False
    current_epoch = 1
    progress = 0.0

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
    early_stop_state = initial_early_stop_state()
    smooth_train_loss = 0 # EMA of training loss
    objective_ema_state = {}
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
    committed_item_targets = Counter()
    content_exposure_complete = True
    task_target_counts = Counter()
    source_target_counts = Counter()
    last_saved_step = -1
    last_checkpoint_saved_at = time.monotonic()
    if resuming:
        backward_counts = Counter({int(k): v for k, v in rank_states[ddp_rank]["backward_counts"].items()})
        committed_counts = Counter({int(k): v for k, v in rank_states[ddp_rank]["committed_counts"].items()})
        committed_item_targets = Counter({
            int(k): v for k, v in rank_states[ddp_rank].get("committed_item_targets", {}).items()
        })
        content_exposure_complete = (
            resume_meta.get("content_exposure_complete", True)
            and all("committed_item_targets" in state for state in rank_states)
        )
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
        objective_ema_state = resume_meta.get("objective_ema_state", {})
        total_training_time = resume_meta["total_training_time"]
        min_val_bpb = resume_meta["min_val_bpb"] if resume_meta["min_val_bpb"] is not None else float("inf")
        last_val_bpb = resume_meta["last_val_bpb"]
        last_val_metrics = resume_meta.get("last_val_metrics")
        early_stop_state = initial_early_stop_state() | resume_meta.get("early_stop_state", {})
        last_saved_step = step
        if args.save_every_seconds > 0:
            saved_wall_time = meta.get("checkpoint_saved_wall_time")
            if isinstance(saved_wall_time, (int, float)) and math.isfinite(saved_wall_time):
                last_checkpoint_saved_at -= min(
                    args.save_every_seconds, max(0.0, time.time() - saved_wall_time),
                )

    budget_guard = None
    max_observed_step_seconds = args.budget_expected_step_seconds
    if args.gpu_budget_hours is not None:
        charged_seconds = (args.budget_spent_gpu_hours or 0.0) * 3600
        charged_seconds += (time.monotonic() - launch_started) * ddp_world_size
        if charged_seconds >= args.gpu_budget_hours * 3600:
            raise RuntimeError("SFT campaign budget was exhausted during initialization")
        budget_guard = BudgetGuard(
            args.gpu_budget_hours * 3600, spent_gpu_seconds=charged_seconds,
            gpu_count=ddp_world_size, reserve_seconds=args.budget_reserve_seconds,
        )

    checkpoint_dir = (meta["checkpoint_dir"] if resuming
                      else os.path.join(base_dir, "chatsft_checkpoints", args.model_tag))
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
    sft_eval_protocol = {
        "version": 3,
        "chatcore_required": args.chatcore_every > 0,
        "val_steps": val_eval_steps,
        "test_steps": test_eval_steps,
        "validation_tasks": sorted(val_task_names),
        **({"trim_padding": True} if args.sft_eval_trim_padding else {}),
        "assistant_end_id": assistant_end_id,
        "reset_conversation_positions": False,
        "finite_once": True,
    }
    qualification_config = {name: resume_config[name] for name in (
        "min_val_examples", "min_val_targets", "min_val_task_examples",
    )}
    run_recorder = None
    run_identity_status = [None]
    if master_process:
        try:
            prior_identity = meta.get("run_identity")
            prior_run_id = prior_identity.get("run_id") if resuming and isinstance(prior_identity, dict) else None
            run_recorder = RunRecorder(
                checkpoint_dir, "sft", source_root=Path(__file__).resolve().parents[1],
                run_id=prior_run_id,
                effective_config={
                    "fixture": ops_config.get("experiment", {}).get("fixture", False),
                    "sft_shuffle_seed": args.sft_shuffle_seed,
                    "model_config": asdict(orig_model.config),
                    "model_parameters": sum(p.numel() for p in orig_model.parameters()),
                    "experiment_name": ops_config.get("experiment", {}).get("id") or args.run,
                    "device_type": device_type, "world_size": ddp_world_size,
                    "device_batch_size": args.device_batch_size,
                    "total_batch_size": args.total_batch_size, "max_seq_len": args.max_seq_len,
                    "compute_dtype": str(precision.dtype),
                    "attention_backend": orig_model.attention_backend,
                    "num_iterations": args.num_iterations, "train_context_len": args.max_seq_len,
                    "model_tag": args.model_tag,
                    "sft_parent": sft_parent,
                    "sft_eval_protocol": sft_eval_protocol,
                    "sft_qualification": qualification_config,
                },
                data_fingerprints={"sft_source": data_fingerprint,
                                   "campaign_dataset_sha256": os.environ.get("NANOCHAT_DATASET_SHA256")},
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
                    rng_lineage_verified=True, run_identity_verified=selected_run is not None,
                )
            run_identity_status[0] = ({"run_id": run_recorder.run_id,
                                       "attempt_id": run_recorder.attempt_id}, None)
            record_lock_owner(checkpoint_dir, run_identity_status[0][0])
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


    max_across_ranks = partial(rank_max, distributed=ddp, device=device)


    def report_sft_timings(step, phases):
        report_phase_timings(step, phases, mode="resume" if resuming else "fresh",
                             reduce_max=max_across_ranks, print0=print0, run=wandb_run,
                             record=record_run_event)


    mark_startup_phase("data_and_run_ready")
    startup_phases["startup_wall"] = startup_previous - launch_started
    report_sft_timings(step, startup_phases)
    first_validation_reported = False
    first_update_reported = False
    first_update_memory = None
    training_window = TrainingStepWindow(args.timing_warmup_steps)
    from nanochat.training_routes.continual import create as create_continual
    continual_held = None
    continual_primary = None
    if args.continual_config:
        from nanochat.training_routes.holdout import holdout_keys

        continual_held = holdout_keys(val_dataset)
        if "test" in datasets:
            continual_held.update(holdout_keys(datasets["test"]))
        if validation_partition and "local_overlap_check" not in validation_partition:
            continual_held.update(holdout_keys(gsm_dev))
        if not validation_partition or "local_overlap_check" not in validation_partition:
            continual_primary = holdout_keys(train_dataset)
    continual = create_continual(args.continual_config, orig_model, tokenizer, "sft", meta,
                                 meta if resuming else None, held_out=continual_held, primary_train=continual_primary)
    if continual and validation_partition and (proof := validation_partition.get("local_overlap_check")):
        actual = {domain: {split: entry["sha256"] for split, entry in splits.items()}
                  for domain, splits in continual.contract["files"].items()}
        if proof.get("continual_files_sha256") != actual:
            raise ValueError("Continual data changed after the SFT holdout audit")
    launch_step = step
    launch_input_tokens = processed_input_tokens
    launch_committed_targets = committed_targets
    train_profiler = (TrainingStepProfiler(
        Path(args.train_profile_dir) / run_identity["attempt_id"] / f"rank{ddp_rank}",
        active_steps=args.train_profile_steps, use_cuda=device_type == "cuda",
    ) if args.train_profile_dir else None)
    profile_started = False


    def profile_region(name):
        if train_profiler is not None and profile_started:
            return torch.profiler.record_function(name)
        return nullcontext()


    def report_steady_stats():
        training_window.summarize(max_across_ranks)
        stats = training_snapshot(training_window, device, max_across_ranks, time.monotonic() - launch_started)
        if training_window.steps:
            print0(f"SFT steady ({training_window.steps} steps) | {stats['train/run_steady_step_ms']:.2f} ms "
                   f"| input {stats['train/run_steady_tok_per_sec']:,.0f} tok/s "
                   f"| supervised {stats['train/run_steady_supervised_tok_per_sec']:,.0f} tok/s")
        else:
            print0("SFT steady-state throughput: insufficient samples")
        wandb_run.log({"step": step, **stats})
        record_run_event("steady_training", step=step, metrics=stats, warmup_steps=args.timing_warmup_steps)


    def supervised_source_labels(logical_index):
        """Use the logical mixture component and physical source for token accounting."""
        return supervision_labels(train_packer.source_info(logical_index))


    content_hash_cache = {}
    def content_audit_for_index(index):
        if index not in content_hash_cache:
            example = train_dataset[index]
            raw = json.dumps(example["messages"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            content_hash_cache[index] = {
                "content_hash": normalized_content_hash(example),
                "raw_hash": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                "expected_behavior": example.get("expected_behavior"),
            }
        return content_hash_cache[index]


    def task_for_train_index(index):
        if isinstance(train_dataset, TaskMixture):
            return type(train_dataset.tasks[train_dataset.index_map[index][0]]).__name__
        if local_mix or args.verifiable_task_dir or args.reasoning_corpus:
            return train_dataset[index]["task"]
        return "LCCC"


    stop_signals = StopSignals()
    stop_signals.install()
    controls = Controls(ops_config, "sft", base_dir, ddp_rank, ddp_world_size, device,
                        launch_started, meta if resuming else None, model=orig_model, optimizer=optimizer, step=step,
                        checkpoint_dir=checkpoint_dir,
                        protocol=dict(tokenizer=chat_binding["tokenizer_sha256"], evaluation_data=data_fingerprint,
                                      mask="valid-targets", loss="target_ce", denominator="valid_targets",
                                      region="assistant", evaluation_protocol="sft_validation_v1"))
    health = controls.health


    def stop_reason(expected_seconds=0):
        signal_stop, budget_stop = stop_flags(
            stop_signals.requested, master_process and budget_guard is not None
            and not budget_guard.can_start_step(expected_seconds), device=device, distributed=ddp,
        )
        if signal_stop or (health and health.stop_requested):
            return "signal_stopped"
        if budget_stop or controls.reason is not None:
            return "budget_stopped"
        return None


    def validation_label(metrics):
        if metrics is None or not metrics["qualification"]["improved"]:
            return None
        return {
            "name": "val_bpb", "value": metrics["bpb"], "direction": "min",
            "protocol": {
                "data_fingerprint": data_fingerprint,
                "val_steps": val_eval_steps,
                "reset_conversation_positions": False,
                "tokenizer_sha256": tokenizer_sha256(tokenizer),
            },
        }


    # Step-zero validation or a stop request can publish a checkpoint before the
    # first training window. Bind both paths to the same per-rank training stream.
    if resuming:
        first_window_rng = rank_states[ddp_rank]["rng"]
    else:
        rank_seed = (args.sft_shuffle_seed + ddp_rank) % (2**32)
        random.seed(rank_seed)
        np.random.seed(rank_seed)
        torch.manual_seed(rank_seed)
        first_window_rng = capture_training_rng(device)


    def save_sft_boundary(*, final_eval_pending, stop_status, best_metric=None):
        """Publish a resumable committed window, independently of final evaluation."""
        ops_save_started = time.monotonic() if controls.timed else None
        if args.train_profile_dir:
            synchronize()
            save_started = time.monotonic()
        budget_stopped = stop_status == "budget_stopped"
        local_state = {
            "rank": ddp_rank,
            "packer": train_packer.state_dict(),
            "rng": first_window_rng if first_window_rng is not None else capture_training_rng(device),
            "backward_counts": dict(backward_counts),
            "committed_counts": dict(committed_counts),
            "committed_item_targets": dict(committed_item_targets),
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
        if args.conditional_embedding:
            by_level = {key: 0 for key in ("none", "0", "1", "2", "3")}
            for state in rank_states:
                for index, count in state["committed_item_targets"].items():
                    code = control_by_split["train"][int(index)]
                    by_level[str(code - 1) if code else "none"] += count
            if sum(by_level.values()) != committed_targets:
                raise RuntimeError("SFT compression levels disagree with committed targets")
            exposure_counts["control_supervised_tokens"] = by_level
        if local_mix:
            indices = [int(i) for state in rank_states for i, n in state["committed_counts"].items()
                       for _ in range(n)]
            if len(set(indices)) != len(indices):
                raise RuntimeError("frozen recipe index committed twice")
            exposure_counts["local_distribution"] = local_recipe.committed_distribution(
                train_dataset, indices, args.max_seq_len+1, ddp_world_size,
                token_summary["input_tokens"]-skipped_input, committed_targets,
                difficulty=local_recipe.uses_difficulty(recipe["spec"]), allocation="allocation" in recipe)
            if "allocation" in recipe:
                from nanochat.training_ops.allocation import exposure_report
                exposure_counts["allocation"] = exposure_report(recipe, exposure_counts["local_distribution"])
            if "source_audit" in recipe and len(indices) == len(train_dataset):
                from nanochat.training_ops.mixture import compare_committed
                exposure_counts["realized_shares"] = compare_committed(recipe, exposure_counts["local_distribution"])
        global_task_targets = Counter()
        global_source_targets = Counter()
        for state in rank_states:
            global_task_targets.update(state["task_target_counts"])
            global_source_targets.update(state["source_target_counts"])
        if sum(global_task_targets.values()) != committed_targets or sum(global_source_targets.values()) != committed_targets:
            raise RuntimeError("SFT task/source supervised-token totals disagree with committed targets")
        content_status = [(None, None)]
        if master_process and content_exposure_complete:
            try:
                global_committed = Counter()
                global_item_targets = Counter()
                for state in rank_states:
                    global_committed.update({int(k): v for k, v in state["committed_counts"].items()})
                    global_item_targets.update({int(k): v for k, v in state["committed_item_targets"].items()})
                if (sum(global_committed.values()) != committed_examples
                        or sum(global_item_targets.values()) != committed_targets):
                    raise RuntimeError("SFT content exposure counts disagree with committed updates")
                content_status[0] = (summarize_content_exposures([
                    {"sample_id": str(index), **content_audit_for_index(index),
                     "exposures": count, "supervised_tokens": global_item_targets[index],
                     "task": task_for_train_index(index)}
                    for index, count in global_committed.items()
                ]), None)
            except Exception as error:
                content_status[0] = (None, f"{type(error).__name__}: {error}")
        if ddp:
            dist.broadcast_object_list(content_status, src=0)
        global_content_exposures, content_error = content_status[0]
        if content_error:
            raise RuntimeError(f"SFT content exposure audit failed: {content_error}")
        budget_snapshot = (
            budget_guard.snapshot(completed_steps=step, budget_stopped=budget_stopped)
            if budget_guard is not None else None
        )
        curriculum_meta = {}
        if local_mix and "curriculum" in recipe["spec"].get("allocation", {}):
            from nanochat.training_ops.curriculum import checkpoint_curriculum
            curriculum_meta = {"next_curriculum": checkpoint_curriculum(recipe, step, committed_targets)}
        save_checkpoint(
            checkpoint_dir,
            step,
            checkpoint_weights(orig_model),
            optimizer.state_dict(),
            {
                **curriculum_meta,
                **({"tool_action_format": tool_action_format} if tool_action_format else {}),
                **(continual.metadata() if continual else {}),
                **controls.metadata(),
                **({"sampling_state": {"recipe_sha256": recipe["recipe_sha256"],
                                       "adaptation": recipe["spec"].get("adaptation", [])}}
                   if local_mix and "source_audit" in recipe else {}),
                "step": step,
                "campaign_dataset_sha256": os.environ.get("NANOCHAT_DATASET_SHA256"),
                "sft_budget": budget_snapshot,
                "run_status": stop_status or ("evaluation_pending" if final_eval_pending else "in_progress"),
                "sft_final_eval_pending": final_eval_pending,
                "sft_final_eval_required": True,
                "val_bpb": last_val_bpb,
                "val_sft_metrics": last_val_metrics,
                "sft_eval_protocol": sft_eval_protocol,
                "sft_coverage": {
                    "committed_examples": committed_examples,
                    "rejected_seen": rejected_seen,
                    "rejected_examples": rejected_examples if epoch_exhausted else None,
                    "effective_targets": committed_targets,
                    "skipped_empty_windows": skipped_empty_windows,
                    "conversation_isolation": bool(args.isolate_conversations),
                    "reset_conversation_positions": False,
                },
                "sft_exposures": exposure_counts,
                "sft_content_exposures": global_content_exposures,
                "sft_task_supervised_tokens": dict(global_task_targets),
                "sft_source_supervised_tokens": dict(global_source_targets),
                "sft_source_target_share": {k: v / max(1, committed_targets) for k, v in global_source_targets.items()},
                "sft_tokens": token_summary,
                "sft_data_audit": audit_summary,
                "sft_base_exposure_audit": base_exposure_audit,
                **({"local_data_exposure": local_data_exposure} if local_data_exposure is not None else {}),
                "sft_rejected_reasons": dict(rejected_reasons),
                "sft_resume": {
                    "format_version": SFT_RESUME_VERSION,
                    "chat_binding": chat_binding,
                    "step": step,
                    "lr_total_steps": lr_total_steps,
                    "data_fingerprint": data_fingerprint,
                    "config": resume_config,
                    "optimizer_groups": optimizer_group_policy,
                    "admission_plan": admission_plan,
                    "rank_states": rank_states,
                    "rng_lineage_verified": True,
                    "committed_examples": committed_examples,
                    "committed_targets": committed_targets,
                    "processed_input_tokens": processed_input_tokens,
                    "skipped_empty_windows": skipped_empty_windows,
                    "epoch_exhausted": epoch_exhausted,
                    "smooth_train_loss": smooth_train_loss,
                    "objective_ema_state": objective_ema_state,
                    "total_training_time": total_training_time,
                    "min_val_bpb": min_val_bpb if min_val_bpb < float("inf") else None,
                    "last_val_bpb": last_val_bpb,
                    "last_val_metrics": last_val_metrics,
                    "content_exposure_complete": content_exposure_complete,
                    "early_stop_state": early_stop_state,
                },
                "model_config": asdict(model.config),
                "chat_protocol": chat_protocol_record(),
                "precision_policy": precision.as_dict(),
                "precision_report": current_precision_report(),
                "hardware_peaks": gpu_peaks,
                "model_init_seed": meta.get("model_init_seed", pretrain_user_config.get("model_seed")),
                "source_checkpoint_id": meta.get("checkpoint_id"),
                "sft_parent_id": sft_origin,
                "sft_parent": sft_parent,
                "run_identity": run_identity,
                "context_policy": {
                    "train_context_len": model.config.sequence_len,
                    "validated_context_len": None,
                },
                "user_config": user_config, # inputs to the training script
                **({"cpu_execution": cpu_execution.contract()} if cpu_execution is not None else {}),
            },
            rank=ddp_rank,
            tokenizer=tokenizer,
            tokenizer_verified=meta["tokenizer_verified"],
        )
        publish_checkpoint_labels(checkpoint_dir, step, best_metric=best_metric)
        if budget_guard is not None:
            ledger_error = [None]
            if master_process:
                try:
                    elapsed_budget = budget_guard.snapshot(completed_steps=step, budget_stopped=budget_stopped)
                    _write_json_atomic(Path(checkpoint_dir) / "sft_budget_ledger.json", elapsed_budget)
                except Exception as error:
                    ledger_error[0] = f"{type(error).__name__}: {error}"
            if ddp:
                dist.broadcast_object_list(ledger_error, src=0)
            if ledger_error[0] is not None:
                raise RuntimeError(f"Cannot persist SFT budget ledger: {ledger_error[0]}")
        controls.timing("checkpoint", ops_save_started)
        record_run_event(
            "checkpoint", step=step, checkpoint_dir=checkpoint_dir,
            final=False, final_eval_pending=final_eval_pending, committed_examples=committed_examples,
            committed_targets=committed_targets,
        )
        # Saving must not shift the next training window's RNG sequence.
        restore_training_rng(local_state["rng"], device)
        if args.train_profile_dir:
            synchronize()
            report_sft_timings(step, {"checkpoint_save": time.monotonic() - save_started})
        return step, time.monotonic()


    def final_eval_report_path():
        return Path(checkpoint_dir) / f"sft_eval_{step:06d}.json"


    def read_final_eval_report():
        result = [None, None]
        if master_process:
            try:
                result[0] = read_final_report(final_eval_report_path(), step, meta)
            except Exception as error:
                result[1] = f"{type(error).__name__}: {error}"
        if ddp:
            dist.broadcast_object_list(result, src=0)
        if result[1] is not None:
            raise RuntimeError(f"Cannot read SFT final evaluation report: {result[1]}")
        return result[0]


    def publish_final_eval_report(status, *, validation=None, chatcore=None, test=None, error=None):
        error_status = [None]
        if master_process:
            try:
                path = final_eval_report_path()
                meta_path = path.with_name(f"meta_{step:06d}.json")
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                checkpoint_id = saved["checkpoint_id"]
                report = {
                    "step": step, "checkpoint_id": checkpoint_id, "status": status,
                    "evaluation_data_fingerprint": data_fingerprint,
                    "validation": validation, "chatcore": chatcore or {}, "test": test,
                }
                if error is not None:
                    report["error"] = error
                validate_sft_final_eval_report(report, step, checkpoint_id, metadata=saved)
                _write_json_atomic(path, report)
                _sync_directory(path.parent)
            except Exception as error:
                error_status[0] = f"{type(error).__name__}: {error}"
        if ddp:
            dist.broadcast_object_list(error_status, src=0)
        if error_status[0] is not None:
            raise RuntimeError(f"Cannot publish SFT final evaluation report: {error_status[0]}")


    def evaluate_at_boundary(evaluate, *, terminal, phase, preserve_report=False, model_evaluation=False, **kwargs):
        """Record a failed terminal quality attempt and keep its training checkpoint."""
        try:
            with disable_fp8(orig_model) if model_evaluation and fp8_recipe else nullcontext():
                return evaluate(**kwargs)
        except Exception as error:
            if terminal:
                problem = f"{phase}: {type(error).__name__}: {error}"
                record_run_event("finished", step=step, status="evaluation_failed", error=problem)
                if not preserve_report:
                    publish_final_eval_report("evaluation_failed", error=problem)
            raise


    def verify_terminal_inputs():
        """Check live data and the tokenizer snapshot from which this process loaded."""
        input_error = None
        try:
            if training_data_fingerprint() != data_fingerprint:
                raise ValueError("SFT data fingerprint changed since admission")
            _verify_bound_tokenizer_snapshot(Path(meta["checkpoint_dir"]), meta["step"], meta["tokenizer"])
        except Exception as error:
            input_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
        errors = [input_error] if not ddp else [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(errors, input_error)
        if any(errors):
            raise ValueError("SFT terminal input verification failed: " + "; ".join(filter(None, errors)))


    def finish_sft_quality(report):
        """Publish a final label only when the terminal validation qualified."""
        validation = report["validation"]
        if report["status"] in ("complete", "early_stopped") and not args.diagnostic_init:
            publish_checkpoint_labels(
                checkpoint_dir, step, best_metric=validation_label(validation), final=True,
            )
        return report["status"]


    def run_final_test():
        model.eval()
        test_loader = build_test_loader()
        test_sft_metrics = evaluate_sft_metrics(
            sft_eval_model, test_loader, test_eval_steps, token_bytes, assistant_end_id,
            control_codes=control_by_split.get("test"),
            task_diagnostics=args.sft_task_diagnostics, short_answer_tokens=args.sft_short_answer_tokens,
            isolate_conversations=bool(args.isolate_conversations),
            region_weights=region_weights if track_regions else None,
            content_accuracy=args.sft_content_accuracy,
            should_stop=lambda: stop_reason() is not None,
        )
        model.train()
        if test_sft_metrics is None:
            return None
        test_bpb = test_sft_metrics["bpb"]
        print0(f"Step {step:05d} | LCCC test assistant bpb: {test_bpb:.4f}")
        wandb_run.log({
            "step": step,
            "test/bpb": test_bpb,
            "test/target_ce": test_sft_metrics["target_ce"],
            "test/assistant_end_accuracy": test_sft_metrics["assistant_end_accuracy"],
            "test/assistant_end_count": test_sft_metrics["assistant_end_count"],
            **{f"test/{k}": v for k, v in test_sft_metrics.items() if k.startswith("content_")},
        })
        return test_sft_metrics


    def next_sft_batch():
        batch = None
        loader_error = None
        try:
            with profile_region("nanochat.data.next_batch"):
                batch = next(train_loader, None)
        except Exception as error:
            loader_error = f"rank {ddp_rank}: {error}"
        has_batch, has_error = batch is not None, loader_error is not None
        if ddp:
            loader_status = torch.tensor([has_batch, has_error], dtype=torch.int32, device=device)
            dist.all_reduce(loader_status, op=dist.ReduceOp.MAX)
            has_batch, has_error = loader_status.tolist()
        if has_error:
            loader_errors = [loader_error] if not ddp else [None] * ddp_world_size
            if ddp:
                dist.all_gather_object(loader_errors, loader_error)
            raise RuntimeError("SFT data source failed: " + "; ".join(filter(None, loader_errors)))
        return batch, has_batch


    outcome = None
    while True:
        if args.num_iterations == -1 and step == lr_total_steps and not epoch_exhausted:
            # A full accumulation window can finish the epoch without asking for
            # the next batch. Commit its tail rejections and exhausted cursor before
            # publishing this step, even when an interval save is also scheduled.
            _, has_batch = next_sft_batch()
            if has_batch:
                raise RuntimeError("SFT stream exceeds the verified full-epoch update plan")
            epoch_exhausted = True
        if args.num_iterations > 0:
            finished_training = step >= args.num_iterations or early_stop_state["stopped"]
        else:
            finished_training = epoch_exhausted or early_stop_state["stopped"]
        stop_status = stop_reason(0 if finished_training else max_observed_step_seconds)
        last_step = finished_training or stop_status is not None
        flops_so_far = num_flops_per_token * processed_input_tokens

        # The finite epoch stream is exhausted by all ranks in the same collective.
        if epoch_exhausted and args.num_iterations == -1 and committed_targets == 0:
            raise ValueError("SFT epoch has no effective supervised tokens across all ranks")
        if epoch_exhausted and args.num_iterations == -1:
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

        final_eval_due = finished_training
        if final_eval_due and step != last_saved_step:
            last_saved_step, last_checkpoint_saved_at = save_sft_boundary(
                final_eval_pending=True, stop_status=stop_status,
            )
        if final_eval_due and resuming and step == args.resume_step:
            previous_report = read_final_eval_report()
            if previous_report is not None and previous_report["status"] != "evaluation_failed":
                evaluate_at_boundary(verify_terminal_inputs, terminal=True, phase="before reusing final evaluation",
                                     preserve_report=True)
                last_val_metrics = previous_report["validation"]
                last_val_bpb = last_val_metrics["bpb"]
                if last_val_metrics["qualification"]["accepted"]:
                    min_val_bpb = min(min_val_bpb, last_val_bpb)
                outcome = finish_sft_quality(previous_report)
                break
            restore_training_rng(rank_states[ddp_rank]["rng"], device)
        if final_eval_due:
            evaluate_at_boundary(verify_terminal_inputs, terminal=True, phase="before final evaluation")

        # once in a while: evaluate the val bpb (all ranks participate)
        early_stop_improved = False
        already_validated = early_stop_state["last_evaluation_step"] == step and last_val_metrics is not None
        if stop_status is None and not already_validated and (final_eval_due or (
            not finished_training and args.eval_every > 0 and step % args.eval_every == 0
        )):
            timing_first_validation = not first_validation_reported
            ops_eval_started = time.monotonic() if controls.timed else None
            if timing_first_validation or args.train_profile_dir:
                synchronize()
                validation_started = time.monotonic()
                compile_before_validation = compile_timer.seconds
            model.eval()
            val_loader = build_val_loader()
            val_metrics = evaluate_at_boundary(
                evaluate_sft_metrics, terminal=final_eval_due, phase="validation", model_evaluation=True,
                model=sft_eval_model, batches=val_loader, steps=val_eval_steps,
                token_bytes=token_bytes, assistant_end_id=assistant_end_id,
                control_codes=control_by_split.get("val"),
                task_diagnostics=args.sft_task_diagnostics, short_answer_tokens=args.sft_short_answer_tokens,
                content_accuracy=args.sft_content_accuracy,
                task_for_index=val_task_for_index,
                should_stop=lambda: stop_reason() is not None,
                isolate_conversations=bool(args.isolate_conversations),
                region_weights=region_weights if track_regions else None,
            )
            if val_metrics is not None:
                controls.timing("validation", ops_eval_started)
                early_stop_state, val_verdict = advance_early_stopping(
                    early_stop_state, step, val_metrics,
                    patience=args.early_stop_patience, min_delta=args.early_stop_min_delta,
                    min_examples=args.min_val_examples, min_targets=args.min_val_targets,
                    min_task_examples=args.min_val_task_examples, expected_tasks=val_task_names,
                    # A full final microbatch can use the entire admitted epoch
                    # before the next loader read reports exhaustion.
                    final=finished_training or (args.num_iterations == -1 and committed_examples == lr_epoch_examples),
                )
                val_metrics["qualification"] = val_verdict
                if health:
                    terminal = finished_training or (args.num_iterations == -1 and committed_examples == lr_epoch_examples)
                    record_run_event("health_validation", step=step, **health.validation(step, val_metrics, final=terminal))
                regressions = val_verdict.get("regressions", {})
                for key, values in regressions.items():
                    print0(f"WARNING: validation {key} regressed vs best BPB checkpoint "
                           f"({values['baseline']:.6f} -> {values['current']:.6f})")
                early_stop_improved = val_verdict["improved"]
                if early_stop_state["ineligible_streak"] == 2:
                    print0("WARNING: two consecutive ineligible SFT validations. Check task coverage, "
                           f"sample and target counts. Latest reason: {val_verdict['reason']}")
                last_step = last_step or early_stop_state["stopped"]
                val_bpb = val_metrics["bpb"]
                last_val_bpb = val_bpb
                last_val_metrics = val_metrics
                print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
                stop_accuracy = val_metrics["assistant_end_accuracy"]
                stop_text = f"{stop_accuracy:.4f}" if stop_accuracy is not None else "n/a"
                print0(f"  target CE: {val_metrics['target_ce']:.4f} | assistant_end accuracy: {stop_text} ({val_metrics['assistant_end_count']} targets)")
                answer_ce = val_metrics.get("answer_target_ce")
                print0(f"  answer CE: {answer_ce:.4f} ({val_metrics['answer_target_count']} targets)"
                       if answer_ce is not None else "  answer CE: n/a (no aligned answer targets)")
                if region_weights[REGION_IDS["answer"]] != 1.0 and not val_metrics.get("answer_target_count"):
                    print0("WARNING: weighted answer policy had no aligned answer targets in validation")
                if val_verdict["accepted"] and val_bpb < min_val_bpb:
                    min_val_bpb = val_bpb
                print0(f"  validation eligibility: {val_verdict['reason']} | distinct examples: "
                       f"{val_metrics['evaluated_examples']} | targets: {val_metrics['valid_targets']}")
                wandb_run.log({
                    "step": step,
                    "total_training_flops": flops_so_far,
                    "total_training_time": total_training_time,
                    "val/bpb": val_bpb,
                    "val/regression_count": len(regressions),
                    "val/weighted_loss": val_metrics.get("weighted_loss"),
                    "val/target_ce": val_metrics["target_ce"],
                    "val/assistant_end_accuracy": stop_accuracy,
                    "val/assistant_end_count": val_metrics["assistant_end_count"],
                    **{f"val/{k}": v for k, v in val_metrics.items() if k.startswith("content_")},
                    "val/answer_target_ce": answer_ce,
                    "val/answer_target_count": val_metrics["answer_target_count"],
                })
            model.train()
            if timing_first_validation or args.train_profile_dir:
                synchronize()
                duration = time.monotonic() - validation_started
                phases = {"validation": duration} if args.train_profile_dir else {}
                if timing_first_validation:
                    phases.update(first_validation=duration,
                                  first_validation_compile=compile_timer.seconds - compile_before_validation)
                report_sft_timings(step, phases)
                first_validation_reported = True

        stop_status = stop_status or stop_reason()
        last_step = last_step or stop_status is not None
        final_eval_due = final_eval_due or (not finished_training and early_stop_state["stopped"])
        checkpoint_due = step != last_saved_step and (
            last_step or early_stop_improved or (
                args.save_every > 0 and step > 0 and step % args.save_every == 0
            ) or (args.save_every_seconds > 0 and step > 0 and checkpoint_timer_due_on_primary(
                time.monotonic() - last_checkpoint_saved_at, args.save_every_seconds,
                device=device, distributed=ddp,
            ))
        )
        if checkpoint_due:
            last_saved_step, last_checkpoint_saved_at = save_sft_boundary(
                final_eval_pending=final_eval_due, stop_status=stop_status,
                best_metric=validation_label(last_val_metrics) if early_stop_improved else None,
            )

        # once in a while: estimate the ChatCORE metric (all ranks participate)
        # use the original uncompiled model because the inputs keep changing shape
        chatcore_results = {}
        final_qualified = (final_eval_due and last_val_metrics is not None
                           and last_val_metrics["qualification"]["accepted"])
        if stop_status is None and args.chatcore_every > 0 and (not final_eval_due or final_qualified) and (
            final_eval_due or (not last_step and step > 0 and step % args.chatcore_every == 0)
        ):
            model.eval()
            chatcore_started = time.monotonic()
            engine = Engine(orig_model, tokenizer, chatcore_policy, qsa_paged_cache=chatcore_paged_cache)
            all_tasks = ['ARC-Easy', 'ARC-Challenge', 'MMLU', 'GSM8K', 'HumanEval']
            categorical_tasks = {'ARC-Easy', 'ARC-Challenge', 'MMLU'}
            baseline_accuracies = {
                'ARC-Easy': 0.25, 'ARC-Challenge': 0.25, 'MMLU': 0.25,
                'GSM8K': 0.0, 'HumanEval': 0.0,
            }
            task_results = {}
            for task_name in all_tasks:
                if stop_reason() is not None:
                    break
                limit = args.chatcore_max_cat if task_name in categorical_tasks else args.chatcore_max_sample
                max_problems = None if limit < 0 else limit  # -1 means no limit
                acc = evaluate_at_boundary(
                                    run_chat_eval, terminal=final_eval_due, phase=f"ChatCORE {task_name}",
                                    model_evaluation=True,
                                    task_name=task_name, model=orig_model, tokenizer=tokenizer, engine=engine,
                                    batch_size=args.device_batch_size, max_problems=max_problems,
                                    num_samples=chatcore_settings.num_samples,
                                    max_new_tokens=chatcore_settings.max_new_tokens,
                                    temperature=chatcore_settings.temperature, top_k=chatcore_settings.top_k,
                                    seed=chatcore_settings.seed, enable_tools=chatcore_settings.enable_tools)
                task_results[task_name] = acc
                print0(f"  {task_name}: {100*acc:.2f}%")
            if len(task_results) == len(all_tasks):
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
                    "chatcore/generation_seconds": time.monotonic() - chatcore_started,
                    **{f"chatcore/{task_name}": acc for task_name, acc in task_results.items()},
                })
                chatcore_results = {"overall": chatcore, "categorical": chatcore_cat, "tasks": task_results}
            model.train()

        stop_status = stop_status or stop_reason()
        if final_eval_due and stop_status is None:
            test_result = (evaluate_at_boundary(run_final_test, terminal=True, phase="test", model_evaluation=True)
                           if test_eval_steps and final_qualified else None)
            stop_status = stop_reason()
            if stop_status is None:
                evaluate_at_boundary(verify_terminal_inputs, terminal=True, phase="before final report")
                outcome = (
                    "evaluation_unqualified" if not final_qualified else
                    "early_stopped" if early_stop_state["stopped"] else "complete"
                )
                report = {"status": outcome, "validation": last_val_metrics}
                try:
                    publish_final_eval_report(
                        outcome, validation=last_val_metrics, chatcore=chatcore_results, test=test_result,
                    )
                    finish_sft_quality(report)
                except Exception as error:
                    record_run_event("finished", step=step, status="evaluation_failed", error=str(error))
                    raise
        if stop_status is not None and step != last_saved_step:
            last_saved_step, last_checkpoint_saved_at = save_sft_boundary(
                final_eval_pending=final_eval_due, stop_status=stop_status,
            )
        if last_step or stop_status is not None:
            break
        if stop_reason(max_observed_step_seconds) is not None:
            continue
        reserved = controls.timed and not (args.num_iterations == -1 and committed_examples == lr_epoch_examples)
        if reserved and not controls.reserve(args.total_batch_size, args.total_batch_size, num_flops_per_token,
                                             epoch=train_packer.epoch + 1):
            continue

        if first_window_rng is not None:
            # Evaluation and startup may have consumed random numbers since capture.
            restore_training_rng(first_window_rng, device)
            first_window_rng = None

        # -------------------------------------------------------------------------
        # One update consumes one globally agreed accumulation window. In full-epoch
        # mode an exhausted rank contributes a fully masked batch while other ranks
        # finish their own unique logical examples.
        if train_profiler is not None and not profile_started and step - launch_step >= args.timing_warmup_steps:
            train_profiler.start()
            profile_started = True
        if ddp or train_profiler is not None:
            synchronize()
        t0 = time.monotonic()
        compile_before_update = compile_timer.seconds
        empty_attempts = 0
        while True:
            packer_before = (
                train_packer.input_tokens, train_packer.padding_input_tokens,
                train_packer.padding_tokens, train_packer.emitted_batches,
            )
            window = []
            for _ in range(grad_accum_steps):
                batch, has_batch = next_sft_batch()
                if args.num_iterations == -1:
                    if not has_batch:
                        epoch_exhausted = True
                        break
                    if batch is None:
                        batch = empty_batch()
                elif batch is None:
                    batch = empty_batch()
                window.append(batch)
            if not window:
                break

            expected_batch_targets = [sum(targets for _, _, targets in exposures)
                                      for _, _, exposures, _, _ in window]
            local_targets = sum(expected_batch_targets)
            local_examples = sum(len(exposures) for _, _, exposures, _, _ in window)
            sparse_capacity = args.sparse_lm_head_capacity
            sparse_batches = [lm_head_projection_positions(tokens_per_fwdbwd, count, sparse_capacity) < tokens_per_fwdbwd
                              for count in expected_batch_targets]
            actual_batch_targets = torch.stack([(y != -1).sum() for _, y, _, _, _ in window])
            cpu_counts = [local_targets, local_examples, sum(sparse_batches)]
            # Upload the DDP counters together with the per-batch validation data.
            expected = torch.tensor(expected_batch_targets + cpu_counts if ddp else expected_batch_targets,
                                    dtype=torch.int64, device=device)
            target_mismatch = actual_batch_targets.ne(expected[:len(window)]).any().reshape(1).long()
            parts = [target_mismatch]
            if ddp:
                parts.append(expected[len(window):])
            if track_regions:
                local_region_counts = torch.stack([count_target_regions(regions) for *_, regions in window]).sum(dim=0)
                parts.append(local_region_counts)
            counts = torch.cat(parts) if len(parts) > 1 else target_mismatch
            if ddp:
                with profile_region("nanochat.train.communication"):
                    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                mismatches, global_targets, global_examples, global_sparse_batches, *global_region_counts = counts.tolist()
            else:
                mismatches, *global_region_counts = counts.tolist()
                global_targets, global_examples, global_sparse_batches = cpu_counts
            if mismatches:
                raise RuntimeError("SFT logical-item supervision counts disagree with final targets")
            if track_regions and sum(global_region_counts[1:]) != global_targets:
                raise RuntimeError("SFT region counts disagree with final targets")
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
            if reserved:
                controls.cancel(time.monotonic() - t0)
            continue

        # The custom optimizer averages gradients across ranks. Scaling each local
        # loss sum by world_size / global_targets gives every valid target equal weight.
        # Do not also divide by the configured accumulation length: the last window
        # can be shorter than that length.
        lr_progress = step / lr_total_steps
        lrm = optimizer_lr_multiplier(step, lr_total_steps, args.warmup_steps,
                                      args.warmdown_ratio, args.final_lr_frac)
        muon_momentum = get_muon_momentum(step)
        learning_rates = [scaled_lr(peak, lrm) for peak in peak_lrs]
        for group, rate in zip(optimizer.param_groups, learning_rates, strict=True):
            group["lr"] = rate
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum

        # Positive supervised weights imply zero global mass exactly when there
        # are no valid targets, already skipped before advancing the optimizer.
        coefficients = (torch.tensor(coefficients_for_window(global_region_counts, region_weights, ddp_world_size),
                                     dtype=torch.float32, device=device)
                        if track_regions else None)

        if health:
            health.begin(step + 1)
        model.zero_grad(set_to_none=True)
        # Logging totals can exceed FP32 even when every microbatch is finite.
        # Accumulate before both the local sum and the cross-rank reduction.
        stats_dtype = torch.float64 if device_type != "mps" else torch.float32
        local_loss_sum = torch.zeros((), dtype=stats_dtype, device=device)
        if track_regions:
            local_region_ce = local_loss_sum.new_zeros(len(REGION_NAMES))
            local_text_ce_and_bytes = local_loss_sum.new_zeros(2)
        compute_error = None
        for (x, y, exposures, docs, regions), use_sparse in zip(window, sparse_batches):
            try:
                with profile_region("nanochat.train.forward"), (health.forward() if health else nullcontext()):
                    control = {}
                    if args.conditional_embedding:
                        control["control_level"] = packed_control_levels(control_by_split["train"], exposures, docs)
                    loss_sum = model(
                        x, y, loss_reduction="none" if track_regions else "sum",
                        document_ids=docs if args.isolate_conversations else None,
                        sparse_lm_head_capacity=sparse_capacity if use_sparse else None,
                        sparse_lm_head_targets_verified=use_sparse,
                        **control,
                    )
                if track_regions:
                    per_token = loss_sum.view_as(y)
                    detached = per_token.detach().to(stats_dtype)
                    local_loss_sum += detached.sum()
                    local_region_ce += sum_region_losses(detached, regions)
                    byte_lengths = torch.where(y.ne(-1), token_bytes[y.clamp_min(0)], 0)
                    local_text_ce_and_bytes[0] += torch.where(byte_lengths.gt(0), detached, 0).sum()
                    local_text_ce_and_bytes[1] += byte_lengths.sum()
                    # Keep a connected zero objective on locally masked ranks.
                    loss = (per_token * coefficients[regions]).sum()
                else:
                    local_loss_sum += loss_sum.detach()
                    loss = loss_sum * effective_token_scale(ddp_world_size, global_targets)
                with profile_region("nanochat.train.backward"):
                    loss.backward()
                backward_counts.update(index for _, index, _ in exposures)
            except Exception as error:
                compute_error = f"{type(error).__name__}: {error}"
                break
        if compute_error is None and not torch.isfinite(local_loss_sum).item():
            compute_error = "nonfinite SFT cross-entropy"
        compute_errors = [compute_error] if not ddp else [None] * ddp_world_size
        if ddp:
            dist.all_gather_object(compute_errors, compute_error)
        if any(compute_errors):
            raise RuntimeError("SFT accumulation failed before update: " + "; ".join(
                f"rank {rank}: {error}" for rank, error in enumerate(compute_errors) if error
            ))
        if continual:
            continual.mix()
        if health:
            health.before_step()
        update_probe = (capture_update_probe(optimizer) if (step + 1) % 10 == 0 else None)
        if cpu_execution is not None:
            cpu_execution.check_update_memory(device)
        # Match Base strict replay so cold compilation cannot change Muon arithmetic.
        with profile_region("nanochat.train.optimizer_and_communication"), (
                torch.compiler.set_stance("force_eager") if strict_replay else nullcontext()):
            if continual:
                continual.step(optimizer)
            else:
                optimizer.step()
        if orig_model.config.experts and not continual:
            from nanochat.training_routes.experts import report_training_routing
            report_training_routing(orig_model, step, print0)
        update_probe_stats = summarize_update_probe(update_probe) if update_probe is not None else None
        if update_probe_stats is not None:
            bad_update = torch.tensor(int(not update_probe_stats["all_finite"]), device=device)
            if ddp:
                dist.all_reduce(bad_update, op=dist.ReduceOp.MAX)
            if bad_update.item():
                raise RuntimeError("Sampled SFT parameter became nonfinite after update; restart from the previous checkpoint")
        if first_update_memory is None:
            first_update_memory = training_memory_components(orig_model, optimizer, device)

        # Only the successful update advances coverage, schedule and loss logging.
        loss_total = local_loss_sum.clone()
        region_log = {}
        if track_regions:
            aggregates = torch.cat((loss_total.reshape(1), local_text_ce_and_bytes, local_region_ce))
            if ddp:
                dist.all_reduce(aggregates, op=dist.ReduceOp.SUM)
            total, text_ce, byte_count, *region_sums = aggregates.tolist()
            loss_total = aggregates[0]
            region_log = regional_metrics(global_region_counts, region_sums, region_weights) | {
                "assistant_ce": total / global_targets,
                "bpb": text_ce / (math.log(2) * byte_count) if byte_count else None,
            }
        elif ddp:
            dist.all_reduce(loss_total, op=dist.ReduceOp.SUM)
        train_loss = loss_total / global_targets
        model.zero_grad(set_to_none=True)
        synchronize()
        t1 = time.monotonic()
        dt = t1 - t0
        step_compile_seconds = compile_timer.seconds - compile_before_update
        if train_profiler is not None and profile_started:
            train_profiler.step(seconds=dt, valid_targets=global_targets)
            if train_profiler.completed_steps >= args.train_profile_steps + 1:
                train_profiler.close()
                train_profiler = None
        step += 1
        committed_examples += global_examples
        committed_targets += global_targets
        for _, _, exposures, _, _ in window:
            committed_counts.update(index for _, index, _ in exposures)
            for _, logical_index, item_targets in exposures:
                committed_item_targets[logical_index] += item_targets
                task, source = supervised_source_labels(logical_index)
                task_target_counts[task] += item_targets
                source_target_counts[source] += item_targets
        current_epoch = train_packer.epoch + 1
        progress = (
            min(step / args.num_iterations, 1.0) if args.num_iterations > 0
            else min(committed_examples / lr_epoch_examples, 1.0)
        )
        actual_input_tokens = len(window) * world_tokens_per_fwdbwd
        projected_positions = actual_input_tokens - global_sparse_batches * (tokens_per_fwdbwd - sparse_capacity)
        head = orig_model.lm_head
        processed_input_tokens += actual_input_tokens
        flops_so_far = num_flops_per_token * processed_input_tokens
        if training_window.record_step(dt, compiled=step_compile_seconds > 0,
                                       input_tokens=actual_input_tokens, supervised_tokens=global_targets):
            max_observed_step_seconds = max(max_observed_step_seconds, dt * 1.25)

        window_ce = train_loss.item()
        if ops_config:
            controls.complete(dt, actual_input_tokens, global_targets, global_examples, num_flops_per_token)
        if health:
            health_report = health.commit(step, window_ce, step_seconds=dt, valid_targets=global_targets,
                                          region_metrics=region_log if track_regions else None)
            if health_report is not None:
                record_run_event("health", step=step, **health_report)
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * window_ce
        ce_ema = smooth_train_loss / (1 - ema_beta**step)
        objective = region_log["weighted_loss"] if args.loss_mode == "token_weighted" else window_ce
        if args.loss_mode == "token_weighted":
            objective_ema_state, objective_ema = update_objective_ema(objective_ema_state, objective, ema_beta)
        else:
            objective_ema = ce_ema
        loss_metrics = dict(window_ce=window_ce, ce_ema=ce_ema, objective=objective, objective_ema=objective_ema)
        record_run_event(
            "update", step=step, valid_targets=global_targets, **loss_metrics,
            valid_targets_per_second=global_targets / max(dt, 1e-9),
            step_seconds=dt, nominal_tokens=actual_input_tokens, profiled=bool(args.train_profile_dir),
            compiled=step_compile_seconds > 0,
            **({"compile_seconds": step_compile_seconds} if args.profile_compile else {}),
            loss_nats_sum=total if track_regions else loss_total.item(), loss_target_count=global_targets,
            committed_examples=committed_examples,
            lr_progress=lr_progress, completed_progress=progress, lr_multiplier=lrm, learning_rates=learning_rates,
            lr_epoch_examples=lr_epoch_examples,
            committed_targets=committed_targets,
            processed_input_tokens=processed_input_tokens,
            lm_head_sparse_microbatches=global_sparse_batches,
            lm_head_dense_microbatches=len(window) * ddp_world_size - global_sparse_batches,
            lm_head_projection_positions=projected_positions,
            lm_head_supervised_positions=global_targets,
            lm_head_projection_width=head.out_features,
            lm_head_matmul_flops=6 * head.in_features * head.out_features * projected_positions,
            flops_estimate=LEGACY_FLOPS_ESTIMATE,
            skipped_empty_windows=skipped_empty_windows,
            gradient_stats=optimizer.last_step_stats if step % 10 == 0 else None,
            parameter_update_probe=update_probe_stats,
            **region_log,
        )
        if not first_update_reported or step % 10 == 0 or step == args.num_iterations:
            horizon = str(args.num_iterations) if args.num_iterations > 0 else "epoch horizon"
            print0(f"[SFT] Update {step}/{horizon} | {global_targets:,} supervised tokens | "
                   f"LR multiplier {lrm:.8g} | Group LR {', '.join(f'{rate:.8g}' for rate in learning_rates)}")
            if track_regions:
                print0(f"[SFT] Weighted loss {region_log['weighted_loss']:.6f} | "
                       f"Assistant CE {region_log['assistant_ce']:.6f}")
        if not first_update_reported:
            report_sft_timings(step, {
                "first_update": dt,
                "first_update_compile": step_compile_seconds,
            })
            first_update_reported = True

        # logging
        pct_done = 100 * progress
        tok_per_sec = int(global_targets / dt)
        mfu = modeled_utilization_percent(
            num_flops_per_token * actual_input_tokens, dt,
            gpu_peak_flops * ddp_world_size if gpu_peak_flops is not None else None,
        )
        mfu_text = f"{mfu:.2f}" if mfu is not None else "N/A"
        total_training_time += dt
        print0(f"step {step:05d} ({pct_done:.2f}%) | objective: {objective:.6f} | objective EMA: {objective_ema:.6f} | CE: {window_ce:.6f} | CE EMA: {ce_ema:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | supervised tok/sec: {tok_per_sec:,} | mfu: {mfu_text} | rank0 epoch: {current_epoch} | total time: {total_training_time/60:.2f}m")
        if step % 10 == 0:
            gradient_log = ({
                "train/global_grad_norm": optimizer.last_step_stats["global_grad_norm"],
                "train/grad_clip_coefficient": optimizer.last_step_stats["clip_coefficient"],
            } if optimizer.last_step_stats is not None else {})
            if update_probe_stats is not None:
                gradient_log["train/sample_update_ratios"] = {
                    str(group["group_index"]): group["update_ratio"]
                    for group in update_probe_stats["groups"]
                }
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "train/loss": objective_ema,
                **{f"train/{key}": value for key, value in loss_metrics.items()},
                "train/lrm": lrm,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/input_tok_per_sec": actual_input_tokens / dt,
                "train/valid_tok_per_sec": global_targets / dt,
                "train/valid_targets": global_targets,
                "train/mfu": mfu,
                "train/epoch": current_epoch,
                **gradient_log,
            })

        if step - launch_step == args.timing_warmup_steps + 1 or (step - launch_step) % 100 == 0:
            report_steady_stats()

        # The garbage collector spends ~500ms scanning for cycles quite frequently.
        # We manually manage it to avoid these pauses during training.
        if step == 1:
            gc.collect() # manually collect a lot of garbage from setup
            gc.freeze() # freeze all currently surviving objects and exclude them from GC
            gc.disable() # disable GC entirely except:
        elif step % 5000 == 0: # every 5000 steps...
            gc.collect() # manually collect, just to be safe for very long runs

    train_loader.close()
    atexit.unregister(train_loader.close)
    if train_profiler is not None:
        train_profiler.close()
    report_steady_stats()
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
    if first_update_memory is not None:
        memory_names = tuple(first_update_memory)
        memory_values = torch.tensor([
            -1 if first_update_memory[name] is None else first_update_memory[name]
            for name in memory_names
        ], dtype=torch.float64, device=device)
        if ddp:
            dist.all_reduce(memory_values, op=dist.ReduceOp.MAX)
        memory_report = {
            name: (None if value < 0 else int(value))
            for name, value in zip(memory_names, memory_values.tolist())
        }
        mib = 1024 * 1024
        print0("SFT live memory after first successful update (per-component rank maxima, "
               "not an additive peak) | params: {:.2f}MiB | grads: {:.2f}MiB | "
               "optimizer: {:.2f}MiB | other allocated: {} | live allocated: {}".format(
                   memory_report["parameter_bytes"] / mib,
                   memory_report["gradient_bytes"] / mib,
                   memory_report["optimizer_state_bytes"] / mib,
                   (f'{memory_report["other_live_allocated_bytes"] / mib:.2f}MiB'
                    if memory_report["other_live_allocated_bytes"] is not None else "N/A"),
                   (f'{memory_report["live_allocated_bytes"] / mib:.2f}MiB'
                    if memory_report["live_allocated_bytes"] is not None else "N/A"),
               ))
        record_run_event("memory_components", step=step, components_bytes=memory_report)
    else:
        print0("SFT live memory components: N/A (no successful update)")
    if device_type == "cuda":
        peak_memory = torch.tensor([
            torch.cuda.max_memory_allocated(device),
            torch.cuda.max_memory_reserved(device),
        ], dtype=torch.float64, device=device)
        if ddp:
            dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
        print0(f"SFT CUDA peak | allocated: {peak_memory[0].item() / 1024 / 1024:.2f}MiB "
               f"| reserved: {peak_memory[1].item() / 1024 / 1024:.2f}MiB")
    print0(f"Cumulative measured update time: {total_training_time:.3f}s")
    minimum_bpb = min_val_bpb if math.isfinite(min_val_bpb) else None
    print0("Minimum validation bpb: unavailable" if minimum_bpb is None
           else f"Minimum validation bpb: {minimum_bpb:.4f}")
    report_sft_timings(step, {"compile_total": compile_timer.seconds})
    record_run_event(
        "finished", step=step, status=stop_status or outcome, min_val_bpb=minimum_bpb,
        compiler_activity=compiler_activity(),
        nominal_tokens=processed_input_tokens - launch_input_tokens,
        valid_targets=committed_targets - launch_committed_targets,
        attempt_updates=step - launch_step,
        attempt_update_seconds=training_window.all_seconds,
        peak_memory_bytes=int(peak_memory[0].item()) if device_type == "cuda" else None,
        attempt_wall_seconds=time.monotonic() - launch_started,
        committed_examples=committed_examples,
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
    controls.close()
    if admission_store is not None:
        admission_store.close()
    stop_signals.restore()
    wandb_run.finish() # wandb run finish
    training_engine.cleanup()
    if training_lock is not None:
        training_lock.close()
    if ops_config and stop_status:
        raise SystemExit(130)
    if outcome == "evaluation_unqualified":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
