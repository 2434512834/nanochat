"""纯文本模型的基础训练入口。

从项目根目录运行 ``python -m scripts.base_train``；分布式训练使用
``torchrun --nproc_per_node=8 -m scripts.base_train``。
本文件按参数解析、数据准备、模型与优化器初始化、训练循环、评估和
checkpoint 保存的顺序组织。小模型 CPU 验收命令见 README。
"""

import os

from nanochat.training import configure_training_environment

# Set cuBLAS options before importing torch during a direct launch.
if __name__ == "__main__":
    configure_training_environment()

import gc
import random
import numpy as np
import hashlib
import json
import time
process_started = time.monotonic()
import math
from pathlib import Path
from contextlib import contextmanager, nullcontext
from functools import partial

import wandb
import torch
import torch.distributed as dist
from torch._dynamo.callback import on_compile_end, on_compile_start

from nanochat.ffn import DEFAULT_FFN_ACTIVATION
from nanochat.gpt import GPT
from nanochat.gpt_compile import compile_gpt, compiler_activity
from nanochat.gpu_profiles.execution_mode import COMPILE_OPTIONS, resolve_execution_args
from nanochat.base_rng import capture_base_rng, restore_base_rng
from nanochat.gpu_profiles.fp8 import disable_fp8, enable as enable_fp8
from nanochat.model_config import bind_model_config, head_layout
from nanochat.model_stats import TRAINING_FLOPS_ESTIMATES
from nanochat import prefetch
from nanochat.dataloader import (
    DEFAULT_DATA_SHUFFLE_SEED,
    assert_distributed_train_loader_consistent,
    raise_if_distributed_loader_error,
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.dataset import BASE_VALIDATION_PROTOCOL
from nanochat.dataset_isolation import admit_base_dataset, dataset_identity, verify_continual_snapshot
from nanochat.common import (print0, DummyWandb, print_banner,
                             get_base_dir, is_ddp_initialized)
from nanochat.tokenizer import get_tokenizer, get_tokenizer_dir, get_token_bytes, tokenizer_artifact_info
from nanochat.checkpoint_manager import (
    base_terminal_step,
    finalize_base_checkpoint,
    load_checkpoint_with_tokenizer,
    load_optimizer_checkpoint,
    optimizer_restore_guard,
    model_config_from_checkpoint,
    mark_base_epoch_completion,
    publish_checkpoint_labels,
    record_base_evaluation,
    save_checkpoint,
    tokenizer_sha256,
)
from eval.loss_eval import evaluate_bpb
from nanochat.training_stats import CompileTimer, TrainingStepWindow, report_phase_timings, training_snapshot
from nanochat.training import FP8_RECIPE, validate_distributed_launch
from nanochat.training.compute import TrainingComputePlan
from nanochat.training.batch import base_batch_lr_scale
from scripts.training_cli import training_attention, training_device, training_engine_for
from nanochat.cooperative_stop import (
    StopSignals, checkpoint_timer_due_on_primary, stop_flags,
)
from nanochat.run_identity import RunRecorder, local_device_topology, record_run_event
from nanochat.training_routes.metric_reduction import max_across_ranks as rank_max
from nanochat.update_diagnostics import capture_update_probe, summarize_update_probe
from nanochat.runtime_consistency import validate_runtime_signature
from nanochat.offline import offline_enabled, preflight_offline
from scripts.optimization_profile import BudgetGuard, TrainingStepProfiler
from nanochat.exposure_audit import ExposureAudit, rank_database_path
from nanochat.engine import Engine
from nanochat.training_generation import preview_kwargs, resolve_training_cache, training_context, training_generation
from nanochat.hardware_metrics import (nominal_peaks, modeled_utilization_percent,
                                       training_memory_components)
from nanochat.training_routes.architecture import DEFAULTS, resolve_model_type
from nanochat.training_routes.fim import check_fim_rates
from nanochat.training_routes.decay import (
    ADAMW_MATRIX_POLICY, base_muon_momentum, is_matrix_group, safe_decay_product, safe_matrix_decay, scaled_lr,
)
from nanochat.training_routes.parallel import expert_shard_range, partition_experts
from nanochat.training_routes.update_watch import watch_updates
from scripts.training_cli import FULL_SEQUENCE_BACKENDS, cli_supplied as _cli_supplied, base_parser
from nanochat.attention.config import (
    ATTENTION_KV_HEADS, BUDGETED, DEFAULT_TRAIN_ATTENTION, DSA_TRAIN_BACKENDS, RECURRENT, REFERENCE, VARIANTS,
)
from nanochat.attention.fa2_train import GraphedTrainStep, training_backend
from nanochat.gpu_profiles import attention as gpu_attention, detect, runtime
from nanochat.gpu_profiles.precision import check_fp8
from nanochat.attention_report import configure_training_attention, hybrid_execution
from eval.base_eval import evaluate_core
from nanochat.data_profile import parse_data_profile


def validate_base_options(parser, args) -> None:
    """Reject invalid budgets and model dimensions before compute initialization."""
    if args.timing_warmup_steps < 0:
        parser.error("--timing-warmup-steps must be nonnegative")
    if not math.isfinite(args.save_every_seconds) or args.save_every_seconds < 0:
        parser.error("--save-every-seconds must be finite and nonnegative")
    if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
        parser.error("--max-grad-norm must be positive and finite")
    if args.model_seed is not None and args.model_seed < 0:
        parser.error("--model-seed must be nonnegative")
    if args.ffn_hidden_dim is not None and args.ffn_hidden_dim <= 0:
        parser.error("--ffn-hidden-dim must be positive")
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
    if args.total_batch_size not in (None, -1) and args.total_batch_size <= 0:
        parser.error("--total-batch-size must be -1 (automatic) or positive")
    if args.resume_from_step < -1:
        parser.error("--resume-from-step must be -1 or nonnegative")
    if args.resume_from_step >= 0 and args.tokenizer_dir is not None:
        parser.error("--tokenizer-dir applies to fresh BASE runs; resume loads the bound checkpoint tokenizer")
    if args.num_iterations != -1 and args.num_iterations <= 0:
        parser.error("--num-iterations must be -1 or positive")
    if args.target_flops != -1 and (not math.isfinite(args.target_flops) or args.target_flops <= 0):
        parser.error("--target-flops must be -1 or positive and finite")
    if args.target_param_data_ratio != -1 and (not math.isfinite(args.target_param_data_ratio) or args.target_param_data_ratio <= 0):
        parser.error("--target-param-data-ratio must be -1 or positive and finite")
    if (args.num_iterations == -1 and args.target_flops == -1 and args.target_param_data_ratio == -1
            and not (args.finalize_at_epoch_cap or args.resume or args.resume_from_step >= 0)):
        parser.error("specify a positive --num-iterations, --target-flops, or --target-param-data-ratio")
    if args.warmup_steps < 0 or not math.isfinite(args.warmdown_ratio) or not 0 <= args.warmdown_ratio <= 1:
        parser.error("--warmup-steps must be nonnegative and --warmdown-ratio must be in [0, 1]")
    if not math.isfinite(args.final_lr_frac) or args.final_lr_frac < 0:
        parser.error("--final-lr-frac must be nonnegative and finite")
    for option in ("embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr", "weight_decay",
                   "adamw_matrix_lr", "adamw_matrix_weight_decay"):
        value = getattr(args, option)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{option.replace('_', '-')} must be nonnegative and finite")
    if not args.window_pattern or any(letter not in "SL" for letter in args.window_pattern.upper()):
        parser.error("--window-pattern must be a nonempty sequence of S and L")
    if args.long_window is not None and args.long_window <= 0:
        parser.error("--long-window must be positive")
    if args.long_window is not None and not args.resume and args.resume_from_step == -1 and args.long_window < args.max_seq_len:
        parser.error("--long-window must cover --max-seq-len")
    if args.short_window is not None and args.short_window <= 0:
        parser.error("--short-window must be positive")
    if (args.short_window is not None and not args.resume and args.resume_from_step == -1
            and args.short_window > (args.long_window or args.max_seq_len)):
        parser.error("--short-window must be between 1 and the long window")
    if args.resume_from_step == -1 and not args.resume:
        try:
            head_layout(args.depth, args.aspect_ratio, args.head_dim,
                        ATTENTION_KV_HEADS.get(args.attention or DEFAULT_TRAIN_ATTENTION))
        except ValueError as error:
            parser.error(str(error))


def main() -> None:
    strict_replay = os.getenv("NANOCHAT_STRICT_REPLAY") == "1"
    print_banner()

    # -----------------------------------------------------------------------------
    # CLI arguments
    parser = base_parser()
    provided_options = set()
    args = parse_data_profile(parser, "base", provided=provided_options)
    cli_supplied = partial(_cli_supplied, flags=provided_options)
    try:
        resolve_execution_args(args, base=True)
    except ValueError as error:
        parser.error(str(error))
    if args.attention_config is not None and (args.resume or args.resume_from_step >= 0):
        parser.error("--attention-config applies only to fresh runs; resume uses checkpoint attention")
    if args.attention_config is not None:
        from nanochat.attention.composition import load_attention_composition
        try:
            configured_attention, configured_options = load_attention_composition(args.attention_config)
        except (OSError, ValueError, TypeError) as error:
            parser.error(f"--attention-config: {error}")
        if args.attention is not None and args.attention != configured_attention:
            parser.error("--attention conflicts with --attention-config")
        args.attention = configured_attention
        for key, value in configured_options.items():
            if cli_supplied(key) and getattr(args, key) != value:
                parser.error(f"--{key.replace('_', '-')} conflicts with --attention-config")
            setattr(args, key, value)
    if args.run_id is not None and not args.resume:
        parser.error("--run-id requires --resume")
    from nanochat.training_ops.runtime import Controls, operations, activation_sampling
    ops_config = operations()
    parallel_path = vars(args).pop("parallel_config")
    parallel_config = None
    if parallel_path is not None:
        from nanochat.distributed import runtime as parallel_runtime
        from nanochat.distributed.topology import ParallelConfig
        try:
            parallel_config = ParallelConfig.read(parallel_path)
            parallel_config.prepare(args, cli_supplied, get_base_dir())
        except (OSError, ValueError) as error:
            parser.error(str(error))
    cpu_distributed = args.expert_parallel or parallel_config is not None or args.cpu_data_parallel
    if strict_replay:
        torch.use_deterministic_algorithms(True)
    if args.resume_from_step == -1 and not args.resume:
        resolve_model_type(parser, args, experts_supplied=cli_supplied("experts"))
    validate_base_options(parser, args)
    # -----------------------------------------------------------------------------
    # Compute init

    launch_started = time.monotonic()
    device_type = training_device(args, parser)
    if args.fp8 and device_type != "cuda":
        parser.error("--fp8 requires a CUDA device; the flag cannot be ignored")
    explicit_backend = training_attention(args, parser, device_type)
    requested_backend = explicit_backend
    from nanochat.cpu_profiles import runtime as cpu_runtime
    cpu_execution = cpu_runtime.prepare(args, device_type, parser)
    try:
        launch_world_size = validate_distributed_launch(os.environ, device_type, cpu_distributed=cpu_distributed)
    except ValueError as error:
        parser.error(str(error))
    training_engine = training_engine_for(
        args, parser, device_type, distributed_initialized=is_ddp_initialized(), cpu_distributed=cpu_distributed,
    )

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
            tokenizer_dir=None if args.resume_from_step >= 0 else get_tokenizer_dir(args.tokenizer_dir),
            model_paths=offline_model_paths, core_eval=False,
            attention_backend=requested_backend, base_dir=offline_base_dir,
        )
        if not offline_dataset_paths:
            missing.append("dataset: specify --dataset-path or NANOCHAT_DATASET_DIR")
        if missing:
            parser.error("Offline resources are missing:\n" + "\n".join(missing))


    if args.resume_from_step < 0 and not args.resume:
        check_offline_resources()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = training_engine.initialize()
    from nanochat.run_manager import prepare_training_run, record_lock_owner, validate_selected_checkpoint
    selected_run, selection_error, training_lock = prepare_training_run(
        Path(get_base_dir()) / "base_checkpoints", "base", rank=ddp_rank,
        distributed=is_ddp_initialized() and ddp_world_size > 1, resume=args.resume,
        run_id=args.run_id, step=None if args.resume_from_step < 0 else args.resume_from_step,
        model_tag=args.model_tag, default_tag=f"d{args.depth}",
    )
    if selection_error:
        parser.error(selection_error)
    if selected_run:
        args.model_tag = selected_run["model_tag"]
        args.resume_from_step = selected_run["checkpoint_step"]
    gpu_profile = detect.select(args, device, parser)
    expert_group = None
    if args.expert_parallel:
        from types import SimpleNamespace
        expert_group = SimpleNamespace(rank=ddp_rank, size=ddp_world_size)
        if ddp_world_size < 2:
            parser.error("--expert-parallel requires at least two ranks")
        # Rank-varying routes cannot use the static single-device graph or grouped kernels.
        for switch in ("cuda_graph", "compile_projection", "compile_rmsnorm", "grouped_gemm", "moe_fusion", "tune_gemm"):
            if getattr(args, switch) == "on":
                parser.error(f"--{switch.replace('_', '-')}=on is incompatible with --expert-parallel")
            setattr(args, switch, "off")
    from nanochat.training import configure_training_precision
    precision = configure_training_precision(
        device, args, parser, requested_backend, update_matmul_mode=True, cpu_execution=cpu_execution)
    compile_model = False
    if cpu_execution is not None:
        print0(f"CPU execution {json.dumps(cpu_execution.contract(), ensure_ascii=False)}")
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
    saved_schedule = None
    strict_eager_model = strict_replay and not resuming
    muon_schedule = "bounded_warmup"
    if not resuming and args.num_iterations > 0 and args.target_flops > 0:
        parser.error("Choose either --num-iterations or --target-flops for a fresh run")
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


    max_across_ranks = partial(rank_max, distributed=distributed, device=device)


    def report_timings(step, phases):
        report_phase_timings(step, phases, mode=timing_mode, reduce_max=max_across_ranks,
                             print0=print0, run=wandb_run, record=log_run_event)


    # PyTorch invokes these callbacks for the outermost compiler or graph capture event.
    compile_timer = CompileTimer()
    on_compile_start(compile_timer.start)
    on_compile_end(compile_timer.stop)


    # -----------------------------------------------------------------------------
    # Resolve the tokenizer before constructing the model or restoring training state.
    base_dir = get_base_dir()
    if ops_config:
        from nanochat.training_ops.runtime import install_failure_recorder
        install_failure_recorder(base_dir, "base", ddp_rank, micro_batch=args.device_batch_size,
                                 sequence_len=args.max_seq_len, global_batch_tokens=max(args.total_batch_size or 0, 0),
                                 world_size=ddp_world_size)
    output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
    if parallel_config is not None:
        parallel_runtime.admit_workers(parallel_config, args, device, checkpoint_dir)


    def validate_base_checkpoint_metadata(metadata):
        validate_selected_checkpoint(selected_run, metadata)
        saved_options = metadata.get("user_config")
        if not isinstance(saved_options, dict):
            raise ValueError("BASE resume requires the saved training configuration")
        saved_ep = saved_options.get("expert_parallel", False)
        if type(saved_ep) is not bool or saved_ep != args.expert_parallel:
            raise ValueError("BASE checkpoint requires its original --expert-parallel mode for optimizer resume")
        if saved_ep and metadata["optimizer_ranks"] != list(range(ddp_world_size)):
            raise ValueError("Expert optimizer resume requires the original expert parallel world size")


    if resuming:
        print0(f"Resuming optimization from step {args.resume_from_step}")
        checkpoint_load_error = None
        with measure_phase("checkpoint_load"):
            try:
                model_data, _, meta_data, tokenizer = load_checkpoint_with_tokenizer(
                    checkpoint_dir, args.resume_from_step,
                    device if parallel_config is None and expert_group is None else torch.device("cpu"),
                    mmap=expert_group is not None, validate_metadata=validate_base_checkpoint_metadata,
                )
            except Exception as error:
                checkpoint_load_error = f"{type(error).__name__}: {error}"
            raise_if_distributed_loader_error(checkpoint_load_error, "BASE checkpoint load failed")
        try:
            cpu_runtime.validate_resume(meta_data, cpu_execution)
        except ValueError as error:
            parser.error(str(error))
        saved_parallel = meta_data.get("parallel")
        if saved_parallel != (parallel_config.contract() if parallel_config is not None else None):
            parser.error("checkpoint requires its original parallel contract and world size")
        if parallel_config is not None:
            parallel_config.check_restart(meta_data)
        tokenizer_verified = meta_data["tokenizer_verified"]
        saved_user_options = meta_data.get("user_config")
        if getattr(args, "data_profile_identity", None) != saved_user_options.get("data_profile_identity"):
            parser.error("Data profile identity differs from the BASE checkpoint")
        frozen_options = (
            "gdn_qkv_split", "muon_ns_steps",
            "router_balance", "router_z_loss", "fim_rate",
            "mtp_depth", "mtp_weight",
            "depth", "aspect_ratio", "head_dim", "max_seq_len", "window_pattern",
            "device_batch_size", "target_flops", "target_param_data_ratio",
            "embedding_lr", "unembedding_lr", "weight_decay", "matrix_lr", "scalar_lr",
            "warmup_steps", "warmdown_ratio", "final_lr_frac", "fp8", "fp8_recipe",
            "eval_tokens", "eval_every", "eval_final_only", "core_metric_every", "core_metric_max_per_task",
            "sample_every", "save_every", "save_every_seconds", "max_grad_norm",
            "sample_context_len", "sample_max_new_tokens", "sample_temperature", "sample_top_k",
            "sample_seed", "sample_tools",
            "compute_dtype", "strict_fp32",
        )
        from nanochat.gpu_profiles.policy import restore_switches
        try:
            restore_switches(args, saved_user_options, cli_supplied)
            resolve_execution_args(args, base=True, saved=saved_user_options)
        except ValueError as error:
            parser.error(str(error))
        for option in ("length_warmup", "gap_every", "fim_spm_rate"):
            if option in saved_user_options:
                frozen_options += (option,)
            elif getattr(args, option):
                parser.error(f"Cannot add {option} to a fixed training trajectory")
        if meta_data.get("optimization_run", {}).get("budget") is not None:
            frozen_options += ("budget_reserve_seconds", "budget_expected_step_seconds")
        for option in frozen_options:
            if option not in saved_user_options:
                parser.error(f"BASE checkpoint is missing training option {option}")
            saved_value = saved_user_options[option]
            if cli_supplied(option) and getattr(args, option) != saved_value:
                parser.error(f"--{option.replace('_', '-')} conflicts with the resumed training schedule")
            setattr(args, option, saved_value)
        if args.compute_dtype is None:
            args.compute_dtype = meta_data["precision_policy"]["compute_dtype"]
        saved_mode = meta_data["precision_policy"].get(
            "fp32_matmul_mode", "tf32" if meta_data["precision_policy"]["tf32_enabled"] else "strict")
        if cli_supplied("fp32_matmul_mode") and args.fp32_matmul_mode != saved_mode:
            parser.error("--fp32-matmul-mode conflicts with the resumed precision policy")
        args.fp32_matmul_mode = saved_mode
        from nanochat.training import configure_training_precision
        precision = configure_training_precision(
            device, args, parser, requested_backend, cpu_execution=cpu_execution)
        if args.fp8 and device_type != "cuda":
            parser.error("the resumed --fp8 training policy requires a CUDA device")
        if args.fp8_recipe != FP8_RECIPE:
            parser.error("the resumed FP8 recipe must be tensorwise; rowwise is not implemented")
        saved_schedule = meta_data.get("training_schedule")
        if any(name in saved_user_options for name in ("lr_phases", "lr_decay")):
            parser.error("BASE checkpoint uses a removed learning-rate schedule")
        if (not isinstance(saved_schedule, dict) or saved_schedule.get("lr_policy") != "nanochat-linear-v1"
                or saved_schedule.get("lr_update_endpoint") is not True
                or saved_schedule.get("weight_decay_scaled") is None):
            parser.error("BASE resume requires the current learning rate and weight decay schedule")
        from nanochat.checkpoint_resume import validate_base_lr_schedule, validate_base_matrix_schedule
        try:
            validate_base_lr_schedule(saved_user_options, saved_schedule)
            matrix_optimizer = validate_base_matrix_schedule(saved_user_options, saved_schedule)
        except ValueError as error:
            parser.error(str(error))
        if cli_supplied("matrix_optimizer") and args.matrix_optimizer != matrix_optimizer:
            parser.error("--matrix-optimizer conflicts with the checkpoint's frozen optimizer type")
        args.matrix_optimizer = matrix_optimizer
        if matrix_optimizer == "adamw":
            for option in ("adamw_matrix_lr", "adamw_matrix_weight_decay"):
                saved_value = saved_user_options[option]
                if cli_supplied(option) and getattr(args, option) != saved_value:
                    parser.error(f"--{option.replace('_', '-')} conflicts with the checkpoint's frozen optimizer settings")
                setattr(args, option, saved_value)
        if bool(saved_schedule.get("strict_replay", False)) != strict_replay:
            parser.error("NANOCHAT_STRICT_REPLAY must match the checkpoint optimizer execution policy")
        strict_eager_model = saved_schedule.get("strict_eager_model", False)
        if type(strict_eager_model) is not bool or (strict_eager_model and not strict_replay):
            parser.error("Invalid BASE checkpoint model execution policy")
        if matrix_optimizer == "muon" and saved_schedule.get("muon_momentum_schedule") != muon_schedule:
            parser.error("Unsupported BASE Muon momentum schedule")
        for option in ("num_iterations", "total_batch_size"):
            saved_value = saved_schedule[option]
            if cli_supplied(option) and getattr(args, option) != saved_value:
                parser.error(f"--{option.replace('_', '-')} conflicts with the checkpoint's frozen schedule")
            setattr(args, option, saved_value)
        saved_flops_estimate = saved_schedule.get("flops_estimate")
        if saved_flops_estimate not in TRAINING_FLOPS_ESTIMATES:
            parser.error("Unsupported checkpoint FLOPs estimate")
        if cli_supplied("flops_estimate") and args.flops_estimate != saved_flops_estimate:
            parser.error("--flops-estimate conflicts with the checkpoint's frozen schedule")
        args.flops_estimate = saved_flops_estimate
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
        tokenizer = get_tokenizer(args.tokenizer_dir, expected_sha256=args.tokenizer_sha256)
        tokenizer_verified = True
        fingerprint = tokenizer_sha256(tokenizer)
        if distributed:
            fingerprints = [None] * ddp_world_size
            dist.all_gather_object(fingerprints, fingerprint)
            if len(set(fingerprints)) != 1:
                raise ValueError("Training ranks loaded different tokenizers.")
    if args.tokenizer_sha256 is not None and tokenizer_sha256(tokenizer) != args.tokenizer_sha256:
        parser.error("--tokenizer-sha256 differs from the checkpoint tokenizer")
    if args.matrix_optimizer == "adamw":
        if ddp_world_size != 1 or parallel_config is not None or args.expert_parallel:
            parser.error("The BASE AdamW matrix research policy requires a single rank without parallel sharding")
        if (args.gdn_qkv_split != "whole" or args.muon_ns_steps != 5
                or any(cli_supplied(option) for option in ("matrix_lr", "weight_decay", "gdn_qkv_split", "muon_ns_steps"))):
            parser.error("Muon matrix LR, decay, QKV split and iteration overrides require --matrix-optimizer=muon")
    elif any(cli_supplied(option) for option in ("adamw_matrix_lr", "adamw_matrix_weight_decay")):
        parser.error("AdamW matrix LR and decay overrides require --matrix-optimizer=adamw")
    print0(f"Tokenizer: {json.dumps(tokenizer_artifact_info(tokenizer), ensure_ascii=False)}")
    print0(f"COMPUTE_DTYPE: {precision.dtype} ({precision.reason})")

    try:
        check_fim_rates(args.fim_rate, args.fim_spm_rate)
    except ValueError as error:
        parser.error(str(error))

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
            if (not isinstance(state, dict) or not isinstance(config, dict)
                    or state.get("version") != (3 if config.get("packing_algorithm") == "obfd_window_v1" else 2)):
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

    for name, default, minimum in (("shuffle_buffer_size", 4096, 0), ("shuffle_active_groups", 4, 1),
                                   ("shuffle_buffer_bytes", 256 * 1024**2, 1)):
        value = getattr(args, name)
        if resuming:
            saved = {state["config"].get(name) for state in saved_shuffle_states}
            if None in saved or len(saved) != 1 or (value is not None and value not in saved):
                parser.error(f"Inconsistent checkpoint or command line setting for {name}")
            value = saved.pop()
        if value is None:
            value = default
        if type(value) is not int or value < minimum:
            parser.error(f"{name} must be at least {minimum}")
        setattr(args, name, value)

    if resuming:
        saved_user_config = meta_data.get("user_config", {})
        version = saved_user_config.get("ffn_width_version")
        if type(version) is not int or version != 2:
            parser.error("Unsupported checkpoint FFN width policy")
        if args.dataset_path is None:
            args.dataset_path = saved_user_config.get("dataset_path")
        prior_lifecycle = (meta_data.get("training_data_identity") or {}).get("lifecycle")
        if prior_lifecycle is not None and args.data_isolation_report is None:
            args.data_isolation_report = prior_lifecycle["dataset"]["report"]["path"]
        check_offline_resources()


    def audit_training_data(resume_metadata=None):
        strict = bool(args.data_isolation_report or args.strict_data_isolation
                      or os.getenv("NANOCHAT_STRICT_DATA_ISOLATION") == "1")
        if strict and (not args.data_isolation_report or not args.reject_cross_split_duplicates):
            raise ValueError("Strict BASE data isolation requires --data-isolation-report and enabled isolation")
        report, snapshot = admit_base_dataset(
            args.dataset_path, Path(base_dir) / "data_quality" / output_dirname,
            continual_config=args.continual_config,
            check_text=args.reject_cross_split_duplicates and not strict,
        )
        identity = dataset_identity(report)
        train = report["splits"]["train"]
        if strict:
            from nanochat.lifecycle_isolation import bind_report
            from nanochat.tokenizer import read_tokenizer_manifest

            proof = bind_report(args.data_isolation_report, report)
            if resume_metadata is None:
                try:
                    manifest = read_tokenizer_manifest(get_tokenizer_dir(args.tokenizer_dir))
                except OSError as error:
                    raise ValueError("Strict BASE requires a tokenizer with fitted Train provenance") from error
                if (manifest.get("sampling_policy", {}).get("data_isolation") != proof
                        or manifest.get("tokenizer_snapshot_sha256") != tokenizer_sha256(tokenizer)
                        or not manifest.get("sampled_text_stream_sha256")):
                    raise ValueError("Tokenizer training provenance differs from the BASE isolation proof")
                tokenizer_proof = {
                    "status": "PASS", "snapshot_sha256": tokenizer_sha256(tokenizer),
                    "sampled_text_stream_sha256": manifest["sampled_text_stream_sha256"],
                    "training_policy_sha256": manifest["identity_sha256"],
                }
            else:
                prior = resume_metadata.get("training_data_identity", {}).get("lifecycle", {})
                tokenizer_proof = prior.get("tokenizer", {})
                if (tokenizer_proof.get("status") != "PASS"
                        or tokenizer_proof.get("snapshot_sha256") != tokenizer_sha256(tokenizer)):
                    raise ValueError("Strict BASE resume requires checkpoint-bound tokenizer data provenance")
            identity["lifecycle"] = {"dataset": proof, "tokenizer": tokenizer_proof}
            identity["isolation"].update(complete=True, passed=True)
            identity["splits"] = proof["splits"]
            train = proof["splits"]["train"]
        else:
            print0("BASE tokenizer data isolation: NOT_VERIFIED")
        validation_fingerprint = report["validation_data_fingerprint"]
        if resume_metadata is not None:
            saved_identity = resume_metadata.get("training_data_identity")
            identity_error = None
            if saved_identity is None:
                identity_error = "BASE resume requires a checkpoint with verified Train/Val data identity."
            elif (saved_identity != identity
                  or resume_metadata.get("validation_protocol") != BASE_VALIDATION_PROTOCOL
                  or resume_metadata.get("validation_data_fingerprint") != validation_fingerprint):
                identity_error = "Dataset identity differs from the checkpoint (Train, Val, optional Test, or Manifest)."
            raise_if_distributed_loader_error(identity_error, "BASE resume refused")
        return snapshot, identity, validation_fingerprint, train


    if resuming:
        isolation_snapshot, training_data_identity, validation_data_fingerprint, train_split = audit_training_data(meta_data)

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
    if resuming:
        algorithms = {state["config"].get("packing_algorithm") for state in saved_shuffle_states}
        if len(algorithms) != 1 or next(iter(algorithms)) not in ("fifo_bestfit_v1", "obfd_window_v1"):
            parser.error("Checkpoint has an unsupported or inconsistent packing algorithm")
        saved_policy = "obfd" if "obfd_window_v1" in algorithms else "fifo_bestfit"
        if args.packing_policy is not None and args.packing_policy != saved_policy:
            parser.error("--packing-policy conflicts with the checkpoint dataloader state")
        args.packing_policy = saved_policy
    else:
        args.packing_policy = args.packing_policy or "obfd"
    args.row_group_cache_bytes = 0
    if args.row_group_cache_mib is not None:
        if args.row_group_cache_mib < 0:
            parser.error("--row-group-cache-mib must be nonnegative")
        args.row_group_cache_bytes = args.row_group_cache_mib * 1024**2
    if resuming:
        sizes = [state["config"].get("row_group_cache_bytes", 0) for state in saved_shuffle_states]
        if any(type(size) is not int or size < 0 or size != sizes[0] for size in sizes):
            parser.error("Invalid or inconsistent checkpoint Row Group cache capacities")
        if args.row_group_cache_mib is not None and args.row_group_cache_bytes != sizes[0]:
            parser.error("--row-group-cache-mib conflicts with the checkpoint dataloader state")
        args.row_group_cache_bytes = sizes[0]
    for option, default in (("context_overlap", 0), ("long_doc_fraction", None)):
        value = getattr(args, option)
        if resuming:
            saved_values = {state["config"].get(option, default) for state in saved_shuffle_states}
            if len(saved_values) != 1 or (value is not None and value not in saved_values):
                parser.error(f"--{option.replace('_', '-')} conflicts with checkpoint")
            value = saved_values.pop()
        setattr(args, option, default if value is None else value)
    if not 0 <= args.context_overlap < args.max_seq_len:
        parser.error("--context-overlap must be nonnegative and below --max-seq-len")
    if args.long_doc_fraction is not None and not 0 <= args.long_doc_fraction <= 1:
        parser.error("--long-doc-fraction must be between 0 and 1")
    monitor_context = bool(args.context_overlap or args.long_doc_fraction is not None)
    packed_epoch_budget = "max_epoch" in ops_config.get("training_budget", {})
    if args.finalize_at_epoch_cap is None:
        args.finalize_at_epoch_cap = bool(resuming and meta_data.get("user_config", {}).get("finalize_at_epoch_cap"))
    if args.finalize_at_epoch_cap and (not packed_epoch_budget or args.eval_every <= 0):
        parser.error("--finalize-at-epoch-cap requires max_epoch and Base validation")
    finite_epoch_limit = (saved_schedule.get("finite_epoch_limit") if resuming else
                          ops_config["training_budget"]["max_epoch"] if args.finalize_at_epoch_cap else None)
    if finite_epoch_limit is not None:
        if (not args.finalize_at_epoch_cap or not packed_epoch_budget
                or finite_epoch_limit != ops_config["training_budget"]["max_epoch"]):
            parser.error("The finite Base epoch cap must match the checkpoint schedule")
        if args.length_warmup:
            parser.error("Finite Base epoch planning requires a fixed context length")
    if packed_epoch_budget and not resuming:
        if args.track_packed_refs is False:
            parser.error("max_epoch requires packed reference tracking")
        args.track_packed_refs = True
    if args.packing_buffer_size <= 0:
        parser.error("--packing-buffer-size must be positive")
    for option, default in (("bad_sample_policy", "error"),
                            ("max_document_chars", None), ("max_document_tokens", None),
                            ("track_packed_refs", False)):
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
    if packed_epoch_budget and not args.track_packed_refs:
        parser.error("max_epoch requires packed references in the resume checkpoint")
    for option in ("max_document_chars", "max_document_tokens"):
        value = getattr(args, option)
        if value is not None and value <= 0:
            parser.error(f"--{option.replace('_', '-')} must be positive")

    # Switching attention and target semantics would invalidate exact replay.
    if resuming:
        saved_policy = meta_data.get("training_policy")
        if (not isinstance(saved_policy, dict) or saved_policy.get("target_weighting") != "global_valid_token"
                or type(saved_policy.get("independent_documents")) is not bool
                or type(saved_policy.get("reset_document_positions")) is not bool):
            parser.error("Missing or unsupported BASE document or target weighting policy")
        if saved_policy["reset_document_positions"]:
            parser.error("Segmented BASE checkpoints cannot resume with continuous RoPE when the saved policy resets positions. "
                         "Start a new BASE run or use the weights in a later stage.")
        saved_independent = saved_policy["independent_documents"]
        if args.independent_documents is not None and args.independent_documents != saved_independent:
            parser.error("--independent-documents conflicts with the checkpoint training policy.")
        args.independent_documents = saved_independent
        saved_audit_dir = meta_data.get("user_config", {}).get("exposure_audit_dir")
        if saved_policy.get("exposure_audit", bool(saved_audit_dir)) is not bool(saved_audit_dir):
            parser.error("Checkpoint exposure audit policy and path disagree.")
        if args.exposure_audit_dir is not None and args.exposure_audit_dir != saved_audit_dir:
            parser.error("--exposure-audit-dir conflicts with the checkpoint audit path.")
        args.exposure_audit_dir = saved_audit_dir
    elif args.independent_documents is None:
        args.independent_documents = True
    if args.exposure_audit_dir:
        if resuming and not args.track_packed_refs:
            parser.error("Checkpoint did not track packed references; cannot resume exact exposure audit.")
        args.track_packed_refs = True

    token_bytes = get_token_bytes(device=device, tokenizer=tokenizer)
    vocab_size = tokenizer.get_vocab_size()
    if os.environ.get("NANOCHAT_TRIAL_VOCAB") and vocab_size != int(os.environ["NANOCHAT_TRIAL_VOCAB"]):
        parser.error("Tokenizer vocabulary differs from the scaling grid")
    print0(f"Vocab size: {vocab_size:,}")

    # -----------------------------------------------------------------------------
    # Initialize the Model

    def build_model_meta(depth, attention, *, aspect_ratio=None):
        from scripts.model_scale import build_model_meta as build
        try:
            return build(args, depth, attention, vocab_size, precision.dtype_name, aspect_ratio=aspect_ratio)
        except ValueError as error:
            parser.error(str(error))


    from scripts.model_scale import resolve_training_batch
    plan_batch = partial(
        resolve_training_batch, args=args, parser=parser, build_reference=build_model_meta,
        world_size=ddp_world_size, gpu_profile=gpu_profile,
        auto_microbatch=not resuming and not distributed and not cli_supplied("device_batch_size"),
    )

    def train_loader_options(resume_state, loader_device):
        return dict(
            split="train", device=loader_device, resume_state_dict=resume_state, data_dir=args.dataset_path,
            shuffle_seed=args.data_shuffle_seed, independent_documents=args.independent_documents,
            shuffle_buffer_size=args.shuffle_buffer_size, shuffle_active_groups=args.shuffle_active_groups,
            shuffle_buffer_bytes=args.shuffle_buffer_bytes, buffer_size=args.packing_buffer_size,
            fim_rate=args.fim_rate, fim_spm_rate=args.fim_spm_rate, packing_policy=args.packing_policy,
            context_overlap=args.context_overlap, long_doc_fraction=args.long_doc_fraction,
            row_group_cache_bytes=args.row_group_cache_bytes, tokenized_cache_dir=args.tokenized_cache_dir,
            bad_sample_policy=args.bad_sample_policy, max_document_chars=args.max_document_chars,
            max_document_tokens=args.max_document_tokens, track_packed_refs=args.track_packed_refs,
            reject_cross_split_duplicates=args.reject_cross_split_duplicates,
            isolation_snapshot=isolation_snapshot, max_train_epochs=finite_epoch_limit,
            **({"tokenizer_threads": 1} if cpu_execution is not None else {}),
        )


    def finite_training_horizon(accumulation):
        from nanochat.training_routes.lr_schedule import effective_update_steps

        options = train_loader_options(None, "cpu")
        # Source attribution does not affect packing or the target mask.
        options["track_packed_refs"] = False
        local_targets = []
        failure = None
        try:
            for _, _, state, *_ in tokenizing_distributed_data_loader_with_state_bos_bestfit(
                    tokenizer, args.device_batch_size, args.max_seq_len, **options):
                if not state.get("finite_eof"):
                    local_targets.append(state["batch_metrics"]["supervised_tokens"])
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        raise_if_distributed_loader_error(failure, "Finite Base schedule planning failed")
        rank_batches = [local_targets]
        if distributed:
            rank_batches = [None] * ddp_world_size
            dist.all_gather_object(rank_batches, local_targets)
        return effective_update_steps(rank_batches, accumulation)


    def resolve_training_horizon(compute_plan, target_tokens):
        """Reject a rounded-down zero-step schedule before allocating fresh weights."""
        if finite_epoch_limit is not None and not resuming:
            with measure_phase("finite_epoch_plan"):
                iterations = finite_training_horizon(grad_accum_steps)
            if args.num_iterations > 0:
                iterations = min(iterations, args.num_iterations)
            elif args.target_flops > 0:
                iterations = min(iterations, compute_plan.budget_steps(args.target_flops))
            label = "Exact number of valid optimizer windows in the finite Base schedule"
            if iterations == 0:
                parser.error("The finite Base schedule contains no authorized optimizer updates")
        elif args.num_iterations > 0:
            iterations = args.num_iterations
            label = "Using user-provided number of iterations"
        elif args.target_flops > 0:
            iterations = compute_plan.budget_steps(args.target_flops)
            label = "Complete updates within estimated FLOPs budget (rounded down)"
        else:
            iterations = target_tokens // compute_plan.batch_size
            label = "Calculated number of iterations from target data:param ratio"
        if iterations < 1:
            parser.error(
                "The requested training horizon yields zero optimizer steps; "
                "increase --target-flops or --target-param-data-ratio, or set --num-iterations."
            )
        if compute_plan.length_plan is not None:
            try:
                compute_plan.length_plan.validate_horizon(iterations)
            except ValueError as error:
                parser.error(f"--length-warmup: {error}")
        return iterations, label


    def build_compute_plan(model, batch_size):
        if args.length_warmup and (args.mtp_depth or args.experts or args.context_overlap):
            parser.error("Length warmup requires full attention mode without MTP, experts or overlap")
        try:
            return TrainingComputePlan(model, batch_size, args.length_warmup, args.flops_estimate,
                                       mtp_depth=args.mtp_depth)
        except ValueError as error:
            parser.error(str(error))

    if expert_group is not None and (args.sample_every > 0 or args.core_metric_every > 0):
        parser.error("Expert parallel training requires disabling periodic generation and CORE/chatcore")
    if resuming:
        model_config = model_config_from_checkpoint(meta_data)
        if expert_group is not None and meta_data.get("training_policy", {}).get("expert_initialization") != "global-id-v1":
            parser.error("Checkpoint uses an unsupported expert initialization policy")
        resolve_model_type(parser, args, experts_supplied=cli_supplied("experts"), checkpoint=model_config)
        for key in DEFAULTS:
            saved = getattr(model_config, key)
            if key == "position" and saved is not None:
                from dataclasses import asdict
                saved = asdict(saved)
            if cli_supplied(key) and getattr(args, key) != saved:
                parser.error(f"{key} conflicts with the checkpoint architecture")
            setattr(args, key, saved)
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
            ("native_ablation", saved_user_config.get("native_ablation")),
            ("dsa_top_k", model_config.dsa_top_k),
            ("qsa_budget", model_config.qsa_budget),
            ("sparse_budget", model_config.sparse_budget if model_config.attention_variant in BUDGETED else None),
            ("embedding_precision", model_config.embedding_precision),
            ("ffn_activation", model_config.ffn_activation),
            ("long_window", model_config.long_window),
            ("short_window", model_config.short_window),
            ("ffn_expansion", saved_user_config.get("ffn_expansion", 4.0 if args.ffn_hidden_dim is None else None)),
            ("ffn_align", saved_user_config.get("ffn_align", 128)),
        ):
            requested = getattr(args, option)
            if requested is not None and requested != saved_value:
                parser.error(f"--{option.replace('_', '-')}={requested} conflicts with checkpoint value {saved_value}.")
            setattr(args, option, saved_value)
        if args.attention is not None:
            requested_kv_heads = ATTENTION_KV_HEADS.get(args.attention, model_config.n_head)
            if (args.attention if args.attention in VARIANTS else None) != model_config.attention_variant:
                parser.error("--attention conflicts with checkpoint attention variant")
            if ((args.attention == "dsa") != (model_config.dsa_top_k is not None)
                    or (args.attention == "gdn+qsa") != (model_config.qsa_budget is not None)
                    or (args.attention == "mla") != model_config.use_mla):
                parser.error("--attention conflicts with checkpoint attention type")
            if args.attention != "gdn+qsa" and requested_kv_heads != model_config.n_kv_head:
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
            args.attention = "mla" if model_config.use_mla else saved_user_config.get("attention")
            if model_config.dsa_top_k is not None:
                args.attention = "dsa"
            if model_config.qsa_budget is not None:
                args.attention = "gdn+qsa"
            if model_config.attention_variant:
                args.attention = model_config.attention_variant
        with measure_phase("model_init"), torch.device("meta"):
            model = GPT(model_config)
        if parallel_config is not None:
            parallel_memory = parallel_runtime.preflight(
                parallel_config, args, model, precision.dtype, device, meta_data.get("checkpoint_id"))
            print0(f"Parallel preflight: {parallel_memory}")
        param_counts = model.num_scaling_params()
        (num_scaling_params, target_tokens, D_REF, B_REF, total_batch_size,
         tokens_per_fwdbwd, world_tokens_per_fwdbwd, grad_accum_steps) = plan_batch(model)
        compute_plan = build_compute_plan(model, total_batch_size)
        num_iterations, horizon_label = resolve_training_horizon(compute_plan, target_tokens)
        if ("planned_flops" in saved_schedule
                and saved_schedule["planned_flops"] != compute_plan.total_cost(num_iterations)):
            parser.error("Resolved FLOPs plan differs from the checkpoint")
        with measure_phase("checkpoint_load"):
            if expert_group is not None:
                try:
                    partition_experts(model, model_data, expert_group)
                except ValueError as error:
                    parser.error(str(error))
            if (parallel_config is not None or expert_group is not None) and device.type == "cuda":
                model_data = {name: tensor.to(device) for name, tensor in model_data.items()}
            model.load_state_dict(model_data, strict=True, assign=True)
            del model_data
        with measure_phase("model_init"):
            model.init_rotary_embeddings()
    else:
        args.attention = args.attention or DEFAULT_TRAIN_ATTENTION
        if args.attention in BUDGETED:
            if args.sparse_budget is None:
                args.sparse_budget = 128
            if args.sparse_budget < 2:
                parser.error("--sparse-budget must be at least 2")
        elif args.sparse_budget is not None:
            parser.error("--sparse-budget requires " + ", ".join(BUDGETED))
        if args.attention == "gdn+qsa":
            if args.qsa_budget is None:
                args.qsa_budget = 128
        elif args.qsa_budget is not None:
            parser.error("--qsa-budget requires --attention gdn+qsa")
        if args.attention == "dsa":
            if args.dsa_top_k is None:
                args.dsa_top_k = 128
            if args.dsa_top_k < 2:
                parser.error("--dsa-top-k must be at least 2")
        elif args.dsa_top_k is not None:
            parser.error("--dsa-top-k requires --attention dsa")
        args.ffn_activation = args.ffn_activation or DEFAULT_FFN_ACTIVATION
        args.model_seed = 42 if args.model_seed is None else args.model_seed
        cpu_mixed = cpu_execution is not None and precision.dtype == torch.bfloat16
        args.embedding_precision = args.embedding_precision or ("C" if cpu_mixed else "A")
        args.ffn_align = 128 if args.ffn_align is None else args.ffn_align

        # Data order has its own seed. Only model initialization uses this seed.
        torch.manual_seed(args.model_seed)
        if device_type == "cuda":
            torch.cuda.manual_seed_all(args.model_seed)
        with measure_phase("model_init"):
            model = build_model_meta(args.depth, args.attention)
        if expert_group is not None:
            try:
                expert_shard_range(model.config.experts, expert_group)
            except ValueError as error:
                parser.error(str(error))
        if parallel_config is not None:
            parallel_memory = parallel_runtime.preflight(parallel_config, args, model, precision.dtype, device)
            print0(f"Parallel preflight: {parallel_memory}")
        param_counts = model.num_scaling_params()
        (num_scaling_params, target_tokens, D_REF, B_REF, total_batch_size,
         tokens_per_fwdbwd, world_tokens_per_fwdbwd, grad_accum_steps) = plan_batch(model)
        compute_plan = build_compute_plan(model, total_batch_size)
        if finite_epoch_limit is None:
            num_iterations, horizon_label = resolve_training_horizon(compute_plan, target_tokens)
        isolation_snapshot, training_data_identity, validation_data_fingerprint, train_split = audit_training_data()
        if finite_epoch_limit is not None:
            num_iterations, horizon_label = resolve_training_horizon(compute_plan, target_tokens)
        with measure_phase("model_init"):
            if expert_group is not None:
                partition_experts(model, None, expert_group)
            model.to_empty(device=device)
            model.init_weights(expert_seed=args.model_seed if expert_group is not None else None)

    if resuming:
        if (cli_supplied("qsa_attention_backend")
                and args.qsa_attention_backend != model.config.qsa_attention_backend):
            parser.error("--qsa-attention-backend conflicts with the checkpoint architecture")
        args.qsa_attention_backend = model.config.qsa_attention_backend

    if args.native_ablation is not None:
        from nanochat.experiments.native_ablation import freeze_component
        freeze_component(model, args.native_ablation, resuming=resuming)

    # Allocate fixed training shapes outside torch.compile and CUDA graph capture.
    if model.config.position is not None or model.config.qsa_dynamic_rope:
        model.grow_rotary_cache(args.max_seq_len)
    prior_policy = meta_data.get("training_policy", {}) if resuming else {}
    if args.residual_gate_probe_every < 0 or args.residual_gate_probe_tokens < 1:
        parser.error("Residual gate probing requires a nonnegative interval and positive token cap")
    if args.residual_gate_probe_every and model.stream_readout is None and model.config.residual_mode != "learned":
        parser.error("Residual gate probing requires --residual-mode=learned or Qwen four-stream gates")
    if args.residual_gate_probe_every:
        from nanochat.experiments.gate_diagnostics import capture_learned_gate_updates, probe_residual_gates
    check_fp8(gpu_profile, args.fp8, parser)
    preference = explicit_backend
    if not args.fa2_deterministic:
        preference = gpu_attention.training_default(gpu_profile, explicit_backend, resuming=resuming)
    if resuming and explicit_backend in (None, "auto"):
        preference = prior_policy.get("attention_backend")
    preference = gpu_attention.choose(gpu_profile, preference, model.config, precision.dtype)
    requested_backend = training_backend(model.config, device, precision.dtype, preference)
    if args.dsa_backend is not None:
        if args.attention != "dsa":
            parser.error("--dsa-backend requires --attention=dsa")
    if args.attention == "dsa":
        saved_dsa_backend = prior_policy.get("dsa_backend")
        if resuming:
            if saved_dsa_backend not in DSA_TRAIN_BACKENDS:
                parser.error("DSA resume requires a checkpoint with a supported dsa_backend")
            if args.dsa_backend is not None and args.dsa_backend != saved_dsa_backend:
                parser.error("--dsa-backend conflicts with the checkpoint training policy")
            args.dsa_backend = saved_dsa_backend
        else:
            args.dsa_backend = args.dsa_backend or "compact"
    if args.full_sequence_backend == "standard":
        args.full_sequence_backend = None
    for option in ("full_sequence_backend", "fa2_deterministic"):
        if option in prior_policy:
            supplied = cli_supplied(option) or (option == "fa2_deterministic" and args.fa2_deterministic is not None)
            if supplied and prior_policy[option] != getattr(args, option):
                parser.error(f"--{option.replace('_', '-')} conflicts with the checkpoint training policy")
            setattr(args, option, prior_policy[option])
    if args.full_sequence_backend is not None and args.full_sequence_backend not in FULL_SEQUENCE_BACKENDS:
        parser.error("Checkpoint contains an unsupported full_sequence_backend")
    if args.dsa_backend == "indexed":
        if (model.config.dsa_index_pattern or model.config.dsa_mla or device.type != "cuda"
                or precision.dtype != torch.bfloat16 or distributed or args.fp8 or args.length_warmup
                or args.cuda_graph != "off" or args.compile_graph_model or args.full_sequence_backend is not None
                or requested_backend != "sdpa" or torch.are_deterministic_algorithms_enabled()):
            parser.error("Indexed DSA requires plain DSA, single CUDA BF16, SDPA, fixed length, "
                         "--cuda-graph=off, and no strict replay, FP8 or whole-sequence backend")
        from nanochat.attention.indexed_train import enable_indexed_training
        try:
            enable_indexed_training(model, args.device_batch_size, args.max_seq_len)
        except ValueError as error:
            parser.error(str(error))
    if args.fa2_deterministic and (requested_backend not in ("auto", "fa2")
                                   or args.attention not in ("mha", "mqa", "gqa-2", "gqa-4")):
        parser.error("--fa2-deterministic requires FA2 with MHA, MQA or GQA")
    if (not resuming and not cli_supplied("full_sequence_backend")
            and args.full_sequence_backend is None and gpu_profile is not None
            and gpu_profile.name == "4060" and device.type == "cuda" and not distributed
            and precision.dtype == torch.bfloat16 and not args.independent_documents
            and model.config.text_profile == "native"):
        if (args.attention in (*RECURRENT, "gdn+qsa")
                or (args.attention in VARIANTS and args.attention not in ("swa-gqa", *REFERENCE))):
            args.full_sequence_backend = "torch"
    if args.full_sequence_backend:
        if args.attention not in (*VARIANTS, "gdn+qsa", "dsa") or args.attention in ("swa-gqa", *REFERENCE):
            parser.error("--full-sequence-backend requires recurrent or sparse attention")
        if args.full_sequence_backend == "fla":
            if args.attention not in (*RECURRENT, "gdn+qsa") or device.type != "cuda" or precision.dtype != torch.bfloat16:
                parser.error("FLA requires a recurrent model with CUDA BF16")
            try:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule
                from fla.ops.gated_delta_product import chunk_gated_delta_product
                from fla.ops.kda import chunk_kda
                if not all(map(callable, (chunk_gated_delta_rule, chunk_gated_delta_product, chunk_kda))):
                    raise ImportError("FLA chunk operators must be callable")
            except ImportError as error:
                parser.error(f"Install fla-core==0.6.2 for --full-sequence-backend fla ({error})")
    from nanochat.attention.fa2_train import configure_training_layers
    configure_training_layers(model, args)
    attention_report = configure_training_attention(
        model, device, requested_backend, args.device_batch_size, args.independent_documents,
        Path(checkpoint_dir), ddp_rank, attention_name=args.attention, dsa_backend=args.dsa_backend,
    )
    backend = attention_report["selected"]
    if cpu_execution is not None:
        try:
            cpu_execution.configure_model(model)
            cpu_execution.check_model_memory(model, args.device_batch_size, args.max_seq_len)
        except (RuntimeError, ValueError) as error:
            parser.error(str(error))
    if args.fa2_deterministic and backend != "fa2":
        parser.error("--fa2-deterministic requires a resolved external FA2 backend")
    print0(f"Attention 预检报告：{json.dumps(attention_report, ensure_ascii=False)}")
    sample_policy = training_context(model.config, args.sample_context_len)
    sample_settings = training_generation(args, "sample")
    sample_paged_cache = resolve_training_cache(args, "sample", model, meta_data if resuming else None, resuming=resuming)
    if resuming:
        saved_training_policy = meta_data.get("training_policy", {})
        if saved_training_policy.get("compute_dtype") not in (None, str(precision.dtype)):
            raise ValueError("Checkpoint compute dtype differs from this training launch")
        if saved_training_policy.get("attention_backend") not in (None, backend):
            raise ValueError("Checkpoint attention backend differs from this training launch")
    print0(f"Attention backend: {backend}")
    if backend == "fa2":
        print0(f"FA2 training backend: {attention_report['training_backend']}")
    if backend == "sdpa" and device.type == "cuda" and "S" in model.config.window_pattern.upper():
        print0("SDPA uses an explicit mask for sliding-window attention, which may reduce training throughput.")

    model_config_binding = bind_model_config(model.config)
    if launch_contract := os.environ.get("NANOCHAT_GPU_PREFLIGHT_CONTRACT"):
        admitted = json.loads(launch_contract)
        observed = {"version": 1, "model_config": model_config_binding["model_config"],
                    "backend": backend, "world_size": ddp_world_size}
        if admitted != observed:
            expected_config = admitted.get("model_config", {})
            actual_config = observed["model_config"]
            changed = sorted(key for key in expected_config.keys() | actual_config.keys()
                             if expected_config.get(key) != actual_config.get(key))
            parser.error("Effective BASE configuration differs from the admitted GPU preflight "
                         f"(model fields: {', '.join(changed) or 'none'}; "
                         f"backend: {backend}; world size: {ddp_world_size})")
        if strict_replay or args.cuda_graph != "off":
            parser.error("Effective BASE configuration differs from the admitted GPU preflight")
    model_config_kwargs = model_config_binding["model_config"]
    if args.experts and args.fp8:
        parser.error("Sparse expert dispatch does not support FP8 padding yet")
    print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
    args.mtp = args.mtp_depth > 0
    if args.text_profile == "plain" and args.mtp:
        parser.error("plain text training does not support MTP")
    if args.mtp and model.mtp_layer is None:
        parser.error("MTP requires a dedicated attention decoder")
    if model.mtp_layer is not None and not args.mtp:
        parser.error("A dedicated MTP decoder requires a positive MTP depth")
    if not 0 <= args.mtp_depth < args.max_seq_len or not math.isfinite(args.mtp_weight) or args.mtp_weight < 0:
        parser.error("MTP depth must be below context length and weight finite and nonnegative")
    if model.mtp_layer is not None and args.mtp_weight == 0:
        parser.error("A dedicated MTP decoder requires positive MTP weight")
    user_config = vars(args).copy()  # for logging
    if not args.fim_spm_rate:
        user_config.pop("fim_spm_rate")
    if parallel_config is not None:
        user_config["parallel"] = parallel_config.contract()
    user_config["ffn_width_version"] = 2
    if args.native_ablation is None:
        user_config.pop("native_ablation")
    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat", name=args.run, config=user_config)

    # -----------------------------------------------------------------------------
    fp8_preflight_report = enable_fp8(model, device, args.fp8_recipe, print0) if args.fp8 else None

    validate_runtime_signature({
        **({"qsa_model_sha256": model_config_binding["model_config_sha256"]} if model.config.qsa_budget else {}),
        "compute_dtype": str(precision.dtype),
        "strict_fp32": precision.strict_fp32,
        "tf32_enabled": precision.tf32_enabled,
        "attention_backend": backend,
        "fa2_deterministic": bool(args.fa2_deterministic),
        "full_sequence_backend": args.full_sequence_backend,
        **({"dsa_backend": args.dsa_backend} if args.dsa_backend else {}),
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


    # -----------------------------------------------------------------------------
    # Compile the model

    orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
    for block in model.transformer.h:
        if hasattr(block.mlp, 'monitor'):
            block.mlp.monitor = True
    mtp_options = (dict(mtp_depth=args.mtp_depth, mtp_weight=args.mtp_weight,
                        mtp_bos=tokenizer.get_bos_token_id()) if args.mtp_depth else {})
    if args.router_bias_rate and args.router_balance:
        parser.error("--router-bias-rate requires zero --router-balance")
    if args.router_balance or args.router_z_loss:
        if not args.experts or any(not math.isfinite(w) or w < 0 for w in (args.router_balance, args.router_z_loss)):
            parser.error("Router penalties require experts and finite nonnegative weights")
        mtp_options.update(router_balance=args.router_balance, router_z_loss=args.router_z_loss)
    measure_loss_components = bool(mtp_options)
    if measure_loss_components:
        mtp_options["return_loss_components"] = True
    length_plan = compute_plan.length_plan
    layer_monitor = None
    if length_plan:
        if resuming and meta_data["loop_state"].get("length_state") != length_plan.state(meta_data["step"]):
            parser.error("Invalid sequence length schedule state")
        print0(f"Planned BASE input tokens by length: {length_plan.state(num_iterations)}")
    if args.gap_every:
        from nanochat.layer_monitor import LayerMonitor, loss_spike_context
        if args.gap_every < 0 or distributed or args.continual_config:
            parser.error("GAP sampling requires positive frequency and single-device BASE training")
        layer_monitor = LayerMonitor(orig_model, meta_data["loop_state"]["gap_history"] if resuming else None)
    remaining_microsteps = (num_iterations - (meta_data["step"] if resuming else 0)) * grad_accum_steps
    isolated_length_warmup = (length_plan is not None
                              and (not resuming or saved_user_config.get("graph_length_warmup") == "isolated-v1"))
    if isolated_length_warmup:
        user_config["graph_length_warmup"] = "isolated-v1"
    if strict_eager_model:
        if args.execution_mode == "compile" or args.compile_graph_model or args.compile_projection == "on" or args.compile_rmsnorm == "on":
            parser.error("Strict replay requires eager model execution. Disable model compilation options.")
        args.compile_projection = args.compile_rmsnorm = "off"
        # Apply to nested compiled functions as well as the training model wrapper.
        torch.compiler.set_stance("force_eager")
        print0("Strict replay: eager model execution")
    if args.compile_graph_model or args.execution_mode in ("eager", "compile"):
        # Full-model compile already covers these operators. Keep outer graph capture.
        for name in ("compile_projection", "compile_rmsnorm"):
            if getattr(args, name) == "on":
                parser.error(f"--{name.replace('_', '-')}=on duplicates --compile-graph-model")
            setattr(args, name, "off")
    try:
        gpu_report = runtime.configure(model, args, device, distributed, gpu_profile,
                                       remaining_microsteps=remaining_microsteps,
                                       isolated_length_warmup=isolated_length_warmup)
    except ValueError as error:
        parser.error(str(error))
    if args.attention == "dsa" and not model.config.dsa_index_pattern:
        # Shape policy for plain DSA. Length warmup can use shorter sequences.
        dsa = model.transformer.h[0].attn
        gpu_report["dsa_backend"] = args.dsa_backend
        gpu_report["full_sequence_backend"] = dsa.full_sequence_backend or "standard"
        gpu_report["dsa_full_at_max_len"] = (not hasattr(dsa, "indexed_training")
                                             and dsa.use_full_sequence(args.device_batch_size, args.max_seq_len))
    user_config["gpu_optimization"] = gpu_report
    print0(f"GPU optimization: {json.dumps(gpu_report, ensure_ascii=False)}")
    graph_reason = gpu_report["graph_blocker"]
    if parallel_config is not None and ops_config.get("monitor", {}).get("enabled"):
        parser.error("Training health sampling is not supported with --parallel-config")
    if activation_sampling(ops_config) and (not graph_reason or parallel_config is not None):
        parser.error("Activation sampling requires eager execution with --cuda-graph=off")
    if parallel_config is not None and not graph_reason:
        parser.error("parallel-config requires CUDA Graph to remain disabled")
    print0(f"CUDA Graph: {graph_reason or 'required forward/backward replay after 3 warmups'}")
    if not graph_reason and (layer_monitor or (length_plan and any(
            args.max_seq_len % length for _, length in length_plan.stages))):
        parser.error("GAP or non-divisor length warmup requires --cuda-graph=off")
    if args.expert_parallel and not graph_reason:
        parser.error("Expert parallelism requires --cuda-graph=off")
    if args.execution_mode == "eager":
        compile_model = False
    elif args.execution_mode == "compile":
        if strict_eager_model or layer_monitor or args.expert_parallel or activation_sampling(ops_config):
            parser.error("Compile Only requires a model without eager-only features or expert parallelism")
        compile_model = True
    elif cpu_execution is not None:
        if args.compile_graph_model:
            parser.error("--compile-graph-model requires CUDA")
        if cpu_execution.compile == "inductor":
            if strict_eager_model or parallel_config is not None or layer_monitor or args.expert_parallel or (
                    activation_sampling(ops_config)):
                parser.error("The selected BASE options require eager execution")
            compile_model = True
    elif args.compile_graph_model:
        if graph_reason:
            parser.error(f"--compile-graph-model requires an active CUDA Graph: {graph_reason}")
        # The explicit GraphedTrainStep owns capture and static buffers.
        compile_model = True
    elif (not strict_eager_model and parallel_config is None and not layer_monitor and graph_reason and not args.expert_parallel
          and not activation_sampling(ops_config)):
        compile_model = True
    if compile_model:
        # One full-model compilation entry; explicit CUDA Graph owns capture.
        model = compile_gpt(model, dynamic=False, options=COMPILE_OPTIONS)
    gpu_report["compile_mode"] = (
        "compile_graph" if compile_model and not graph_reason
        else "compile_only" if compile_model
        else "graph_only" if not graph_reason
        else "eager"
    )
    print0(f"Execution mode: {gpu_report['compile_mode']}")

    # -----------------------------------------------------------------------------
    # Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

    print0(f"Parameter counts:")
    for key, value in param_counts.items():
        print0(f"{key:24s}: {value:,}")
    num_params = param_counts['total']
    print0(f"Estimated FLOPs per token at maximum context: "
           f"{compute_plan.row_costs[args.max_seq_len] / args.max_seq_len:e} [{args.flops_estimate}]")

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
    # The Muon decay scaling is an empirical extrapolation of results for AdamW.
    planned_train_tokens = total_batch_size * num_iterations
    if resuming:
        weight_decay_scaled = saved_schedule["weight_decay_scaled"]
    elif args.matrix_optimizer == "adamw":
        weight_decay_scaled = args.adamw_matrix_weight_decay
    else:
        weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / planned_train_tokens)
    if args.matrix_optimizer == "muon" and weight_decay_scaled != args.weight_decay:
        print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

    # -----------------------------------------------------------------------------
    # The BASE optimizer keeps the embedding, head and scalar AdamW groups in either policy.
    block_fsdp = parallel_config is not None and parallel_config.fsdp
    if block_fsdp:
        from nanochat.distributed import fsdp as fsdp_runtime
        fsdp_runtime.shard_blocks(model)
        checkpoint_weights = fsdp_runtime.checkpoint_weights
    else:
        from nanochat.training_routes.parallel import checkpoint_weights
    optimizer = model.setup_optimizer(
        # AdamW hyperparameters
        unembedding_lr=args.unembedding_lr * batch_lr_scale,
        embedding_lr=args.embedding_lr * batch_lr_scale,
        scalar_lr=args.scalar_lr * batch_lr_scale,
        # Transformer matrix hyperparameters
        matrix_lr=args.matrix_lr * batch_lr_scale,
        gdn_qkv_split=args.gdn_qkv_split,
        muon_ns_steps=args.muon_ns_steps,
        weight_decay=weight_decay_scaled,
        matrix_optimizer=args.matrix_optimizer,
        adamw_matrix_lr=args.adamw_matrix_lr * batch_lr_scale,
        adamw_matrix_weight_decay=args.adamw_matrix_weight_decay,
    )

    train_model = model
    if parallel_config is not None:
        train_model, optimizer = parallel_runtime.prepare_optimizer(parallel_config, model, optimizer, device)
    ddp_reducer = train_model is not model
    if resuming:
        with measure_phase("optimizer_restore"), optimizer_restore_guard("Base", checkpoint_id=meta_data["checkpoint_id"]):
            optimizer_data = load_optimizer_checkpoint(
                meta_data["checkpoint_dir"], meta_data["step"], device, ddp_rank,
                expected_checkpoint_id=meta_data["checkpoint_id"], exact_resume=True,
            )
        with optimizer_restore_guard("Base"):
            if args.matrix_optimizer == "adamw":
                current, = (g for g in optimizer.param_groups if g.get("matrix") is True)
                saved, = (g for g in optimizer_data["param_groups"] if g.get("matrix") is True)
                if any(saved.get(key) != current[key] for key in ("initial_lr", "betas", "eps", "weight_decay")):
                    raise ValueError("BASE AdamW matrix coefficients do not match the frozen schedule")
            optimizer.load_state_dict(optimizer_data, require_initialized=meta_data["step"] > 0, synchronize=distributed)
            del optimizer_data
            if not all("initial_lr" in group for group in optimizer.param_groups):
                raise ValueError("Base resume optimizer is missing its initial learning rates")
    optimizer.set_gradient_policy(args.max_grad_norm)
    from nanochat.training_ops.precision_report import training_precision_report, validate_precision_report
    precision_report = training_precision_report(
        precision, orig_model, optimizer,
        fp8_recipe=args.fp8_recipe if args.fp8 else None,
        fp8_preflight=fp8_preflight_report,
    )
    if resuming:
        validate_precision_report(meta_data.get("precision_report"), precision_report)
    print0("BASE precision report: " + json.dumps(precision_report, sort_keys=True))
    diagnostic_optimizer = fsdp_runtime.LocalDiagnostics(orig_model, optimizer) if block_fsdp else optimizer
    watch_updates(diagnostic_optimizer)
    print0("Resolved BASE: " + json.dumps(dict(
        depth=orig_model.config.n_layer, context=args.max_seq_len, dsa_top_k=orig_model.config.dsa_top_k,
        embedding_precision=orig_model.config.embedding_precision,
        parameters=sorted({str(p.dtype) for p in orig_model.parameters()}),
        embedding=str(orig_model.transformer.wte.weight.dtype), lm_head=str(orig_model.lm_head.weight.dtype),
        compile_graph_model=args.compile_graph_model, max_grad_norm=args.max_grad_norm, watch_updates=True,
    )))
    matrix_decay_key = ("effective_adamw_decay" if args.matrix_optimizer == "adamw" else "effective_muon_decay")
    if resuming and matrix_decay_key not in saved_schedule:
        parser.error("Checkpoint is missing the matrix decay policy")
    peak_multiplier = max(1., args.final_lr_frac)
    try:
        from scripts.training_cli import validate_base_lr
        validate_base_lr(args, num_iterations, [group["initial_lr"] for group in optimizer.param_groups
                                                if any(p.requires_grad for p in group["params"])])
        if args.matrix_optimizer == "adamw":
            for group in optimizer.param_groups:
                if not safe_decay_product(group["initial_lr"] * peak_multiplier, group["weight_decay"]):
                    raise ValueError("Unsafe AdamW schedule: peak lr * weight_decay >= 1")
            effective_matrix_decay = weight_decay_scaled
        else:
            effective_matrix_decay = safe_matrix_decay(
                optimizer.param_groups, (saved_schedule or {}).get(matrix_decay_key, weight_decay_scaled),
                args.weight_decay * batch_lr_scale,
                peak_multiplier, resume=resuming,
            )
    except ValueError as error:
        parser.error(str(error))
    if effective_matrix_decay != weight_decay_scaled:
        print0(f"[BASE] Short-horizon matrix decay would risk reversing weights. "
               f"Using batch-only scaling: {weight_decay_scaled:.8g} -> {effective_matrix_decay:.8g}")
    if not resuming:
        for group in optimizer.param_groups:
            if is_matrix_group(group):
                group["weight_decay"] = effective_matrix_decay
    graph_step = None
    prior_graph_counts = {"replays": 0, "fallbacks": 0, "captures": 0}
    if not graph_reason:
        # A length plan can split even one microbatch into multiple backwards.
        single_backward = (grad_accum_steps == 1 and length_plan is None
                           and precision.dtype == torch.bfloat16 and not args.compile_graph_model)
        isolated_warmup = isolated_length_warmup or (resuming and 0 < remaining_microsteps <= 3)
        eager_warmups = 3
        if resuming and length_plan is None and not model.config.experts:
            # Recover the logical warmup progress, not process-local CUDA handles.
            # A checkpoint saved after capture must replay its next real batch.
            eager_warmups = max(0, 3 - args.resume_from_step * grad_accum_steps)
            isolated_warmup = False
            print0(f"CUDA Graph resume: {eager_warmups} real warmup microsteps remain before replay")
        elif isolated_warmup and resuming:
            print0("CUDA Graph: isolated resume warmup on the first batch, then replay")
        graph_step = GraphedTrainStep(model, mtp_options, single_backward=single_backward,
                                      preserve_none=True, isolated_warmup=isolated_warmup, eager_warmups=eager_warmups)
        print0(f"CUDA Graph single backward: {single_backward}")
    optimizer_group_initial_lrs = [group["initial_lr"] for group in optimizer.param_groups]
    optimizer_lr_policy = {"version": 2, "smear_scalar_lr_ratio": 0.4}
    if resuming and meta_data.get("optimizer_lr_policy") != optimizer_lr_policy:
        parser.error("Unsupported BASE optimizer learning rate policy")
    print0("[BASE] Initial LR by optimizer group: " + ", ".join(
        f"{index}/{group['kind']}={group['initial_lr']:.8g}"
        for index, group in enumerate(optimizer.param_groups)
    ))

    # -----------------------------------------------------------------------------
    # Initialize the DataLoaders for train/val
    dataloader_resume_state_dict = None
    if resuming:
        if meta_data["total_batch_size"] != total_batch_size:
            raise ValueError("Cannot restore the training data order with a different total_batch_size.")
        dataloader_resume_state_dict = saved_shuffle_states[ddp_rank]
    evaluation_only = resuming and args.resume_from_step == base_terminal_step(meta_data)
    with measure_phase("data_init"):
        use_prefetch = not evaluation_only and (
            args.prefetch if args.prefetch is not None else device_type == "cuda" and prefetch.SUPPORTED
        )
        if use_prefetch:
            if not prefetch.SUPPORTED:
                parser.error("--prefetch requires Linux memfd and eventfd support")
            local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", ddp_world_size))
            total_ram, available_ram = prefetch.memory_limits()
            capacity = prefetch.ring_capacity(total_ram, local_ranks)
            print0(f"CPU prefetch: RAM limit {total_ram / 2**30:.2f} GiB, "
                   f"available {available_ram / 2**30:.2f} GiB, safety cap {capacity / 2**30:.2f} GiB/rank, "
                   f"pause at {prefetch.DEFAULT_BATCHES} batches, resume at "
                   f"{prefetch.low_watermark(prefetch.DEFAULT_BATCHES)}")

        def make_train_loader(resume_state, start_step):
            factory = tokenizing_distributed_data_loader_with_state_bos_bestfit
            if use_prefetch:
                # Include the unconsumed batch used to anchor the final checkpoint.
                remaining = (None if finite_epoch_limit is not None else
                             (num_iterations - start_step) * grad_accum_steps + 1)
                factory = partial(prefetch.prefetch, batches=remaining, capacity=capacity)
            return factory(tokenizer, args.device_batch_size, args.max_seq_len,
                           **train_loader_options(resume_state, device))

        train_loader = None if evaluation_only else make_train_loader(
            dataloader_resume_state_dict, max(0, args.resume_from_step),
        )
        if use_prefetch:
            # On an uncaught CUDA error, reap the worker before Python tears down imports.
            # Retry can replace the loader, so close the current instance at exit.
            import atexit
            def close_active_loader():
                train_loader.close()
            atexit.register(close_active_loader)
        def next_train_batch():
            with (torch.profiler.record_function("nanochat.data.next_batch")
                  if args.train_profile_dir else nullcontext()):
                batch = next(train_loader)
            return batch if args.independent_documents else (*batch, None)

        if evaluation_only:
            dataloader_state_dict = dataloader_resume_state_dict
        else:
            initialization_error = None
            try:
                x, y, dataloader_state_dict, document_ids = next_train_batch()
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
        reject_cross_split_duplicates=args.reject_cross_split_duplicates,
        isolation_snapshot=isolation_snapshot,
    )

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
            "reset_document_positions": False,
        }
        audit_fingerprint = hashlib.sha256(
            json.dumps(audit_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        audit_error = None
        audit_tokens = 0
        try:
            # Metadata is the commit marker. A later boundary makes in-place replay
            # unsafe even if labels.json has not been updated yet.
            if resuming:
                for path in Path(checkpoint_dir).glob("meta_*.json"):
                    step_label = path.stem.removeprefix("meta_")
                    if step_label.isdecimal() and int(step_label) > args.resume_from_step:
                        raise ValueError(f"Cannot rewind exposure audit past newer checkpoint {path.name}")
            exposure_audit = ExposureAudit(
                rank_database_path(args.exposure_audit_dir, ddp_rank), rank=ddp_rank,
                run_fingerprint=audit_fingerprint,
                resume_step=args.resume_from_step if resuming else None,
            )
            if resuming:
                audit_tokens = exposure_audit.summary()["supervised_tokens"]
        except Exception as error:
            audit_error = f"rank {ddp_rank}: {type(error).__name__}: {error}"
        audit_reports = [(audit_error, audit_tokens)] * ddp_world_size
        if distributed:
            dist.all_gather_object(audit_reports, (audit_error, audit_tokens))
        audit_errors = [error for error, _ in audit_reports if error]
        if audit_errors:
            if exposure_audit is not None:
                exposure_audit.close()
            raise RuntimeError(f"Exposure audit initialization failed: {audit_errors}")
        if resuming:
            expected_supervised = meta_data["loop_state"].get("cumulative_data_metrics", {}).get(
                "supervised_tokens", 0 if args.resume_from_step == 0 else None,
            )
            if expected_supervised != sum(tokens for _, tokens in audit_reports):
                exposure_audit.close()
                raise ValueError("Exposure audit rows do not match the resumed checkpoint's successful updates.")

    # -----------------------------------------------------------------------------
    # Calculate the number of iterations we will train for and set up the various schedulers

    # The horizon was resolved from model shapes before allocating fresh weights.
    print0(f"{horizon_label}: {num_iterations:,}")
    total_tokens = planned_train_tokens
    print0(f"Total number of training tokens: {total_tokens:,}")
    print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
    planned_flops = compute_plan.total_cost(num_iterations)
    print0(f"Total training FLOPs estimate: {planned_flops:e} [{args.flops_estimate}]")
    train_characters = train_split.get("characters")
    train_documents = train_split.get("documents")
    training_budget = {
        "parameter_count": num_params,
        "active_matmul_parameters": orig_model.num_matmul_params(),
        "vocab_size": vocab_size,
        "context_length": args.max_seq_len,
        "per_rank_microbatch": args.device_batch_size,
        "world_size": ddp_world_size,
        "global_batch_tokens": total_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "planned_updates": num_iterations,
        "planned_input_tokens": total_tokens,
        "flops_estimate": args.flops_estimate,
        "planned_flops": planned_flops,
        "flops_attention_layout": "full_rows",
        "optimizer_group_peak_lrs": optimizer_group_initial_lrs,
        "matrix_weight_decay": effective_matrix_decay,
        "train_documents": train_documents,
        "train_characters": train_characters,
        "compute_dtype": precision.dtype_name,
        "attention_backend": backend,
    }
    if expert_group is not None:
        training_budget["local_parameter_count"] = sum(p.numel() for p in orig_model.parameters())
        training_budget["local_routed_experts_per_layer"] = orig_model.config.experts // expert_group.size
    if orig_model.config.experts:
        from nanochat.training_routes.experts import expert_widths
        training_budget.update(expert_widths(orig_model))
    print0("[BASE] Training budget " + json.dumps(training_budget, sort_keys=True))
    if train_characters and total_tokens > 4 * train_characters + train_documents:
        print0("[BASE] Planned input positions exceed the Train corpus's UTF-8 byte upper bound plus one BOS per document. "
               "Inspect committed target coverage for repetition and possible overfitting.")

    # Learning rate schedule (linear warmup, constant, linear warmdown)
    from nanochat.training_routes.lr_schedule import optimizer_lr_multiplier

    # Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
    def get_muon_momentum(it):
        return base_muon_momentum(it, num_iterations, args.warmdown_ratio)

    def get_weight_decay(it):
        return effective_matrix_decay * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

    # -----------------------------------------------------------------------------
    # Training loop

    # Loop state (variables updated by the training loop)
    validation_protocol = BASE_VALIDATION_PROTOCOL
    if resuming and meta_data.get("validation_protocol") != validation_protocol:
        parser.error("Unsupported BASE validation protocol")
    validation_details = meta_data.get("validation_details") if resuming else None
    initial_validation = (validation_details or {}).get("initial_validation")
    if not resuming:
        step = 0
        val_bpb = None # will be set if eval_every > 0
        min_val_bpb = None
        smooth_train_loss = 0 # EMA of training loss
        total_training_time = 0 # cumulative steady-state time across launches
        cumulative_data_metrics = {}
        source_supervised_tokens = {}
        domain_supervised_tokens = {}
    else:
        step = meta_data["step"]
        loop_state = meta_data["loop_state"]
        val_bpb = meta_data["val_bpb"]
        min_val_bpb = loop_state["min_val_bpb"]
        smooth_train_loss = loop_state["smooth_train_loss"]
        total_training_time = loop_state["total_training_time"]
        cumulative_data_metrics = loop_state.get("cumulative_data_metrics", {})
        source_supervised_tokens = loop_state.get("source_supervised_tokens", {})
        domain_supervised_tokens = loop_state.get("domain_supervised_tokens", {})

    # Gradient accumulation was validated before optimizer and data initialization.
    print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
    context_bins = tuple(f"context_bin_{i}" for i in range(32)) if monitor_context else ()
    DATA_METRIC_NAMES = (
        *context_bins, "document_body_tokens", "long_body_tokens", "overlap_tokens",
        "omitted_history_tokens", "targets_with_omitted_history", "omitted_history_token_target_pairs",
        "source_body_tokens_accepted", "body_input_tokens", "packed_segment_bos_tokens",
        "short_fragments", "long_cropped_tokens", "pending_tail_tokens", "fetch_ns",
        "long_chunks", "short_chunks", "continuation_chunks", "pending_tail_delta",
        "packed_adjacent_pairs", "packed_same_group_pairs",
        "documents_read", "documents_accepted", "documents_packed", "documents_cropped",
        "cropped_tokens", "input_tokens", "supervised_tokens", "boundary_targets_masked",
        "input_bos_tokens", "target_bos_tokens", "padding_tokens", "rejected_rows_during_batch",
    )

    from nanochat.training_routes.continual import create as create_continual
    continual = create_continual(args.continual_config, orig_model, tokenizer, "base", resume=meta_data if resuming else None)
    if continual is not None:
        replay_error = None
        try:
            verify_continual_snapshot(continual.contract, args.continual_config, isolation_snapshot)
        except Exception as error:
            replay_error = f"{type(error).__name__}: {error}"
        raise_if_distributed_loader_error(replay_error, "BASE continual data initialization failed")
    first_step = step
    previous_update_seconds = loop_state.get("cumulative_update_seconds") if resuming and step else 0.0
    modeled_training_flops = (loop_state.get("modeled_training_flops") if resuming else None)
    if modeled_training_flops is None:
        modeled_training_flops = compute_plan.total_cost(step)
    launch_valid_targets = 0
    launch_input_positions = 0
    resume_quality_work = bool(
        resuming
        and meta_data.get("optimization_run", {}).get("status") in (
            "signal_stopped", "budget_stopped", "evaluation_pending", "evaluation_failed",
        )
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
                    "fixture": ops_config.get("experiment", {}).get("fixture", False),
                    **({"parallel": parallel_config.contract()} if parallel_config is not None else {}),
                    "model_seed": args.model_seed,
                    "matrix_optimizer": args.matrix_optimizer,
                    "model_config": model_config_kwargs, "model_parameters": num_params,
                    "experiment_name": ops_config.get("experiment", {}).get("id") or args.run,
                    "device_type": device_type, "world_size": ddp_world_size,
                    "device_batch_size": args.device_batch_size,
                    "total_batch_size": total_batch_size, "max_seq_len": args.max_seq_len,
                    "compute_dtype": str(precision.dtype), "fp8": bool(args.fp8),
                    "fp8_recipe": args.fp8_recipe, "attention_backend": backend,
                    "attention_preflight": attention_report,
                    "num_iterations": num_iterations, "train_context_len": model.config.sequence_len,
                    "flops_estimate": args.flops_estimate, "planned_flops": planned_flops,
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
                                 source_checkpoint=meta_data.get("checkpoint_id"),
                                 run_identity_verified=selected_run is not None)
            run_identity_status[0] = ({"run_id": run_recorder.run_id,
                                       "attempt_id": run_recorder.attempt_id}, None)
            record_lock_owner(checkpoint_dir, run_identity_status[0][0])
        except Exception as error:
            run_identity_status[0] = (None, f"{type(error).__name__}: {error}")
    if distributed:
        dist.broadcast_object_list(run_identity_status, src=0)
    run_identity, run_identity_error = run_identity_status[0]
    if run_identity_error:
        raise RuntimeError(f"Cannot initialize Base run record: {run_identity_error}")


    def log_run_event(event, *, step, **fields):
        record_run_event(run_recorder, event, "Base run record write failed",
                         step=step, master_process=master_process, ddp=distributed, **fields)


    if parallel_config is not None:
        current_memory = parallel_runtime.snapshot(device)
        log_run_event("parallel_admission", step=step, contract=parallel_config.contract(),
                      preflight=parallel_memory, ranks=current_memory,
                      restart_count=int(os.getenv("TORCHELASTIC_RESTART_COUNT", 0)))
        if device.type == "cuda" and min(rank["free_bytes"] for rank in current_memory) < parallel_config.reserve_mib << 20:
            raise MemoryError("parallel workers have insufficient device reserve after initialization or restore")


    def gather_checkpoint_rng():
        """Collect the current boundary, including any replayed quality work."""
        local = capture_base_rng(device, ddp_rank)
        if not distributed:
            return [local]
        states = [None] * ddp_world_size if master_process else None
        dist.gather_object(local, states, dst=0)
        return states


    def budget_snapshot(status):
        if budget_guard is None:
            return None
        snapshot = budget_guard.snapshot(completed_steps=step, budget_stopped=status == "budget_stopped")
        snapshot["schedule_complete"] = status == "complete"
        return snapshot


    def _persist_budget_ledger_master(status):
        snapshot = budget_snapshot(status)
        if snapshot is None:
            return
        ledger_path = Path(checkpoint_dir) / "budget_ledger.json"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        staged_path = ledger_path.with_suffix(".json.tmp")
        staged_path.write_text(json.dumps({
            **snapshot,
            "status": status,
            "final_evaluation_complete": status == "complete" and final_evaluation_complete,
            "eligible_for_full_schedule_ranking": status == "complete" and final_evaluation_complete,
        }, indent=2) + "\n", encoding="utf-8")
        os.replace(staged_path, ledger_path)


    def persist_budget_ledger(status):
        if budget_guard is None:
            return
        error_status = [None]
        if master_process:
            try:
                _persist_budget_ledger_master(status)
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
    profile_started = False
    profile_closed = False
    report_timings(step, {**phase_seconds, "startup_wall": time.monotonic() - process_started,
                          "model_and_checkpoint": phase_seconds.get("checkpoint_load", 0.0)
                          + phase_seconds.get("model_init", 0.0)})

    # Seed process-local generators independently of the loader's own shuffle stream.
    # Restore only after initialization, immediately before entering the update loop.
    random.seed(args.model_seed + ddp_rank)
    np.random.seed((args.model_seed + ddp_rank) % 2**32)
    if resuming:
        saved_rng_states = loop_state["torch_rng_states"]
        if len(saved_rng_states) != ddp_world_size:
            raise ValueError("Checkpoint RNG rank count differs from the current world size.")
        with optimizer_restore_guard("Base RNG"):
            restore_base_rng(saved_rng_states[ddp_rank], device, ddp_rank)

    # Grid workers can yield after a fixed number of complete optimizer updates.
    grid_chunk = int(os.getenv("NANOCHAT_GRID_CHUNK", "0")) if os.getenv("NANOCHAT_TRIAL_RESULT") else 0
    measure_cuda = device_type == "cuda" and os.getenv("NANOCHAT_MEASURE_CUDA") == "1"
    audit_tensors = measure_cuda and os.getenv("NANOCHAT_AUDIT_TENSORS") == "1"
    if audit_tensors:
        from scripts.ampere_verify import tensor_digest
        if block_fsdp:
            digest_full_tensors = tensor_digest
            tensor_digest = lambda values: digest_full_tensors(fsdp_runtime.full_tensors(values))
        log_run_event("weight_snapshot", step=step, weights_sha256=tensor_digest(orig_model.parameters()))
    if measure_cuda:
        event_start, event_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        fetch_index = DATA_METRIC_NAMES.index("fetch_ns")
    controls = Controls(ops_config, "base", base_dir, ddp_rank, ddp_world_size, device,
                        process_started, meta_data if resuming else None,
                        model=orig_model, optimizer=optimizer, step=step, checkpoint_dir=checkpoint_dir)
    health = controls.health
    checkpoint_id = meta_data["checkpoint_id"] if resuming else None
    terminal_progress = meta_data.get("terminal_evaluation", {}) if resuming else {}
    terminal_results = terminal_progress.get("results", {})
    if resume_quality_work and "torch_rng_states" in terminal_progress:
        restore_base_rng(terminal_progress["torch_rng_states"][ddp_rank], device, ddp_rank)


    @contextmanager
    def checkpoint_quality_stage(name, *, terminal):
        """Commit each successful terminal task and propagate failure on every rank."""
        result = {}
        if not terminal:
            yield result
            return
        error = None
        try:
            yield result
        except Exception as exc:
            error = exc
        message = f"{type(error).__name__}: {error}" if error else None
        messages = [message]
        if distributed:
            messages = [None] * ddp_world_size
            dist.all_gather_object(messages, message)
        for rank, message in enumerate(messages):
            if message is not None:
                detail = f"rank {rank}: {message}"
                record_base_evaluation(checkpoint_dir, step, checkpoint_id=checkpoint_id, stage=name, error=detail)
                log_run_event("evaluation_failed", step=step, stage=name, error=detail)
                persist_budget_ledger("evaluation_failed")
                raise RuntimeError(f"Base final {name} failed at step {step} ({detail}). Resume this checkpoint.") from error
        record_base_evaluation(
            checkpoint_dir, step, checkpoint_id=checkpoint_id, stage=name,
            result=result, rng_states=gather_checkpoint_rng(),
        )


    def save_training_boundary(run_status, best_validation_metric=None):
        nonlocal last_checkpoint_saved_step, last_checkpoint_saved_at
        # Cache counters describe this process only and are not replay state.
        replay_state = dataloader_state_dict.copy()
        replay_state.pop("row_group_cache_stats", None)
        # x and y are already prefetched. Each rank saves the state that replays its current batch.
        if ddp_world_size > 1:
            dataloader_states = [None] * ddp_world_size if master_process else None
            dist.gather_object(replay_state, dataloader_states, dst=0)
        else:
            dataloader_states = [replay_state]
        torch_rng_states = gather_checkpoint_rng()
        persist_budget_ledger(run_status)
        ops_save_started = time.monotonic() if controls.timed else None
        if args.train_profile_dir:
            synchronize()
            checkpoint_save_started = time.perf_counter()
        if parallel_config is not None:
            log_run_event("parallel_memory", step=step, ranks=parallel_runtime.snapshot(device))
        checkpoint_id = save_checkpoint(
            checkpoint_dir,
            step,
            checkpoint_weights(orig_model), # model parameters
            optimizer.state_dict(), # optimizer state
            { # metadata saved as json
                **controls.metadata(),
                **(continual.metadata() if continual else {}),
                **({"parallel": parallel_config.contract(), "parallel_run_id": os.getenv("TORCHELASTIC_RUN_ID")}
                   if parallel_config is not None else {}),
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "training_data_identity": training_data_identity,
                "validation_data_fingerprint": validation_data_fingerprint,
                "validation_protocol": validation_protocol,
                "validation_details": validation_details,
                "best_validation_metric": best_validation_metric,
                "campaign_dataset_sha256": os.environ.get("NANOCHAT_DATASET_SHA256"),
                **model_config_binding,
                "precision_policy": precision.as_dict(),
                "precision_report": training_precision_report(
                    precision, orig_model, optimizer,
                    fp8_recipe=args.fp8_recipe if args.fp8 else None,
                    fp8_preflight=fp8_preflight_report),
                "hardware_peaks": gpu_peaks,
                "model_init_seed": args.model_seed,
                "training_budget": training_budget,
                "base_lr_scale": batch_lr_scale,
                "optimizer_group_initial_lrs": optimizer_group_initial_lrs,
                "optimizer_lr_policy": optimizer_lr_policy,
                "context_policy": {
                    "train_context_len": model.config.sequence_len,
                    "validated_context_len": None,
                },
                "training_schedule": {
                    **({"strict_replay": True} if strict_replay else {}),
                    **({"strict_eager_model": True} if strict_eager_model else {}),
                    "num_iterations": num_iterations,
                    "flops_estimate": args.flops_estimate,
                    "planned_flops": planned_flops,
                    **({"finite_epoch_limit": finite_epoch_limit} if finite_epoch_limit is not None else {}),
                    "total_batch_size": total_batch_size,
                    "grad_accum_steps": grad_accum_steps,
                    "warmup_steps": args.warmup_steps,
                    "warmdown_ratio": args.warmdown_ratio,
                    "final_lr_frac": args.final_lr_frac,
                    "lr_policy": "nanochat-linear-v1",
                    "lr_update_endpoint": True,
                    "weight_decay_scaled": weight_decay_scaled,
                    "matrix_optimizer": args.matrix_optimizer,
                    "muon_momentum_schedule": muon_schedule if args.matrix_optimizer == "muon" else None,
                    **({"adamw_matrix_policy": ADAMW_MATRIX_POLICY} if args.matrix_optimizer == "adamw" else {}),
                    matrix_decay_key: effective_matrix_decay,
                    "model_seed": args.model_seed,
                    "data_shuffle_seed": args.data_shuffle_seed,
                },
                "optimization_run": {
                    "status": run_status,
                    "eligible_for_full_schedule_ranking": run_status == "complete" and final_evaluation_complete,
                    "final_evaluation_complete": final_evaluation_complete,
                    "updates_complete": last_step,
                    "terminal_work_complete": False,
                    "budget": (
                        budget_snapshot(run_status)
                        if budget_guard is not None else None
                    ),
                },
                "user_config": user_config, # inputs to the training script
                **({"cpu_execution": cpu_execution.contract()} if cpu_execution is not None else {}),
                "run_identity": run_identity,
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "training_policy": {
                    "compute_dtype": str(precision.dtype),
                    "precision": precision.as_dict(),
                    "fp8_preflight": fp8_preflight_report,
                    "attention_backend": backend,
                    "fa2_deterministic": bool(args.fa2_deterministic),
                    "full_sequence_backend": args.full_sequence_backend,
                    **({"dsa_backend": args.dsa_backend} if args.dsa_backend else {}),
                    "attention_preflight": attention_report,
                    "max_grad_norm": args.max_grad_norm,
                    "independent_documents": args.independent_documents,
                    "reset_document_positions": False,
                    "target_weighting": "global_valid_token",
                    "exposure_audit": bool(exposure_audit),
                    **({"expert_initialization": "global-id-v1"} if expert_group is not None else {}),
                },
                "dataloader": {
                    "states": dataloader_states,
                },
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    **({"length_state": length_plan.state(step)} if length_plan else {}),
                    **({"gap_history": layer_monitor.history} if layer_monitor else {}),
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                    "cumulative_update_seconds": (None if previous_update_seconds is None else
                                                  previous_update_seconds + training_window.all_seconds),
                    "modeled_training_flops": modeled_training_flops,
                    "cumulative_data_metrics": cumulative_data_metrics,
                    "source_supervised_tokens": source_supervised_tokens,
                    "domain_supervised_tokens": domain_supervised_tokens,
                    "rng_version": 2,
                    "torch_rng_states": torch_rng_states,
                },
            },
            rank=ddp_rank,
            tokenizer=tokenizer,
            tokenizer_verified=tokenizer_verified,
        )
        publish_checkpoint_labels(checkpoint_dir, step, best_metric=best_validation_metric)
        if args.train_profile_dir:
            synchronize()
            report_timings(step, {"checkpoint_save": time.perf_counter() - checkpoint_save_started})
        last_checkpoint_saved_step = step
        controls.timing("checkpoint", ops_save_started)
        last_checkpoint_saved_at = time.monotonic()
        log_run_event("checkpoint", step=step, checkpoint_dir=checkpoint_dir,
                      status=run_status)
        persist_budget_ledger(run_status)

        return checkpoint_id


    while True:
        last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
        signal_stopped, budget_stopped = stop_flags(
            stop_signals.requested, master_process and budget_guard is not None
            and not budget_guard.can_start_step(0.0 if last_step else max_observed_step_seconds),
            device=device, distributed=distributed,
        )
        epoch_complete = args.finalize_at_epoch_cap and controls.reason == "max_epoch" and step > 0
        last_step = last_step or epoch_complete or evaluation_only
        budget_stopped = budget_stopped or (controls.reason is not None and not epoch_complete)
        signal_stopped = signal_stopped or bool(health and health.stop_requested)
        grid_pause = bool(grid_chunk and not last_step and step - first_step >= grid_chunk)
        save_now = step != last_checkpoint_saved_step and not (signal_stopped and step == first_step) and (
            last_step or grid_pause or budget_stopped or signal_stopped
            or (step > 0 and args.save_every > 0 and step % args.save_every == 0)
            or (step > 0 and args.save_every_seconds > 0 and checkpoint_timer_due_on_primary(
                time.monotonic() - last_checkpoint_saved_at, args.save_every_seconds,
                device=device, distributed=distributed,
            ))
        )
        run_status = "signal_stopped" if signal_stopped else (
            "budget_stopped" if budget_stopped else ("complete" if last_step else "in_progress")
        )
        # A terminal checkpoint is recoverable regardless of quality work. An
        # interrupted intermediate checkpoint may also need its scheduled evaluation.
        replay_quality = (resume_quality_work and step == first_step) or (save_now and last_step) or epoch_complete
        already_evaluated = resuming and step == first_step and not replay_quality
        eval_now = (args.eval_every > 0 and not (budget_stopped or signal_stopped or already_evaluated)
                    and (last_step or (not args.eval_final_only and step % args.eval_every == 0)))
        val_improved = False
        flops_so_far = modeled_training_flops

        # Reduce timings at reporting and checkpoint boundaries, outside the training step.
        if step == first_timing_report or step % 100 == 0 or eval_now or save_now or last_step or signal_stopped or budget_stopped:
            previous_steady_inputs = training_window.input_tokens
            window_steps, window_seconds = training_window.summarize(max_across_ranks)
            if window_steps:
                total_training_time += window_seconds
                steady_steps += window_steps
                steady_seconds += window_seconds
                throughput = (training_window.input_tokens - previous_steady_inputs) / window_seconds
                stats = training_snapshot(training_window, device, max_across_ranks, time.monotonic() - process_started)
                log_run_event("steady_training", step=step, metrics=stats, warmup_steps=args.timing_warmup_steps)
                print0(f"Step {step:05d} | Steady-state throughput: {throughput:,.0f} tok/s | steps: {window_steps}")
                wandb_run.log({
                    "step": step,
                    "train/steady_tok_per_sec": throughput,
                    "train/steady_window_steps": window_steps,
                    **stats,
                })

        if save_now and last_step:
            checkpoint_id = save_training_boundary(
                run_status if signal_stopped or budget_stopped else "evaluation_pending",
            )
        elif epoch_complete and not (signal_stopped or budget_stopped):
            mark_base_epoch_completion(checkpoint_dir, step, checkpoint_id,
                                       controls.metadata(mark_save=False)["budget_state"],
                                       rank=ddp_rank, distributed=distributed)

        # once in a while: evaluate the val bpb (all ranks participate)
        if eval_now and last_step and "validation" in terminal_results:
            validation_details = terminal_results["validation"]
            val_bpb = validation_details["bpb"]
            val_improved = min_val_bpb is None or val_bpb < min_val_bpb
            if val_improved:
                min_val_bpb = val_bpb
            if health:
                health.validation(step, validation_details, final=True)
                if health.stop_requested:
                    signal_stopped, run_status = True, "signal_stopped"
            final_evaluation_complete = True
        elif eval_now:
            with checkpoint_quality_stage("validation", terminal=last_step) as quality_result:
                ops_eval_started = time.monotonic() if controls.timed else None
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
                                return_details=True,
                                expert_parallel=args.expert_parallel,
                                context_bos_id=tokenizer.get_bos_token_id() if monitor_context or layer_monitor else None,
                            )
                        val_bpb = validation_details["bpb"]
                        if not math.isfinite(val_bpb) or validation_details["scored_bytes"] <= 0:
                            raise ValueError("Base validation must score at least one byte and return finite BPB")
                        if step == 0:
                            initial_validation = dict(bpb=val_bpb, scored_bytes=validation_details["scored_bytes"],
                                                      fingerprint=validation_data_fingerprint)
                        if initial_validation is not None:
                            validation_details["initial_validation"] = initial_validation
                    finally:
                        val_loader.close()
                        model.train()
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
                controls.timing("validation", ops_eval_started)
                if health:
                    log_run_event("health_validation", step=step, **health.validation(step, validation_details, final=last_step))
                    if health.stop_requested:
                        signal_stopped, run_status = True, "signal_stopped"
                        save_now = step != last_checkpoint_saved_step
                if min_val_bpb is None or val_bpb < min_val_bpb:
                    min_val_bpb = val_bpb
                    val_improved = True
                if monitor_context:
                    log_run_event("context_validation", step=step, bpb=val_bpb,
                                  prefix_loss=validation_details["prefix_loss"])
                wandb_run.log({
                    "step": step,
                    "total_training_flops": flops_so_far,
                    "total_training_time": total_training_time,
                    "val/bpb": val_bpb,
                    **{f"val/prefix_{lo}_{key}": v
                       for lo, values in validation_details.get("prefix_loss", {}).items()
                       for key, v in values.items()},
                })
                if last_step:
                    final_evaluation_complete = True

                quality_result.update(validation_details)

        # once in a while: estimate the CORE metric (all ranks participate)
        # use the original uncompiled model because the inputs keep changing shape
        # disable FP8 for evaluation to use BF16 for more consistent/accurate results
        results = terminal_results.get("core", {}) if last_step else {}
        if not (last_step and "core" in terminal_results) and args.core_metric_every > 0 and not budget_stopped and not signal_stopped and not already_evaluated and (last_step or (step > 0 and step % args.core_metric_every == 0)):
            with checkpoint_quality_stage("core", terminal=last_step) as quality_result:
                model.eval()
                with disable_fp8(orig_model):
                    results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
                if not math.isfinite(results["core_metric"]):
                    raise ValueError("CORE returned a nonfinite score")
                print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
                wandb_run.log({
                    "step": step,
                    "total_training_flops": flops_so_far,
                    "core_metric": results["core_metric"],
                    "centered_results": results["centered_results"],
                })
                model.train()

                quality_result.update(results)

        # once in a while: sample from the model (only on master process)
        # use the original uncompiled model because the inputs keep changing shape
        if not (last_step and "preview" in terminal_results) and args.sample_every > 0 and not budget_stopped and not signal_stopped and not already_evaluated and (last_step or (step > 0 and step % args.sample_every == 0)):
            with checkpoint_quality_stage("preview", terminal=last_step) as quality_result:
                if master_process:
                    preview_started = time.monotonic()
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
                    engine = Engine(orig_model, tokenizer, sample_policy, qsa_paged_cache=sample_paged_cache)
                    generated = 0
                    for prompt in prompts:
                        tokens = tokenizer(prompt, prepend=tokenizer.get_bos_token_id())
                        options = preview_kwargs(sample_settings, sample_policy, len(tokens))
                        if options is None:
                            print0("Skipping preview: prompt fills the sample context")
                            continue
                        with disable_fp8(orig_model):
                            sample, _ = engine.generate_batch(tokens, **options)
                        generated += 1
                        print0(tokenizer.decode(sample[0]))
                    quality_result.update(generated=generated, skipped=len(prompts) - generated,
                                          generation_seconds=time.monotonic() - preview_started)
                    model.train()

        if last_step and not signal_stopped and not budget_stopped:
            signal_stopped, budget_stopped = stop_flags(
                stop_signals.requested,
                master_process and budget_guard is not None and not budget_guard.can_start_step(0.0),
                device=device, distributed=distributed,
            )
            if signal_stopped or budget_stopped:
                run_status = "signal_stopped" if signal_stopped else "budget_stopped"
                final_evaluation_complete = False

        # An eligible new best must be retained at the exact evaluated weights.
        if val_improved and step != last_checkpoint_saved_step:
            save_now = True
        best_validation_metric = {
            "name": "val_bpb", "value": val_bpb, "direction": "min",
            "protocol": {
                "validation_protocol": validation_protocol,
                "validation_data_fingerprint": validation_data_fingerprint,
                "eval_steps": args.eval_tokens // world_tokens_per_fwdbwd,
                "reset_document_positions": False,
                "tokenizer_sha256": tokenizer_sha256(tokenizer),
            },
        } if val_improved else None
        if last_step and already_evaluated:
            best_validation_metric = meta_data.get("best_validation_metric")
        if save_now and not last_step:
            checkpoint_id = save_training_boundary(run_status, best_validation_metric)
        # A stop can precede scheduled quality work at any boundary. Commit the
        # metric, monitoring decisions (including LR reductions) and RNG together.
        if (last_step or replay_quality) and not budget_stopped and not signal_stopped:
            if replay_quality:
                final_rng_states = gather_checkpoint_rng()
                finalize_base_checkpoint(
                    checkpoint_dir, step, checkpoint_id=checkpoint_id,
                    evaluation={
                        "val_bpb": val_bpb,
                        "validation_data_fingerprint": validation_data_fingerprint,
                        "validation_protocol": validation_protocol,
                        "validation_details": validation_details,
                    },
                    loop_updates={"min_val_bpb": min_val_bpb, "torch_rng_states": final_rng_states},
                    monitor_state=health.state_dict() if health else None,
                    final_evaluation_complete=final_evaluation_complete,
                    budget=budget_snapshot(run_status) if budget_guard is not None else None,
                    finalized_by=run_identity, terminal=last_step,
                    best_validation_metric=best_validation_metric,
                )
            publish_checkpoint_labels(
                checkpoint_dir, step, best_metric=best_validation_metric,
                final=last_step and final_evaluation_complete and training_data_identity["isolation"]["passed"],
            )
            if replay_quality:
                log_run_event("checkpoint_finalized" if last_step else "checkpoint_quality_completed",
                              step=step, checkpoint_dir=checkpoint_dir)
                persist_budget_ledger(run_status)

        # termination conditions (TODO: possibly also add loss explosions etc.)
        if last_step or grid_pause or budget_stopped or signal_stopped:
            if train_loader is not None:
                train_loader.close()
            if use_prefetch:
                atexit.unregister(close_active_loader)
            break

        # Evaluation and periodic checkpointing can consume the reserve. Recheck
        # after those operations before starting any new accumulation window.
        if any(stop_flags(
            stop_signals.requested, master_process and budget_guard is not None
            and not budget_guard.can_start_step(max_observed_step_seconds),
            device=device, distributed=distributed,
        )):
            continue

        # -------------------------------------------------------------------------
        update_flops = compute_plan.update_cost(step)
        update_flops_rate = update_flops / total_batch_size
        update_input_positions = total_batch_size
        reserved_samples = total_batch_size + ddp_world_size * grad_accum_steps * args.device_batch_size
        reserved_targets = None
        window_microsteps = grad_accum_steps
        staged_batches = None
        rank_terminal_batch = None
        packed_epoch = None
        if packed_epoch_budget:
            # A batch can contain buffered documents from earlier epochs. Inspect
            # every microbatch before the first forward or optimizer mutation.
            staged_batches = []
            batch = x, y, dataloader_state_dict, document_ids
            staging_error = None
            try:
                for micro_step in range(grad_accum_steps):
                    batch_x, batch_y, batch_state, batch_docs = batch
                    if finite_epoch_limit is not None and batch_state.get("finite_eof"):
                        rank_terminal_batch = batch
                        break
                    staged_batches.append((batch_x.clone(), batch_y.clone(), batch_state,
                                           None if batch_docs is None else batch_docs.clone()))
                    if micro_step + 1 < grad_accum_steps:
                        batch = next_train_batch()
                packed_epoch = max((ref["ref"][0] for _, _, state, _ in staged_batches
                                    for ref in state["packed_refs"]), default=0)
                if finite_epoch_limit is None and not packed_epoch:
                    raise ValueError("Epoch-bounded Base accumulation has no packed references")
            except Exception as error:
                staging_error = f"{type(error).__name__}: {error}"
            raise_if_distributed_loader_error(staging_error, f"BASE epoch admission failed at step {step}")
            if finite_epoch_limit is not None:
                window_microsteps = int(max_across_ranks([len(staged_batches)])[0])
                if not window_microsteps:
                    raise RuntimeError("The finite Base stream exhausted before its planned update count")
                local_counts = [sum(state["batch_metrics"][name] for _, _, state, _ in staged_batches)
                                for name in ("supervised_tokens", "documents_packed")]
                if distributed:
                    counts = torch.tensor(local_counts, dtype=torch.int64, device=device)
                    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                    local_counts = counts.tolist()
                reserved_targets, reserved_samples = local_counts
                if not reserved_targets:
                    advance_error = None
                    try:
                        batch = rank_terminal_batch if rank_terminal_batch is not None else next_train_batch()
                    except Exception as error:
                        advance_error = f"{type(error).__name__}: {error}"
                    raise_if_distributed_loader_error(advance_error, "Empty finite Base window advance failed")
                    x, y, dataloader_state_dict, document_ids = batch
                    continue
                if len(staged_batches) < window_microsteps:
                    pad_x, pad_y, pad_state, pad_docs = rank_terminal_batch
                    # A finished rank still joins every forward/backward collective.
                    # Repeated padding has no source references or supervised targets.
                    dummy_state = dict(pad_state, batch_metrics={"padding_tokens": tokens_per_fwdbwd,
                                                               "input_tokens": tokens_per_fwdbwd},
                                       packed_refs=[], read_refs=[])
                    staged_batches.extend((pad_x, pad_y, dummy_state, pad_docs)
                                          for _ in range(window_microsteps - len(staged_batches)))
                update_input_positions = window_microsteps * world_tokens_per_fwdbwd
                update_flops = update_input_positions // args.max_seq_len * compute_plan.row_costs[args.max_seq_len]
            x, y, dataloader_state_dict, document_ids = staged_batches[0]
            packed_epoch = int(max_across_ranks([packed_epoch])[0])
        if controls.timed and not controls.reserve(
                update_input_positions, reserved_samples, update_flops_rate, epoch=packed_epoch,
                supervised_tokens=reserved_targets):
            continue
        # single training step
        # evaluate the gradient
        first_step_of_run = step == first_step
        if train_profiler is not None and not profile_started and step - first_step >= args.timing_warmup_steps:
            train_profiler.start()
            profile_started = True
        # On ordinary single-GPU steps the previous loss read already drained the
        # training stream. Isolate startup, evaluation, saving and profiling work.
        isolate_step = distributed or train_profiler is not None
        if (isolate_step or first_step_of_run or eval_now or save_now
                or (args.core_metric_every > 0 and step % args.core_metric_every == 0)
                or (args.sample_every > 0 and step % args.sample_every == 0)):
            synchronize()
        compile_before_step = compile_timer.seconds
        t0 = time.perf_counter()
        if measure_cuda:
            event_start.record()
        # Backpropagate a nominal per-token mean, then correct for ignored targets
        # over the complete accumulation window. The optimizer averages gradients
        # across ranks, so nominal_global / actual_global yields equal weight for
        # every valid target even when document boundaries make counts unequal.
        nominal_local_targets = window_microsteps * tokens_per_fwdbwd
        lrm = optimizer_lr_multiplier(step, num_iterations, args.warmup_steps,
                                      args.warmdown_ratio, args.final_lr_frac)
        muon_momentum = get_muon_momentum(step) if args.matrix_optimizer == "muon" else None
        matrix_weight_decay = get_weight_decay(step) if args.matrix_optimizer == "muon" else effective_matrix_decay
        for group in optimizer.param_groups:
            group["lr"] = scaled_lr(group["initial_lr"], lrm)
            if group['kind'] == 'muon':
                group["momentum"] = muon_momentum
            if is_matrix_group(group):
                group["weight_decay"] = matrix_weight_decay
        window_audit_attempts = []
        sample_layers = layer_monitor is not None and (step + 1) % args.gap_every == 0
        if (length_plan and graph_step is not None and step > first_step
                and length_plan.active(step) != length_plan.active(step-1)):
            torch.cuda.synchronize(device)
            prior_graph_counts["replays"] += graph_step.replays
            prior_graph_counts["fallbacks"] += graph_step.fallbacks
            prior_graph_counts["captures"] += int(graph_step.graph is not None)
            graph_step = GraphedTrainStep(model, mtp_options, preserve_none=True,
                                         isolated_warmup=isolated_length_warmup)
        probe_due = args.residual_gate_probe_every and (step + 1) % args.residual_gate_probe_every == 0
        gate_stats = None
        if health:
            health.begin(step + 1)
        if probe_due:
            probe_tokens = x[:1, :args.residual_gate_probe_tokens].clone()
            probe_docs = (None if document_ids is None
                          else document_ids[:1, :args.residual_gate_probe_tokens].clone())
        model.zero_grad(set_to_none=True)
        window_nats = torch.zeros((), dtype=torch.float64, device=device)
        window_components = torch.zeros(5, dtype=torch.float64, device=device) if measure_loss_components else None
        window_targets = torch.zeros((), dtype=torch.int64, device=device)
        window_data_metrics = {}
        window_source_tokens = {}
        window_domain_tokens = {}
        window_packed_refs_by_micro = []
        window_read_refs_by_micro = []
        window_loader_error = None
        for micro_step in range(window_microsteps):
            for name, value in dataloader_state_dict.get("batch_metrics", {}).items():
                if name == "pending_tail_tokens":
                    window_data_metrics[name] = value  # last committed microbatch per rank
                elif isinstance(value, int):
                    window_data_metrics[name] = window_data_metrics.get(name, 0) + value
            if args.track_packed_refs:
                packed_refs = dataloader_state_dict.get("packed_refs", ())
                if exposure_audit is not None or sample_layers:
                    window_packed_refs_by_micro.append(packed_refs)
                if exposure_audit is not None:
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
                parts = (length_plan.split(step, x, y, document_ids)
                         if length_plan else ((x, y, document_ids),))
                for part, (bx, by, docs) in enumerate(parts):
                    options = mtp_options if docs is None else dict(mtp_options, document_ids=docs)
                    if ddp_reducer:
                        loss_sum = parallel_runtime.ddp_microbatch(
                            train_model, bx, by, options, nominal_local_targets,
                            sync=micro_step + 1 == window_microsteps,
                            profile=args.train_profile_dir,
                        )
                    else:
                        sample = sample_layers and not micro_step and not part
                        with (torch.profiler.record_function("nanochat.train.forward")
                              if args.train_profile_dir else nullcontext()), (layer_monitor.sample() if sample else nullcontext()), (
                                  health.forward() if health else nullcontext()):
                            if graph_step is not None:
                                loss_sum = graph_step(bx, by, nominal_local_targets, docs)
                                if graph_step.replays == 1:
                                    print0("CUDA Graph: first forward/backward replay completed")
                            else:
                                loss_sum = model(bx, by, loss_reduction="sum", **options)
                    if window_components is not None:
                        loss_sum, components = loss_sum
                        window_components += components
                    window_nats += loss_sum.detach().to(torch.float64)
                    window_targets += (by != -1).sum()
                    if graph_step is None and not ddp_reducer:
                        loss = loss_sum / nominal_local_targets
                        with (torch.profiler.record_function("nanochat.train.backward")
                              if args.train_profile_dir else nullcontext()):
                            loss.backward()
            except Exception as error:
                if ddp_reducer or block_fsdp or expert_group is not None:
                    # Peers may already be in a gradient bucket collective.
                    # Let torchrun terminate the group instead of entering a different collective.
                    raise
                window_loader_error = f"{type(error).__name__}: {error}"
                break
            try:
                fetch_start = time.perf_counter_ns()
                if staged_batches is not None and micro_step + 1 < window_microsteps:
                    x, y, dataloader_state_dict, document_ids = staged_batches[micro_step + 1]
                elif rank_terminal_batch is not None:
                    x, y, dataloader_state_dict, document_ids = rank_terminal_batch
                else:
                    x, y, dataloader_state_dict, document_ids = next_train_batch()
                window_data_metrics["fetch_ns"] = (
                    window_data_metrics.get("fetch_ns", 0) + (time.perf_counter_ns() - fetch_start)
                )
            except Exception as error:
                if ddp_reducer or block_fsdp:
                    raise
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
        metrics = [window_data_metrics.get(name, 0) for name in DATA_METRIC_NAMES]
        cache_fields = ("hits", "misses", "evictions", "oversized", "bytes")
        if args.row_group_cache_bytes:
            cache_stats = dataloader_state_dict["row_group_cache_stats"]
            metrics.extend(cache_stats[key] for key in cache_fields)
        loss_counters = torch.cat((window_nats.view(1), window_components)) if window_components is not None else window_nats
        if distributed:
            dist.all_reduce(loss_counters, op=dist.ReduceOp.SUM)
            # Keep integer counters exact and reduce them in one collective.
            metric_values = torch.tensor([0, *metrics], dtype=torch.int64, device=device)
            metric_values[0].copy_(window_targets)
            dist.all_reduce(metric_values, op=dist.ReduceOp.SUM)
            valid_targets, *reduced_metrics = metric_values.tolist()
        else:
            valid_targets = int(window_targets.item())
            reduced_metrics = metrics
        loss_components = None
        if window_components is not None:
            loss_nats_sum, ce_nats_sum, balance_sum, z_sum, mtp_sum, mtp_targets = loss_counters.tolist()
            loss_components = {
                "lm_ce_nats_sum": ce_nats_sum,
                "router_balance": {"raw_sum": balance_sum, "weight": args.router_balance,
                                   "weighted_sum": args.router_balance * balance_sum},
                "router_z_loss": {"raw_sum": z_sum, "weight": args.router_z_loss,
                                  "weighted_sum": args.router_z_loss * z_sum},
                "router_scope": "rank-local forward batch over all positions, averaged across routed layers",
                "router_input_positions": update_input_positions,
                "routed_layers": orig_model.config.n_layer - orig_model.config.first_dense_layers if args.experts else 0,
                "mtp": {"raw_sum": mtp_sum, "weight": args.mtp_weight if args.mtp_depth else 0.0,
                        "weighted_sum": args.mtp_weight * mtp_sum, "targets_across_horizons": int(mtp_targets)},
                "valid_ce_targets": valid_targets,
            }
        else:
            ce_nats_sum = loss_nats_sum = loss_counters.item()
        if not math.isfinite(loss_nats_sum):
            model.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Nonfinite global loss before optimizer update at step {step}")
        if valid_targets == 0:
            model.zero_grad(set_to_none=True)
            raise ValueError("Base training accumulation window has zero valid targets across all ranks.")
        if reserved_targets is not None and reserved_targets != valid_targets:
            raise RuntimeError("Finite Base window target count differs from its pre-forward count")
        if reduced_metrics[DATA_METRIC_NAMES.index("supervised_tokens")] != valid_targets:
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
        if continual:
            continual.mix()
        sample_update = ((step + 1) % 100 == 0 or (measure_cuda and first_step_of_run)
                         or os.getenv("NANOCHAT_ACCEPTANCE_UPDATE_PROBES") == "1")
        if audit_tensors:
            grad_digest = tensor_digest(p.grad for p in orig_model.parameters() if p.requires_grad)
        update_probe = capture_update_probe(diagnostic_optimizer) if sample_update else None
        if sample_layers:
            layer_monitor.before_step()
        if health:
            health.before_step()
        if probe_due:
            gate_updates = (capture_learned_gate_updates(orig_model)
                            if orig_model.config.residual_mode == "learned" else None)
        # A cold compiler on restore can specialize the same Muon group
        # differently from a warm process even with identical gradients.
        # Keep strict replay arithmetic independent of that cache history.
        if cpu_execution is not None:
            cpu_execution.check_update_memory(device)
        with (torch.profiler.record_function("nanochat.train.optimizer_and_communication")
              if args.train_profile_dir else nullcontext()), (
                  torch.compiler.set_stance("force_eager") if strict_replay else nullcontext()):
            if continual:
                continual.step(optimizer)
            else:
                optimizer.step()
        routing_usage = None
        if orig_model.config.experts and not continual:
            from nanochat.training_routes.experts import report_training_routing
            routing_usage = report_training_routing(orig_model, step, print0)
        if probe_due:
            # All ranks participate in the forward for sharded experts.
            probe_error = None
            try:
                gate_stats = probe_residual_gates(
                    orig_model, probe_tokens, document_ids=probe_docs, learned_updates=gate_updates,
                )
            except Exception as error:
                probe_error = f"{type(error).__name__}: {error}"
            del gate_updates, probe_tokens, probe_docs
            raise_if_distributed_loader_error(probe_error, f"Base residual gate probe failed at update {step + 1}")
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
        if step == first_step:
            observed = hybrid_execution(orig_model)
            if orig_model.config.qsa_budget is not None:
                attention_report["qsa_observed"] = observed
                print0("QSA execution by layer: " + json.dumps(observed))
            elif observed["gdn"]:
                attention_report["recurrent_observed"] = observed["gdn"]
                print0("Recurrent execution by layer: " + json.dumps(observed["gdn"]))
            print0("First BASE update: " + json.dumps(dict(
                gradients=sorted({str(p.grad.dtype) for p in orig_model.parameters() if p.grad is not None}),
                optimizer_tensors=sorted({(k, str(v.dtype)) for state in optimizer.state.values()
                                          for k, v in state.items() if torch.is_tensor(v)}),
            )))
        if device_type == "cuda" and memory_components is None:
            memory_components = training_memory_components(
                diagnostic_optimizer if block_fsdp else orig_model, optimizer, device)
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
        for name, value in zip(DATA_METRIC_NAMES, reduced_metrics[:len(DATA_METRIC_NAMES)]):
            if name == "fetch_ns":
                continue  # wall time must not enter deterministic replay counters
            if name == "pending_tail_tokens":
                cumulative_data_metrics[name] = value
            else:
                cumulative_data_metrics[name] = cumulative_data_metrics.get(name, 0) + value
        if args.track_packed_refs:
            for source_map, domain_map in source_maps:
                for source, value in source_map.items():
                    source_supervised_tokens[source] = source_supervised_tokens.get(source, 0) + value
                for domain, value in domain_map.items():
                    domain_supervised_tokens[domain] = domain_supervised_tokens.get(domain, 0) + value
        # The loss scalar was reduced before the optimizer. Normal single-device
        # logging therefore measures host submission unless CUDA timing is enabled.
        train_loss_f = loss_nats_sum / valid_targets
        train_ce_f = ce_nats_sum / valid_targets
        if sample_layers:
            prefixes = (validation_details or {}).get("prefix_loss", {}).values()
            val_tokens = sum(r["targets"] for r in prefixes)
            val_ce = sum(r["loss"]*r["targets"] for r in prefixes)/val_tokens if val_tokens else None
            recent = tuple(layer_monitor.history.get("loss", {}).get("recent", ()))
            diagnostic = layer_monitor.finish(train_loss_f, optimizer.last_step_stats["clip_coefficient"], val_ce)
            if "loss/spike" in diagnostic["alerts"]:
                diagnostic["loss_spike"] = loss_spike_context(
                    recent, train_loss_f, attention=args.attention,
                    gradient_norm=optimizer.last_step_stats["global_grad_norm"],
                    learning_rates=[group["lr"] for group in optimizer.param_groups],
                    packed_refs=window_packed_refs_by_micro,
                )
            log_run_event("gap", step=step+1, **diagnostic)
            if diagnostic["alerts"]:
                print0(f"GAP warnings at {step+1}: {diagnostic['alerts']}")
        if measure_cuda:
            event_end.record()
            event_end.synchronize()
        if isolate_step:
            synchronize()
        dt = time.perf_counter() - t0
        launch_valid_targets += int(valid_targets)
        launch_input_positions += update_input_positions
        modeled_training_flops += update_flops
        if ops_config:
            controls.complete(dt, update_input_positions, int(valid_targets),
                              int(reduced_metrics[DATA_METRIC_NAMES.index("documents_packed")]), update_flops_rate)
        if health:
            health_report = health.commit(step + 1, train_loss_f, step_seconds=dt, valid_targets=int(valid_targets),
                                          fetch_seconds=window_data_metrics.get("fetch_ns", 0) / 1e9)
            if health_report is not None:
                log_run_event("health", step=step + 1, **health_report)
        step_compile_seconds = compile_timer.seconds - compile_before_step
        if training_window.record_step(dt, compiled=step_compile_seconds > 0,
                                       input_tokens=update_input_positions, supervised_tokens=valid_targets):
            max_observed_step_seconds = max(max_observed_step_seconds, dt * 1.25)
        if train_profiler is not None and profile_started and not profile_closed:
            train_profiler.step(seconds=dt, valid_targets=valid_targets)
            if train_profiler.completed_steps >= args.train_profile_steps + 1:
                train_profiler.close()
                profile_closed = True
        if first_step_of_run:
            timings = {"first_train_step": dt, "first_update": dt, "first_update_compile": step_compile_seconds}
            if args.profile_compile:
                timings["first_train_step_compile"] = step_compile_seconds
            report_timings(step, timings)
        # -------------------------------------------------------------------------

        # logging (CPU action only)
        ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
        pct_done = 100 * step / num_iterations
        tok_per_sec = int(update_input_positions / dt)
        supervised_tok_per_sec = int(valid_targets / dt)
        mfu = modeled_utilization_percent(
            update_flops, dt,
            gpu_peak_flops * ddp_world_size
            if gpu_peak_flops is not None and (measure_cuda or isolate_step) else None,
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
        learning_rates = [group["lr"] for group in optimizer.param_groups]
        timing_scope = ("synchronized_update" if measure_cuda or isolate_step or device_type != "cuda"
                        else "host_submission")
        clock_label = "dt" if timing_scope == "synchronized_update" else "host dt"
        print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | {clock_label}: {dt * 1000:.2f}ms | input tok/sec: {tok_per_sec:,} | valid tok/sec: {supervised_tok_per_sec:,} | mfu: {mfu_text} | read epoch: {read_position} | total time: {total_training_time/60:.2f}m{eta_str}")
        if step == first_step or (step + 1) % 100 == 0 or step + 1 == num_iterations:
            print0(f"[BASE] Update {step + 1}/{num_iterations} | LR multiplier {lrm:.8g} | "
                   f"Group LR {', '.join(f'{rate:.8g}' for rate in learning_rates)}")
        packing_stats = None
        if (step + 1) % 100 == 0 or (monitor_context and (step == first_step or step + 1 == num_iterations)):
            log_data = {
                "step": step + 1,
                "total_training_flops": modeled_training_flops,
                "total_training_time": total_training_time,
                "train/loss": debiased_smooth_loss,
                "train/lrm": lrm,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/input_tok_per_sec": update_input_positions / dt,
                "train/valid_targets": valid_targets,
                "train/valid_tok_per_sec": supervised_tok_per_sec,
                "data/input_tokens": cumulative_data_metrics.get("input_tokens", 0),
                "data/supervised_tokens": cumulative_data_metrics.get("supervised_tokens", 0),
                "data/cropped_tokens": cumulative_data_metrics.get("cropped_tokens", 0),
                "data/documents_packed": cumulative_data_metrics.get("documents_packed", 0),
                "data/packed_same_group_fraction": (
                    cumulative_data_metrics.get("packed_same_group_pairs", 0)
                    / max(1, cumulative_data_metrics.get("packed_adjacent_pairs", 0))
                ),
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
            log_data["data/mean_fetch_ms"] = (
                reduced_metrics[DATA_METRIC_NAMES.index("fetch_ns")] / (1e6 * ddp_world_size * window_microsteps)
            )
            body = cumulative_data_metrics["document_body_tokens"]
            slots = max(1, cumulative_data_metrics["input_tokens"])
            log_data["data/long_body_share"] = cumulative_data_metrics["long_body_tokens"] / max(1, body)
            log_data["data/overlap_tokens"] = cumulative_data_metrics["overlap_tokens"]
            log_data["data/overlap_slot_share"] = cumulative_data_metrics["overlap_tokens"] / slots
            log_data["data/valid_slot_share"] = cumulative_data_metrics["supervised_tokens"] / slots
            if monitor_context:
                counts = [cumulative_data_metrics[key] for key in context_bins]
                for percentile in (50, 90, 99):
                    threshold = (sum(counts) * percentile + 99) // 100
                    for i, count in enumerate(counts):
                        threshold -= count
                        if threshold <= 0:
                            log_data[f"data/segment_p{percentile}_upper"] = (i + 1) * args.max_seq_len // 32
                            break
            for key in ("long_chunks", "short_chunks", "short_fragments", "continuation_chunks",
                        "omitted_history_tokens", "targets_with_omitted_history", "omitted_history_token_target_pairs",
                        "source_body_tokens_accepted", "body_input_tokens", "packed_segment_bos_tokens",
                        "long_cropped_tokens", "pending_tail_tokens"):
                log_data["data/" + key] = cumulative_data_metrics[key]
            if args.track_packed_refs:
                log_data["data/domain_supervised_tokens"] = dict(domain_supervised_tokens)
                total = max(1, sum(source_supervised_tokens.values()))
                log_data["data/source_token_share"] = {k: v / total for k, v in source_supervised_tokens.items()}
            if args.row_group_cache_bytes:
                stats = dict(zip(cache_fields, reduced_metrics[len(DATA_METRIC_NAMES):], strict=True))
                log_data.update({f"data/row_group_cache_{key}": value for key, value in stats.items()})
                log_data["data/row_group_cache_hit_rate"] = stats["hits"] / max(1, stats["hits"] + stats["misses"])
            wandb_run.log(log_data)
            if monitor_context:
                packing_stats = {k: v for k, v in log_data.items()
                                 if k.startswith("data/") or k == "train/valid_tok_per_sec"}

        # state update
        step += 1
        log_run_event(
            "update", step=step, valid_targets=valid_targets,
            **(dict(grad_sha256=grad_digest, weights_sha256=tensor_digest(orig_model.parameters()))
               if audit_tensors else {}),
            **(dict(cuda_ms=event_start.elapsed_time(event_end), compile_s=step_compile_seconds,
                    fetch_ns=reduced_metrics[fetch_index], allocated=torch.cuda.memory_allocated(device),
                    reserved=torch.cuda.memory_reserved(device),
                    peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device),
                    optimizer_stats=optimizer.last_step_stats) if measure_cuda else {}),
            graph_replays=prior_graph_counts["replays"] + (graph_step.replays if graph_step else 0),
            graph_fallbacks=prior_graph_counts["fallbacks"] + (graph_step.fallbacks if graph_step else 0),
            graph_captures=prior_graph_counts["captures"] + int(graph_step is not None and graph_step.graph is not None),
            graph_shape_replays=graph_step.replays if graph_step else 0,
            graph_offset_capacity=graph_step.offset_capacity if graph_step else None,
            graph_offset_count=graph_step.offset_count if graph_step else None,
            graph_fallback_reason=graph_step.last_fallback_reason if graph_step else None,
            training_sequence_length=length_plan.active(step - 1) if length_plan else args.max_seq_len,
            timing_scope=timing_scope,
            packing_stats=packing_stats,
            **({"length_state": length_plan.state(step)} if length_plan else {}),
            loss_nats_sum=loss_nats_sum, loss_target_count=valid_targets,
            loss_per_target=train_loss_f,
            smoothed_loss_per_target=debiased_smooth_loss,
            perplexity=math.exp(train_ce_f) if train_ce_f < 709 else None,
            lm_ce_per_target=train_ce_f,
            **({"loss_components": loss_components} if loss_components is not None else {}),
            **({"router_usage": routing_usage} if routing_usage else {}),
            lr_multiplier=lrm, learning_rates=learning_rates,
            muon_momentum=muon_momentum, matrix_weight_decay=matrix_weight_decay,
            gradient_stats=optimizer.last_step_stats if step % 100 == 0 else None,
            parameter_update_probe=update_probe_stats,
            **({"residual_gate_probe": gate_stats} if gate_stats is not None else {}),
            fp8_weight_scale_samples=fp8_scale_stats,
            step_seconds=dt, nominal_tokens=update_input_positions,
            modeled_update_flops=update_flops, modeled_training_flops=modeled_training_flops,
            flops_estimate=args.flops_estimate,
            compiled=step_compile_seconds > 0,
            profiled=bool(args.train_profile_dir),
        )

        # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
        # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
        # So we manually manage and help it out here
        if not args.keep_python_gc:
            if first_step_of_run:
                gc.collect()
                gc.freeze()
                gc.disable()
            elif step % 5000 == 0:
                gc.collect()

    # print a few more stats
    if train_profiler is not None and not profile_closed:
        train_profiler.close()
        if not profile_started:
            print0("Training-step profile was not collected: the run ended before the warmup boundary.")
    summary = {"step": step, "total_training_time": total_training_time}
    summary.update(training_snapshot(training_window, device, max_across_ranks, time.monotonic() - process_started))
    summary["optimization_run/status"] = run_status
    summary["optimization_run/eligible_for_full_schedule_ranking"] = run_status == "complete" and final_evaluation_complete
    summary["optimization_run/final_evaluation_complete"] = final_evaluation_complete
    if budget_guard is not None:
        summary["optimization_run/budget"] = {
            **budget_guard.snapshot(completed_steps=step, budget_stopped=budget_stopped),
            "schedule_complete": run_status == "complete",
        }
    if steady_steps:
        throughput = training_window.input_tokens / steady_seconds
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
        summary["data/exposure_fragments"] = exposure_audit.fragment_summary()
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
                  compiler_activity=compiler_activity(),
                  final_evaluation_complete=final_evaluation_complete,
                  checkpoint_saved_this_launch=bool(save_now),
                  attempt_updates=step - first_step,
                  attempt_wall_seconds=time.monotonic() - process_started,
                  nominal_tokens=launch_input_positions,
                  valid_targets=launch_valid_targets,
                  attempt_update_seconds=training_window.all_seconds,
                  cumulative_update_seconds=(None if previous_update_seconds is None else
                                             previous_update_seconds + training_window.all_seconds),
                  modeled_training_flops=modeled_training_flops,
                  flops_estimate=args.flops_estimate, planned_flops=planned_flops,
                  parameter_counts=param_counts, scaling_parameters=num_scaling_params,
                  peak_memory_bytes=int(allocated) if device_type == "cuda" else None,
                  total_batch_size=total_batch_size, model_width=orig_model.config.n_embd,
                  validation_bpb=val_bpb if final_evaluation_complete else None,
                  core_score=results.get("core_metric"))

    if master_process and os.getenv("NANOCHAT_TRIAL_RESULT") and not grid_pause:
        if step != num_iterations or not final_evaluation_complete or val_bpb is None or not math.isfinite(val_bpb):
            raise RuntimeError("Experiment requires a complete schedule and final validation BPB")
        with Path(os.environ["NANOCHAT_TRIAL_RESULT"]).open("x", encoding="utf8") as stream:
            json.dump(dict(tag=output_dirname, params=num_params, scaling_params=num_scaling_params,
                           tokens=step * total_batch_size, steps=step, bpb=val_bpb,
                           estimated_flops=modeled_training_flops,
                           flops_estimate=args.flops_estimate,
                           active_matmul_params=orig_model.num_matmul_params(),
                           seconds=(None if previous_update_seconds is None else
                                    previous_update_seconds + training_window.all_seconds),
                           steady_seconds=total_training_time, checkpoint_dir=checkpoint_dir,
                           checkpoint_saved=bool(save_now or (resuming and step == first_step))), stream, allow_nan=False)

    # cleanup
    controls.close()
    wandb_run.finish() # wandb run finish
    if run_recorder is not None:
        run_recorder.close()
    stop_signals.restore()
    training_engine.cleanup()
    if training_lock is not None:
        training_lock.close()
    if ops_config and run_status in ("budget_stopped", "signal_stopped"):
        raise SystemExit(130)


if __name__ == "__main__":
    main()
