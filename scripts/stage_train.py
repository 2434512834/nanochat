"""Shared local training loop for CPT, response/logits distillation and DPO."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack, nullcontext
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from data.parquet.quality import sha256_file
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.parallel import StageGroup
from nanochat.training_routes.stage_optimizer import (
    STAGE_OPTIMIZER_LAYOUT, make_optimizer, optimizer_shard_metadata, prepare_stage_update,
    validate_stage_optimizer_layout,
)
from nanochat.training_routes.context_extension import extension_config, apply_extension, check_extension_data
from nanochat.training_routes.fim import FillMiddle, MARKERS, transform_for_source
from nanochat.training_routes.overlap import ValidationOverlap
from nanochat.training_routes.exposure import Exposure
from nanochat.training_routes.admission import SplitGuard, parse_training_json, parse_training_row, rlvr_messages, questions
from nanochat.training_routes.disk_examples import DiskExamples
from nanochat.training_routes.teachers import load_mixture

from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
from nanochat.checkpoint_manager import (
    build_model, load_optimizer_checkpoint, optimizer_restore_guard, save_checkpoint, tokenizer_sha256,
)
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.cooperative_stop import StopSignals, checkpoint_timer_due_on_primary, stop_flags
from nanochat.gpu_profiles.execution_mode import add_execution_mode, model_execution, resolve_execution_args
from nanochat.model_config import bind_model_config
from nanochat.training_routes.stage_options import parse_routes, preference_beta, stage_settings
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.sampling import prepare_datasets, draw, hard_window, supervised_tokens_per_example
from nanochat.training_routes.decay import check_stage_lr, decay_fraction
from nanochat.training_routes.fairness import FairSampler, checked_weight_total


def load_examples(path, encode, *, storage=None, expected_sha256=None):
    digest = hashlib.sha256()
    teachers = {}
    examples = [] if storage is None else DiskExamples(storage)
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            if line.strip():
                try:
                    row = parse_training_row(line)
                    examples.extend(encode(row))
                    teacher = row.get("teacher")
                    if isinstance(teacher, str) and teacher.strip():
                        teachers[teacher] = teachers.get(teacher, 0) + 1
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        raise ValueError(f"Stage input changed during loading after the split audit: {path}")
    if not examples:
        raise ValueError(f"{path}: no usable training examples")
    identity = {"path": str(path.resolve()), "sha256": digest.hexdigest()}
    if teachers:
        identity["teacher_counts"] = teachers
    return examples, identity


def sampling_schedule(path, names, steps):
    raw = path.read_bytes()
    phases = parse_training_json(raw)
    if not isinstance(phases, list) or not phases:
        raise ValueError("Sampling schedule must contain at least one phase")
    result = {}
    previous = 0
    for phase in phases:
        if not isinstance(phase, dict) or "start_step" not in phase or "weights" not in phase:
            raise ValueError("Each sampling phase requires start_step and weights")
        start, weights = phase["start_step"], phase["weights"]
        if type(start) is not int or not previous < start <= steps or (not result and start != 1):
            raise ValueError("Sampling phases must start at step 1 and increase within the training run")
        if not isinstance(weights, dict) or not weights or weights.keys() - names:
            raise ValueError("Each sampling phase needs weights for known task names")
        values = tuple(weights.values())
        checked_weight_total(values)
        result[start] = (tuple(weights), values)
        previous = start
    return result, {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}


def enable_exact_short_backward(model, *, connect_zero_gradients=False):
    """Drop only a redundant STE when the whole input fits the DSA budget."""
    from nanochat.attention.dsa import DeepSeekSparseAttention
    layers = [block.attn for block in model.transformer.h]
    if not layers or any(not isinstance(a, DeepSeekSparseAttention) or a.reuse
                         or a.score_gap is not None or a.latent_projection for a in layers):
        raise ValueError("Exact short backward requires independent DSA layers without score pruning or MLA")
    for layer in layers:
        layer.exact_short_backward = True
        layer.exact_short_optimizer = connect_zero_gradients


def main(mode):
    parser = argparse.ArgumentParser(description=f"Run nanochat {mode} from a verified checkpoint", allow_abbrev=False)
    parser.add_argument("--cuda-graph", choices=("on", "off"), default="on")
    add_execution_mode(parser)
    if mode in ("cpt", "distill"):
        parser.add_argument("--quant-config", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--source-checkpoint-id", help="Require this exact parent checkpoint ID")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--save-every", type=int, default=0, help="publish at this update interval")
    parser.add_argument("--save-every-seconds", type=float, default=0.0,
                        help="publish at an update boundary after this many wall seconds (0 disables)")
    parser.add_argument("--resume-step", type=int, help="resume a committed update in output-dir")
    if mode == "dpo":
        parser.add_argument("--resume", action="store_true", help="Recover the verified DPO run in output-dir")
        parser.add_argument("--run-id", help="Select a specific DPO run when using --resume")
    parser.add_argument("--accumulation-steps", type=int, default=1)
    if mode == "cpt":
        parser.add_argument("--min-supervised-tokens", type=int, default=argparse.SUPPRESS)
        parser.add_argument("--min-train-tokens", type=int, default=argparse.SUPPRESS,
                            help="Minimum supervised tokens from the primary CPT input only")
        parser.add_argument("--min-train-coverage", type=float, default=argparse.SUPPRESS,
                            help="Minimum primary document coverage under synchronized fair sampling")
        parser.add_argument("--max-train-repeat-ratio", type=float, default=argparse.SUPPRESS,
                            help="Maximum repeated primary document draws divided by primary draws")
        parser.add_argument("--require-full-length", action="store_true", default=argparse.SUPPRESS,
                            help="Require a full-length CPT example even when no extension is needed")
    parser.add_argument("--pipeline-id", help=argparse.SUPPRESS)
    from nanochat.training_ops.formal_registry import NATIVE, REGISTRY
    parser.add_argument("--stage-kind", choices=tuple(k for k in NATIVE if k in REGISTRY and NATIVE[k] == mode),
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--expected-data-sha256", type=parse_training_row, default=argparse.SUPPRESS,
                        help=argparse.SUPPRESS)
    parser.add_argument("--strict-data-isolation", action="store_true",
                        help="Require verified tokenizer and training ancestry before admitting this stage")
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", nargs=2, action="append", default=[], metavar=("NAME", "JSONL"))
    parser.add_argument("--sampling-schedule", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    if mode == "cpt":
        parser.add_argument("--replay", type=Path)
        parser.add_argument("--replay-validation", type=Path)
        parser.add_argument("--replay-fraction", type=float, default=0.2)
    if mode in ("distill", "cpt"):
        parser.add_argument("--teacher-dir", type=Path)
        parser.add_argument("--teacher-step", type=int)
        parser.add_argument("--temperature", type=float, default=2.0)
        parser.add_argument("--soft-weight", type=float, default=0.5 if mode == "cpt" else None)
    if mode == "dpo":
        parser.add_argument("--beta", type=preference_beta, default=0.1)
    if mode == "rlvr":
        parser.add_argument("--adaptive-tasks", action="store_true")
        parser.add_argument("--require-agent-steps", action="store_true")
        parser.add_argument("--group-size", type=int, default=4)
        parser.add_argument("--min-active-trajectories", type=int, default=argparse.SUPPRESS,
                            help="Required trajectories in active groups across ranks (all PPO trajectories)")
        parser.add_argument("--reply-budget", type=int, default=128)
        from nanochat.training_routes.policy import add_options, check_options
        add_options(parser)
        parser.add_argument("--rollout-workers", type=int, default=1)
        parser.add_argument("--prefetch-groups", type=int, default=0)
        parser.add_argument("--online-reward", type=Path)
    from scripts.optimization_profile import add_stage_budget
    from nanochat.training_routes import agent_audit
    agent_audit.add_arguments(parser, mode)
    add_stage_budget(parser)
    add_attention_backend_argument(parser, training=True)
    from nanochat.gpu_profiles import cli
    cli.add_gpu_model(parser)
    if mode == "distill":
        parser.add_argument("--dsa-exact-short-backward", action="store_true", default=argparse.SUPPRESS,
                            help="Omit the DSA index surrogate when all keys fit top-k (single-device response CE)")
    args = parse_routes(parser, mode)
    try:
        resolve_execution_args(args)
    except ValueError as error:
        parser.error(str(error))
    if mode == "dpo" and args.run_id is not None and not args.resume:
        parser.error("--run-id requires --resume")
    if getattr(args, "dsa_exact_short_backward", False) and (
            args.parallel != "single" or args.teacher_dir or args.cuda_graph != "off"
            or args.continual_config):
        parser.error("--dsa-exact-short-backward requires single-device response CE, "
                     "--cuda-graph off and no continual objective")
    if mode == "distill" and (not 1 <= args.student_candidates <= 16 or
            (args.student_candidates > 1 and not args.on_policy_fraction)):
        parser.error("Use 1..16 student candidates, multiple candidates require on-policy distillation")
    if mode == "rlvr" and args.adaptive_tasks and not args.sampling_schedule:
        parser.error("Adaptive tasks require a sampling schedule")
    if mode == "rlvr":
        check_options(parser, args)
        if getattr(args, "min_active_trajectories", 1) < 1:
            parser.error("min-active-trajectories must be positive")
        if args.verified_bonus_only and (not args.online_reward or args.joint_policy):
            parser.error("--verified-bonus-only requires ordinary RLVR with --online-reward")
    args.attention_backend = args.attention_backend or os.getenv("NANOCHAT_TRAIN_ATTENTION_BACKEND")
    agent_audit.configure(args, mode, parser)
    if mode == "rlvr" and (args.group_size < (1 if args.advantage == "ppo" else 2)
                           or args.reply_budget < 2 or args.rollout_workers < 1 or
                           args.prefetch_groups < 0 or args.sampler == "hard"):
        parser.error("RLVR needs positive workers, nonnegative prefetch, group >= 2 (PPO >= 1), budget >= 2, no hard sampling")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 and args.parallel == "single":
        parser.error("This entry point requires a single process unless --parallel data is used")
    if args.steps < 1 or args.source_step < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("steps and lr must be positive and source-step must be nonnegative")
    target = getattr(args, "min_supervised_tokens", None)
    primary = getattr(args, "min_train_tokens", None)
    if primary is not None:
        if not target or not 0 < primary <= target:
            parser.error("Require 0 < min-train-tokens <= min-supervised-tokens")
        args.audit_domain_supervision = True
    if hasattr(args, "min_train_coverage"):
        if (not primary or not 0 < args.min_train_coverage <= 1 or args.sampler != "fair"
                or args.data_guard == "dedup"):
            parser.error("Coverage requires min-train-tokens, fair sampling and stable window indices")
    if hasattr(args, "max_train_repeat_ratio") and (
            not hasattr(args, "min_train_coverage") or not 0 <= args.max_train_repeat_ratio <= 1):
        parser.error("max-train-repeat-ratio requires document coverage and a cap in [0, 1]")
    if target is not None and target < 1:
        parser.error("min-supervised-tokens must be positive")
    if args.save_every < 0 or args.accumulation_steps < 1:
        parser.error("save-every must be nonnegative and accumulation-steps must be positive")
    if not math.isfinite(args.save_every_seconds) or args.save_every_seconds < 0:
        parser.error("save-every-seconds must be finite and nonnegative")
    if args.resume_step is not None and not 1 <= args.resume_step < args.steps:
        parser.error("resume-step must be a committed update before the final step")
    if mode in ("distill", "cpt") and (
        (args.teacher_dir is None) != (args.teacher_step is None)
        or (args.teacher_step is not None and args.teacher_step < 0)
        or not math.isfinite(args.temperature) or args.temperature <= 0
        or not 0 < args.soft_weight <= 1
    ):
        parser.error("invalid teacher checkpoint, temperature or soft weight")
    if mode == "cpt" and not 0 <= args.replay_fraction < 1:
        parser.error("replay-fraction must be in [0, 1)")
    names = [name for name, _ in args.task]
    if len(set(names)) != len(names) or set(names) & {"train", "validation", "replay", "replay_validation", "schedule"}:
        parser.error("task names must be unique and must not use reserved split names")
    if args.task and not args.sampling_schedule:
        parser.error("additional tasks require --sampling-schedule")
    if args.source_dir.resolve() == args.output_dir.resolve() or (
        mode in ("distill", "cpt") and args.teacher_dir and args.teacher_dir.resolve() == args.output_dir.resolve()
    ):
        parser.error("output-dir must differ from checkpoint inputs")
    if (args.output_dir / f"meta_{args.steps:06d}.json").exists():
        parser.error("output checkpoint already exists")

    group = StageGroup(args)
    try:
        with ExitStack() as resources:
            selected_run = None
            if mode == "dpo":
                from nanochat.run_manager import prepare_training_run
                output = args.output_dir.resolve()
                selected_run, error, lock = prepare_training_run(
                    output.parent, mode, rank=group.rank, distributed=group.size > 1,
                    resume=args.resume, run_id=args.run_id, step=args.resume_step, model_tag=output.name,
                )
                if error:
                    parser.error(error)
                if lock is not None:
                    resources.callback(lock.close)
                if selected_run:
                    args.resume_step = selected_run["checkpoint_step"]
                    if not 1 <= args.resume_step < args.steps:
                        parser.error("resume-step must be a committed update before the final step")
            return train_stage(mode, parser, args, group, resources, selected_run=selected_run)
    finally:
        group.close()


def train_stage(mode, parser, args, group, resources, *, selected_run=None):
    ops_started = time.monotonic()
    from nanochat.training_ops.runtime import operations, Controls, install_failure_recorder
    ops_config = operations()
    if ops_config:
        install_failure_recorder(os.environ.get("NANOCHAT_BASE_DIR", args.output_dir), mode, group.rank)
    from scripts.optimization_profile import stage_budget
    warmup = max(1, math.ceil(args.steps * 0.05))

    def step_lr(update):
        factor = min(update / warmup, 1 - 0.9 * max(update - warmup, 0) / max(args.steps - warmup, 1))
        if update > warmup and args.lr_decay != "linear":
            factor = 0.1 + 0.9 * decay_fraction(args.lr_decay, (args.steps - update) / (args.steps - warmup))
        return args.lr * factor

    # The warmup increases monotonically, then all supported schedules decrease.
    minimum_lr = min(step_lr(1), step_lr(args.steps))
    check_stage_lr(args.lr, minimum_lr)
    budget_guard = stage_budget(args, group.size)
    expected_inputs = getattr(args, "expected_data_sha256", None)
    data_paths = {"train": args.train, "validation": args.validation, **dict(args.task)}
    if mode == "cpt":
        data_paths.update((name, getattr(args, name)) for name in ("replay", "replay_validation")
                          if getattr(args, name) is not None)
    if expected_inputs is not None:
        if args.data_guard == "off":
            raise ValueError("Audited stage inputs require data isolation")
        if expected_inputs.keys() != data_paths.keys():
            raise ValueError("Stage input labels differ from the split audit")
        for label, path in data_paths.items():
            if sha256_file(path) != expected_inputs[label]:
                raise ValueError(f"Stage input {label} changed after the split audit: {path}")

    def load_split(name, encode):
        return load_examples(Path(data_paths[name]), encode,
                             storage=resources if args.example_storage == "disk" else None,
                             expected_sha256=expected_inputs[name] if expected_inputs is not None else None)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + group.rank)
    device = group.device
    precision = resolve_precision_policy(device, args.compute_dtype)
    from nanochat.gpu_profiles import detect, attention as gpu_attention
    gpu_profile = detect.select(args, device, parser)
    # The source is inspected for identity and configuration during a resume.
    # Its optional runtime backend is independent of the restored training policy.
    source_backend = gpu_attention.training_default(gpu_profile, args.attention_backend, resuming=False)
    requested_backend = source_backend if args.resume_step is None else args.attention_backend
    backend_selection = gpu_attention.stage_selector(gpu_profile, requested_backend)
    ep = getattr(args, "expert_parallel", False)
    if ep and (getattr(args,"on_policy_fraction",0) or (mode == "dpo" and getattr(args,"online_reward",None))):
        parser.error("Expert parallel preference/distillation stages require offline examples")
    if ep and args.sampler == "hard":
        parser.error("Expert parallelism requires the same number of forwards per rank")
    if ep and (args.ffn_sharding or getattr(args, "cross_rank_experts", False)
               or args.parallel != "data" or group.size < 2):
        parser.error("--expert-parallel requires torchrun --parallel data without other sharding")
    ep_args = {"expert_group": group} if ep else {}
    model, tokenizer, source = build_model(
        args.source_dir, args.source_step, device, "train", **ep_args,
        **gpu_attention.stage_selector(gpu_profile, source_backend), attention_backend=source_backend,
        precision_policy=precision, allow_precision_change=True,
    )
    if args.source_checkpoint_id is not None and source.get("checkpoint_id") != args.source_checkpoint_id:
        raise ValueError("Source checkpoint identity differs from the selected stage parent")
    extend = mode == "cpt" and args.extend_context_to is not None
    original_length = model.config.sequence_len
    if extend:
        extended = extension_config(model.config, args.extend_context_to, "native")
        if args.resume_step is None:
            apply_extension(model, extended)
    resume_meta = None
    if args.resume_step is not None:
        # Release source weights before allocating the resumed policy.
        del model
        model, resumed_tokenizer, resume_meta = build_model(
            args.output_dir, args.resume_step, device, "train", **ep_args, **backend_selection,
            attention_backend=requested_backend, precision_policy=precision, preserve_stage_backend=True,
        )
        saved_attention = resume_meta.get("stage_resume", {}).get("contract", {}).get("attention")
        if saved_attention is not None and requested_backend is None:
            requested_backend = saved_attention["requested"]
            backend_selection = gpu_attention.stage_selector(gpu_profile, requested_backend)
        if selected_run:
            from nanochat.run_manager import validate_selected_checkpoint
            with optimizer_restore_guard("DPO checkpoint selection"):
                validate_selected_checkpoint(selected_run, resume_meta)
        if tokenizer_sha256(resumed_tokenizer) != tokenizer_sha256(tokenizer):
            raise ValueError("Resume checkpoint tokenizer differs from source")
    if extend and model.config != extended:
        raise ValueError("Resume checkpoint has a different context extension")
    reference, reference_meta = None, None
    reference_backend = None
    extra_backends = []
    extra_records = []
    cross_tokenizer = getattr(args, "cross_tokenizer", False)
    conditioned = mode == "distill" and (args.self_distill or args.teacher_route)
    capacity = model.config.sequence_len
    if getattr(args, "dsa_exact_short_backward", False):
        enable_exact_short_backward(model, connect_zero_gradients=True)
    quant_schedule = None
    if hasattr(args, "quant_config"):
        from nanochat.quantization.qat import Schedule
        quant_schedule = Schedule(model, args, mode, group.size)
    if mode in ("distill", "cpt") and args.kd_loss == "topk" and not 1 <= args.teacher_top_k <= model.config.vocab_size:
        parser.error("teacher-top-k outside vocabulary")
    reward_path = getattr(args, "online_reward", None)
    beta = getattr(args, "kl_coef", 0.)
    if (mode == "dpo" and args.preference not in ("simpo", "orpo")) or reward_path or getattr(args, "teacher_dir", None) or beta:
        directory, step = ((args.source_dir, args.source_step) if mode in ("dpo", "rlvr")
                           else (args.teacher_dir, args.teacher_step))
        reference, reference_tokenizer, reference_meta = build_model(
            directory, step, device, "eval", **backend_selection,
            attention_backend=requested_backend, precision_policy=precision,
        )
        reference_backend = reference.attention_backend
        if mode in ("dpo", "rlvr") and reference_meta.get("checkpoint_id") != source.get("checkpoint_id"):
            raise ValueError("Reference checkpoint identity differs from the loaded stage parent")
        same_tokenizer = tokenizer_sha256(reference_tokenizer) == tokenizer_sha256(tokenizer)
        if not same_tokenizer and not cross_tokenizer:
            raise ValueError("Teacher/reference and policy tokenizer fingerprints differ")
        reference.requires_grad_(False)
        if not cross_tokenizer and reference.config.vocab_size != model.config.vocab_size:
            raise ValueError("Reference model vocabulary size differs")
        if cross_tokenizer:
            from nanochat.training_routes.byte_distillation import ByteTeacher
            if same_tokenizer:
                parser.error("--cross-tokenizer requires two different tokenizer snapshots")
            reference = ByteTeacher(reference, reference_tokenizer, tokenizer, device)
        elif getattr(args, "extra_teacher", None):
            reference, extra_records = load_mixture(
                args, reference, tokenizer, device, precision, attention_backend=requested_backend,
            )
            extra_backends = [teacher.attention_backend for teacher, _ in reference.teachers[1:]]
            capacity = min(capacity, reference.capacity)
        else:
            capacity = min(capacity, reference.config.sequence_len)
    apply_precision_policy(precision)
    limit = capacity if args.max_seq_len is None else args.max_seq_len
    if extend and limit != args.extend_context_to:
        parser.error("Teacher context is shorter than the requested CPT extension")
    fim = (FillMiddle(tokenizer, limit, args.fim_rate, args.fim_spm_rate)
           if mode == "cpt" and args.fim_rate else None)
    if not 1 <= limit <= capacity:
        parser.error(f"max-seq-len must be between 1 and {capacity}")

    overlap = (ValidationOverlap(args.reject_overlap_tokens)
               if mode == "cpt" and args.reject_overlap_tokens else None)

    student_fraction = getattr(args, "on_policy_fraction", 0.)
    guard = (SplitGuard(mode, include_documents=True, session_isolation=args.data_guard != "off")
             if args.continual_config or args.data_guard != "off" or reward_path or student_fraction
             or conditioned or cross_tokenizer or mode == "rlvr" else None)
    document_guard = SplitGuard(mode, documents_only=True) if mode == "distill" and guard is None else None
    from nanochat.training_routes.agent_audit import AgentAudit, rollout_limits
    from nanochat.training_routes.agent_examples import bind_task
    evidence = AgentAudit(args, mode, device) if getattr(args, "agent_audit", False) else None
    agent_guard = SplitGuard(mode)
    agent_versions = set()

    def register_agent(row, validation):
        if "agent_metadata" in row:
            if not guard:
                agent_guard.check(row, validation)
            metadata = row["agent_metadata"]
            agent_versions.add(tuple(str(metadata.get(k, "")) for k in
                                     ("protocol_version", "environment_version", "template_version")))

    online = mode == "dpo" and reward_path
    scorer = None
    if mode == "rlvr":
        from scripts.rlvr_train import rollout, backward_group, learned_score
        from nanochat.rollout import InvalidReward, specification, stream_groups
        from nanochat.training_routes.policy import choose_difficulty, policy_update
        plain_sequence_objective = not (ep or args.joint_policy or args.advantage in ("dapo", "gspo", "ppo")
                                        or args.policy_epochs > 1 or beta or args.dynamic_retries
                                        or args.normalize_tasks or args.length_mode != "sequence")
        advanced = evidence is not None or not plain_sequence_objective
        tasks = {}
        domains = {}
        declared_tasks = {}
        difficulty_cache = {}
        rollout = partial(rollout, tasks=tasks)
    if online:
        from scripts.online_pair import sample_reply
    if student_fraction:
        from nanochat.training_routes.conditional_kd import sample_candidates
    if reward_path:
        from scripts.reward_train import load_head

        kinds = ("outcome", "process") if mode == "rlvr" else ("pair", "outcome")
        load_error = None
        try:
            head, head_hash, ranking_weight = load_head(
                reward_path, source["checkpoint_id"], device, kinds, width=reference.config.n_embd)
            reward_prompts = set(head["prompts"])
            from nanochat.training_routes.admission import reward_question_inventory
            normalized_reward_prompts = reward_question_inventory(head)
        except Exception as exc:
            # A rank-local deserialization error must reach the same collective as a bad score.
            if group.size == 1:
                raise
            load_error = f"{type(exc).__name__}: {exc}"
        if group.size > 1:
            from nanochat.dataloader import raise_if_distributed_loader_error
            raise_if_distributed_loader_error(load_error, "Invalid reward head")
        if group.rank == 0 and not normalized_reward_prompts:
            print("Reward isolation uses legacy prompt keys. This head lacks the normalized question inventory.",
                  flush=True)
        if mode == "rlvr":
            scorer = partial(learned_score, tokenizer, reference, head=head, weight=ranking_weight)

    if mode == "cpt":
        from nanochat.training_routes.context_extension import CorpusWindows
        encode_document = None
        cache_dir = getattr(args, "tokenized_cache_dir", None)
        if cache_dir is not None:
            from nanochat.tokenized_cache import TokenizedCache

            sources = [args.train, args.validation, args.replay, args.replay_validation,
                       *(Path(path) for _, path in args.task)]
            dataset = [sha256_file(path) for path in sources if path is not None]
            cache = TokenizedCache(resources, cache_dir, dataset=dataset,
                                   tokenizer=tokenizer_sha256(tokenizer), preprocessing={"stage": "cpt"},
                                   write_buffer_bytes=4 * 1024**2)

            def encode_document(text):
                return cache.encode([text], [None], lambda texts, _: [tokenizer.encode(texts[0])])[0]

        windows = CorpusWindows(args, limit, encode_document=encode_document)
        guard = guard or SplitGuard("cpt", include_documents=args.selection_manifest is not None)

    def encode_text(row, split, validation=False):
        if cross_tokenizer:
            return reference.encode(row, limit)
        if conditioned:
            from nanochat.training_routes.conditional_kd import encode_conditional
            return encode_conditional(row, tokenizer, limit, args, split, validation=validation)
        return encode_row(row, mode, tokenizer, limit, overlap=overlap, validation=validation)

    def encode(row, split="train"):
        from nanochat.training_routes.admission import validate_declared_split

        validate_declared_split(row, False)
        if guard:
            guard.check(row, False)
        elif document_guard:
            document_guard.check(row, False)
        register_agent(row, False)
        if mode == "cpt":
            return windows.encode(row, split, tokenizer, overlap, False)
        if mode == "rlvr":
            return encode_verified(row)
        if mode == "dpo" and args.preference == "kto":
            from nanochat.training_routes.preference import encode_feedback
            return [encode_feedback(row, tokenizer, limit)]
        if online:
            from nanochat.training_routes.admission import preference_prompt
            prompt = preference_prompt(row["prompt"])
            prefix = tokenizer.render_for_completion(
                {"messages": prompt + [{"role": "assistant", "content": ""}]},
                max_tokens=limit-2)
            return [((prefix, []),)]
        return encode_text(row, split)

    def encode_verified(row, *, validation=False):
        row = rollout_limits(row, args)
        gold = rlvr_messages(row)[-1]["content"]
        task = specification(row, args.verifier, gold)
        if args.require_agent_steps and not task[1] and not task[3].get("interactive"):
            raise ValueError("Agent training requires agent_steps or an interactive environment")
        example = next(encode_row(row, mode, tokenizer, limit, validation=validation))
        return [bind_task(example, row, task, tasks, domains, declared_tasks)]

    def encode_validation(row, split="validation"):
        from nanochat.training_routes.admission import validate_declared_split

        validate_declared_split(row, True)
        if reward_path:
            from nanochat.training_routes.admission import reward_question_key

            prompts = rlvr_messages(row) if mode == "rlvr" else row["prompt"]
            if (any(key.hex() in reward_prompts for key in questions(prompts))
                    or any(key.hex() in normalized_reward_prompts
                           for key in questions(prompts, key=reward_question_key))):
                raise ValueError("Online validation requires prompts unseen by the reward model")
        if guard:
            guard.check(row, True)
        elif document_guard:
            document_guard.check(row, True)
        register_agent(row, True)
        if mode == "cpt":
            return windows.encode(row, split, tokenizer, overlap, True)
        if mode == "rlvr":
            return encode_verified(row, validation=True)
        if mode == "dpo" and args.preference == "kto":
            from nanochat.training_routes.preference import encode_feedback_validation

            return encode_feedback_validation(row, tokenizer, limit)
        return encode_text(row, split, validation=True)

    val, val_identity = load_split("validation", encode_validation)
    replay, replay_val = None, None
    if mode == "cpt" and args.replay_validation:
        replay_val, replay_identity = load_split("replay_validation", partial(encode_validation, split="replay_validation"))
    if overlap and not overlap.held_out:
        parser.error("Overlap width exceeds all validation documents")
    from nanochat.training_routes.data_exposure import (
        PROTOCOL, TEST_ROLES, TRAIN_ROLES, checkpoint_history, check_sources, native_record,
        require_strict_history, require_test_independence, source_record,
    )

    strict = getattr(args, "strict_data_isolation", False) or os.getenv("NANOCHAT_STRICT_DATA_ISOLATION") == "1"
    history = checkpoint_history(source) if guard and args.data_guard != "off" else None
    if strict:
        require_strict_history(history)
    auxiliary_sources = []
    auxiliary_known = True
    protected_test = set()
    if history is not None:
        teachers = [meta for meta in [reference_meta, *(meta for meta, _ in extra_records)]
                    if meta is not None and meta.get("checkpoint_id") != source["checkpoint_id"]]
        for teacher in teachers:
            exposure = checkpoint_history(teacher)
            if strict:
                require_strict_history(exposure)
            auxiliary_known &= not exposure["unverified_checkpoints"]
            for item in exposure["sources"]:
                role = "TEACHER_TRAIN" if item["data_role"] in TRAIN_ROLES else item["data_role"]
                auxiliary_sources.append(source_record(item["path"], item["sha256"], role, item["mode"],
                                                       representation=item["representation"]))
        if reward_path:
            exposure = head.get("data_exposure", {})
            auxiliary_known &= exposure.get("protocol") == PROTOCOL and (not strict or exposure.get("strict") is True)
            auxiliary_sources.extend(exposure.get("sources", ()))
        history["sources"].extend(auxiliary_sources)
        check_sources((item for item in history["sources"] if item["data_role"] in TEST_ROLES),
                      protected_test, train=False)
        require_test_independence(guard.held_out, protected_test)
        check_sources(history["sources"], guard.held_out | protected_test, train=True)
        guard.held_out.update(protected_test)
        check_sources((item for item in history["sources"] if item["data_role"] not in TEST_ROLES),
                      guard.held_out, train=False)
    from nanochat.training_routes.continual import create
    continual = create(args.continual_config, model, tokenizer, mode, source, resume_meta,
                       guard.held_out if guard else None)
    if continual:
        check_stage_lr(args.lr, minimum_lr * continual.decay**continual.retries)
        continual_sources = []
        for domain in continual.contract["files"].values():
            for split, item in domain.items():
                role = "REPLAY_TRAIN" if split == "train" else "STAGE_VALIDATION"
                continual_sources.append(source_record(item["path"], item["sha256"], role, "cpt"))
        if protected_test:
            continual_selection = set()
            check_sources(continual_sources, continual_selection, train=False)
            require_test_independence(continual_selection, protected_test)
        auxiliary_sources.extend(continual_sources)
        auxiliary_known &= (continual.contract.get("teacher") or {}).get("checkpoint_id", source["checkpoint_id"]) == source["checkpoint_id"]
    if strict and not auxiliary_known:
        raise ValueError("Strict data isolation requires verified Reward and Replay teacher exposure")
    train, train_identity = load_split("train", encode)
    if mode == "cpt" and args.selection_manifest is not None:
        from nanochat.corpus.difference import bind_selection
        train_identity["selection"] = bind_selection(
            args.selection_manifest, train_identity, val_identity, windows.stats["train"], tokenizer_sha256(tokenizer))
    inputs = {"train": train_identity, "validation": val_identity}
    datasets = {"train": train}
    for name, _ in args.task:
        datasets[name], inputs[name] = load_split(name, partial(encode, split=name))
    if mode == "cpt":
        if args.replay:
            replay, inputs["replay"] = load_split("replay", partial(encode, split="replay"))
            datasets["replay"] = replay
        if args.replay_validation:
            inputs["replay_validation"] = replay_identity
    schedule = {}
    if args.sampling_schedule:
        schedule, inputs["schedule"] = sampling_schedule(args.sampling_schedule, datasets.keys(), args.steps)
        active = {name for names, weights in schedule.values() for name, weight in zip(names, weights) if weight > 0}
        if set(datasets) - active:
            parser.error(f"Sampling schedule never selects: {sorted(set(datasets) - active)}")
    training_hashes = {inputs[name]["sha256"] for name in datasets}
    if hasattr(args, "agent_input_hashes") and args.agent_input_hashes != {
            name: info["sha256"] for name, info in inputs.items()}:
        raise ValueError("Stage inputs differ from the reviewed agent pipeline manifest")
    if any(inputs[name]["sha256"] in training_hashes for name in ("validation", "replay_validation") if name in inputs):
        raise ValueError("A validation file is identical to a training file")

    prepare_datasets(datasets, (val, replay_val), args)
    token_means = {}
    if getattr(args, "token_weighted_sampling", False):
        if args.sampler != "fair" or fim:
            parser.error("--token-weighted-sampling requires --sampler=fair with FIM disabled")
        token_means = supervised_tokens_per_example(datasets)
        schedule = {
            step: (names, [weight / token_means[name] for name, weight in zip(names, weights)])
            for step, (names, weights) in schedule.items()
        }
    fraction = args.replay_fraction if replay is not None else 0.
    replay_weights = (1 - fraction, fraction)
    if token_means and replay is not None:
        replay_weights = ((1 - fraction) / token_means["train"], fraction / token_means["replay"])
    curriculum = None
    if hasattr(args, "agent_curriculum"):
        from nanochat.training_routes.agent_curriculum import AgentCurriculum
        if any("level" not in getattr(ex, "info", {}) for ex in val):
            raise ValueError("Agent promotion requires labeled dev examples")
        curriculum = AgentCurriculum(args.agent_curriculum, datasets)
    if extend or getattr(args, "require_full_length", False):
        check_extension_data(datasets, val, original_length, limit)
    fim_sources = set(getattr(args, "fim_source", None) or ("train",)) if fim else set()
    if fim:
        if not fim_sources <= datasets.keys() or not fim_sources:
            parser.error(f"FIM sources must name active CPT training inputs: {sorted(datasets)}")
        if not any(fim.eligible(example) for name in fim_sources for example in datasets[name]):
            parser.error("FIM needs a training window with three nonempty UTF-8 spans that fit the context")

    objective = make_objective(mode, model, None if mode == "rlvr" else reference, args, device)
    validation_objective = (make_objective(mode, model, None, args, device)
                            if mode == "cpt" and reference is not None else objective)

    def validation_metrics():
        metrics = {"validation": evaluate(val)}
        if replay_val is not None:
            metrics["replay_validation"] = evaluate(replay_val)
        return metrics

    def example_weight(example):
        if mode == "dpo":
            return 1
        labels = example[0][1]
        return len(labels) - labels.count(-100)

    from eval.stage_metrics import evaluate_stage
    evaluate = partial(evaluate_stage, model=model, mode=mode, validation_objective=validation_objective,
                       example_weight=example_weight, tokenizer=tokenizer, limit=limit, args=args,
                       rollout=rollout if mode == "rlvr" else None, tasks=tasks if mode == "rlvr" else None,
                       domains=domains if mode == "rlvr" and (args.joint_policy or evidence) else None)

    def checkpoint_identity(meta):
        directory = Path(meta["checkpoint_dir"])
        step = meta["step"]
        identity = {key: meta.get(key) for key in ("checkpoint_dir", "step", "checkpoint_id")}
        if not identity["checkpoint_id"]:
            with (directory / f"model_{step:06d}.pt").open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            identity["model_sha256"] = digest.hexdigest()
        return identity

    saved_execution = resume_meta["stage_training"]["settings"] if resume_meta is not None else None
    resolve_execution_args(args, saved=saved_execution)
    settings = stage_settings(args)
    # The resolved parent already has its own entry in the resume contract.
    settings.pop("source_checkpoint_id", None)
    if mode == "dpo" and args.preference == "kto":
        settings["preference_validation_version"] = 2
    if mode == "rlvr" and scorer is not None and not args.joint_policy:
        settings["verifier_signal_version"] = 2
    if token_means:
        settings["supervised_tokens_per_example"] = token_means
    if quant_schedule:
        settings["quantization"] = quant_schedule.config
    if mode == "rlvr":
        saved = resume_meta["stage_training"]["settings"] if resume_meta is not None else None
        args.legacy_group_rng = False
        if args.prefetch_groups:
            args.legacy_group_rng = bool(saved and saved.get("prefetch_groups")
                                         and "prefetch_rng_version" not in saved)
            if args.legacy_group_rng:
                print("Resuming legacy prefetched group RNG v1", flush=True)
            else:
                settings["prefetch_rng_version"] = 2
        if any(task[0] == "numeric_last" for task in tasks.values()):
            from eval.fixed_scoring import NUMERIC_LAST_RULE
            settings["numeric_last_rule"] = NUMERIC_LAST_RULE
    if mode == "rlvr":
        changed_temperature = (getattr(args, "temperature", 1.) != 1.
                               and args.advantage not in ("gspo", "ppo", "dapo"))
        if changed_temperature or (evidence is not None and plain_sequence_objective):
            settings["policy_objective_version"] = 3
        elif args.advantage == "ppo" and args.group_size > 1:
            settings["policy_objective_version"] = 4
        elif args.advantage in ("gspo", "ppo") or args.overlong_buffer:
            settings["policy_objective_version"] = 2
    if conditioned or cross_tokenizer:
        settings["distillation_format_version"] = 1
        settings["teacher_tokenizer_sha256"] = tokenizer_sha256(reference_tokenizer)
    if agent_versions or evidence:
        settings["agent_versions"] = dict(data=[list(v) for v in sorted(agent_versions)],
                                          identity=1, tools=2, reward=2, sampler=1)
    if continual:
        settings["continual_contract"] = continual.contract
    if reward_path:
        settings["reward_sha256"] = head_hash
    if extra_records:
        settings["extra_teachers"] = [dict(checkpoint_identity(meta), weight=weight)
                                      for meta, weight in extra_records]
    if fim:
        settings["fim_markers"] = list(MARKERS)
        settings["fim_source_policy_version"] = 2
        settings["fim_sources"] = sorted(fim_sources)
    binding = {
        "objective": getattr(args, "preference", mode) if mode != "distill" else ("logits_kd" if reference else "response_ce"),
        "source": checkpoint_identity(source),
        "reference": checkpoint_identity(reference_meta) if reference_meta else None,
        "inputs": inputs,
        "settings": settings,
        "optimizer": "Muon+AdamW",
    }
    local_exposure = {"protocol": PROTOCOL,
                      "complete": args.data_guard != "off" and auxiliary_known,
                      "sources": [native_record(name, row["path"], row["sha256"], mode)
                                  for name, row in inputs.items() if name != "schedule"] + auxiliary_sources}
    if strict:
        local_exposure["strict"] = True
        settings["strict_data_isolation"] = True
    if hasattr(args, "stage_kind"):
        from nanochat.training_ops.formal_registry import REGISTRY
        binding["stage_identity"] = REGISTRY[args.stage_kind].identity()
    if mode != "cpt":
        from scripts.chat_rl_state import stage_provenance
        binding["chat_binding"] = chat_resume_binding(tokenizer_sha256(tokenizer))
        provenance = stage_provenance(source, binding)
    from nanochat.common import portable_precision
    contract = {
        "version": 2,
        "training": binding,
        "precision": portable_precision(precision.as_dict()),
        "attention": {"requested": requested_backend, "policy": model.attention_backend,
                      "reference": reference_backend, "extra_teachers": extra_backends},
        "torch_version": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cpu_threads": torch.get_num_threads(),
    }
    if group.size > 1:
        contract["world_size"] = group.size
        contract["optimizer_state_layout"] = STAGE_OPTIMIZER_LAYOUT
        group.check_contract({**contract, "budget_enabled": budget_guard is not None,
                              "checkpoint_preflight": args.checkpoint_preflight})
    from nanochat.training_routes.parallel import shard_ffns, checkpoint_weights
    if args.ffn_sharding:
        if group.size != 1 or device.type != "cuda" or torch.cuda.device_count() < 2:
            raise ValueError("FFN sharding requires one process and at least two visible CUDA devices")
        devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
        contract["ffn_devices"] = [torch.cuda.get_device_name(d) for d in devices]
        shard_ffns(model, args.ffn_sharding, devices)
    cross_rank = getattr(args, "cross_rank_experts", False)
    if cross_rank:
        if (group.size < 2 or not model.config.experts or model.config.experts % group.size
                or args.sampler == "hard"):
            raise ValueError("Cross-rank CPT requires evenly distributed experts, or hard sampling")
        for block in model.transformer.h:
            if hasattr(block.mlp, "experts"):
                block.mlp.cross_rank = True
    from nanochat.gpt_compile import compiler_activity
    from nanochat.gpu_profiles.stage_graph import configure_stage_execution
    resolved_mode = configure_stage_execution(model, args, device, group.size)
    execution_record = model_execution(resolved_mode, saved=resume_meta)
    if getattr(model, "mtp_layer", None) is not None:
        # These objectives do not call the auxiliary decoder.
        model.mtp_layer.requires_grad_(False)
    if getattr(model, "control_embedding", None) is not None:
        # These objectives have no per-document compression controls.
        model.control_embedding.requires_grad_(False)
    trainable = model
    actor_critic = None
    if mode == "rlvr" and args.advantage == "ppo":
        from nanochat.training_routes.actor_critic import ActorCritic
        trainable = actor_critic = ActorCritic(model, device)
    optimizer = make_optimizer(trainable, args)
    shard_metadata = optimizer_shard_metadata(trainable, optimizer, group) if group.size > 1 else None
    for block in model.transformer.h:
        if hasattr(block.mlp, 'monitor'):
            block.mlp.monitor = True
    joint = None
    if mode == "rlvr" and args.joint_policy:
        from nanochat.training_routes.joint import JointControl
        joint = JointControl(datasets, args)
    retention = {}
    adaptive = getattr(args, "adaptive_tasks", False)
    success = {name: 0.5 for name in datasets}
    fair = FairSampler(args.seed) if args.sampler == "fair" else None
    completed = args.resume_step or 0
    controls = Controls(ops_config, mode, os.environ.get("NANOCHAT_BASE_DIR", args.output_dir),
                        group.rank, group.size, device, ops_started, resume_meta, checkpoint_dir=args.output_dir)
    if controls.timed:
        ops_flops = model.estimate_flops(sequence_len=limit)
        ops_samples = args.accumulation_steps * group.size * (args.group_size if mode == "rlvr" else 1)
        ops_tokens = ops_samples * limit * (2 if mode == "dpo" else getattr(args, "policy_epochs", 1))
        max_sample_multiplier = 1 + args.dynamic_retries if mode == "rlvr" else 1
    policy_budget = None
    if hasattr(args, "min_active_trajectories"):
        policy_budget = dict(planned_active_trajectories=args.min_active_trajectories,
                             sampled_trajectories=0, active_trajectories=0, policy_tokens=0,
                             optimizer_update_tokens=0, successful_updates=0, skipped_updates=0)
    exposure = None
    if mode == "cpt":
        primary_exposure = hasattr(args, "min_train_tokens") or extend or getattr(args, "require_full_length", False)
        exposure = Exposure(limit, domain_supervision=args.audit_domain_supervision,
                            primary=primary_exposure)
    if resume_meta is not None:
        # Keep this block rank-local. One shared error check covers the shard,
        # optional stage state, master weights and RNG before training resumes.
        with optimizer_restore_guard("Stage", checkpoint_id=resume_meta["checkpoint_id"]):
            if policy_budget is not None:
                previous = resume_meta["stage_training"].get("budget", {})
                if (set(previous) != set(policy_budget)
                        or previous["successful_updates"] != completed * args.policy_epochs
                        or previous["planned_active_trajectories"] != args.min_active_trajectories):
                    raise ValueError("Inconsistent RLVR budget on resume")
                policy_budget.update(previous)
            resume = resume_meta.get("stage_resume", {})
            expected = contract
            if mode == "rlvr":
                from nanochat.training_routes.stage_options import rollout_resume_settings
                previous_settings = rollout_resume_settings(settings, saved)
                expected = dict(contract, training=dict(binding, settings=previous_settings))
            from nanochat.checkpoint_execution import normalize_stage_contract, validate_training_execution
            validate_training_execution(resume_meta)
            saved_contract = normalize_stage_contract(resume.get("contract"))
            validate_stage_optimizer_layout(saved_contract, group.size)
            if isinstance(saved_contract, dict) and "attention" not in saved_contract:
                expected = {key: value for key, value in expected.items() if key != "attention"}
            if isinstance(saved_contract, dict):
                training = saved_contract.get("training")
                if isinstance(training, dict) and isinstance(training.get("settings"), dict):
                    saved_settings = training["settings"]
                    saved_rope = saved_settings.get("extension_rope")
                    if mode == "cpt" and (saved_rope == "auto" or (extend and saved_rope == "native")):
                        # Both old spellings select native RoPE. Compare without altering the checkpoint.
                        saved_settings = dict(saved_settings)
                        del saved_settings["extension_rope"]
                        saved_contract = dict(saved_contract, training=dict(training, settings=saved_settings))
                    if (expected_inputs is None and args.data_guard == "reject"
                            and "data_guard" not in saved_settings):
                        # Legacy standalone checkpoints omitted the old "off" default.
                        # The new preflight can reject leakage without changing accepted examples.
                        checked_settings = dict(expected["training"]["settings"])
                        checked_settings.pop("data_guard", None)
                        expected = dict(expected, training=dict(expected["training"], settings=checked_settings))
            if saved_contract != expected or resume.get("completed") != completed:
                raise ValueError("Resume contract differs from the requested checkpoint, data or training settings")
            state = load_optimizer_checkpoint(
                args.output_dir, completed, torch.device("cpu"), rank=group.rank,
                expected_checkpoint_id=resume_meta["checkpoint_id"], exact_resume=True,
            )
            if shard_metadata is not None and state.pop("stage_optimizer_shard", None) != shard_metadata:
                raise ValueError("Stage optimizer shard rank or parameter mapping differs from the checkpoint")
            rng_state = state.pop("stage_rng")
            if quant_schedule:
                quant_schedule.restore(state.pop("quantization"), completed)
            if evidence:
                evidence.state = state.pop("agent_audit")
                if evidence.state["updates"] != completed:
                    raise ValueError("Inconsistent Agent update counter on resume")
            if curriculum:
                curriculum.state = state.pop("agent_curriculum")
            if joint:
                joint.state = state.pop("joint_control")
            if args.retention_every:
                retention = state.pop("retention")
            if adaptive:
                success = state.pop("adaptive_success")
            if beta:
                beta = state.pop("rlvr_kl_coef")
            if actor_critic is not None:
                actor_critic.restore_critic(state)
            if exposure is not None:
                counters = state.pop("cpt_exposure", None)
                if getattr(args, "min_supervised_tokens", None) and (
                        not counters or counters.get("sequences") != completed * args.accumulation_steps):
                    raise ValueError("CPT budget counters inconsistent with completed updates")
                exposure = Exposure(limit, counters, domain_supervision=args.audit_domain_supervision,
                                    primary=primary_exposure)
            optimizer.load_state_dict(state, require_initialized=completed > 0)
            rng.setstate(rng_state["sampler"])
            if fair:
                fair.restore(rng_state["fair"])
            torch.set_rng_state(rng_state["cpu"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(rng_state["cuda"], device=device)
            before = resume_meta["stage_training"]["before"]
    else:
        before = validation_metrics()
        if args.retention_every:
            # Neither fewer ties nor a larger raw margin implies better retention.
            diagnostics = {"preference_margin", "preference_tie_rate", "preference_win_rate",
                           "preference_count", "preference_decisive_count"}
            retention = {split: {k: v for k, v in values.items()
                                 if k not in diagnostics and not k.startswith("kto_")}
                         for split, values in before.items()}
        print(json.dumps({"before": before}), flush=True)

    if exposure is not None:
        exposure.register(datasets)
    sampled_splits = []
    agent_draws = []
    # sampling_schedule requires strictly increasing phases beginning at 1.
    phase_starts = tuple(schedule)

    def sample(update, rng=rng, sampled_splits=sampled_splits, queue=fair):
        if schedule:
            start = phase_starts[bisect_right(phase_starts, update) - 1]
            active_tasks, weights = schedule[start]
            if joint:
                weights = [w*joint.weight(name) for name,w in zip(active_tasks,weights)]
            if adaptive:
                weights = [w * (1.5 - success[name]) for name, w in zip(active_tasks, weights)]
            if not queue:
                checked_weight_total(weights)
            if getattr(args, "agent_token_mixture", False):
                from nanochat.training_routes.agent_curriculum import least_served
                split = least_served(active_tasks, weights, evidence.provisional)
            else:
                split = queue.choose(active_tasks, weights) if queue else rng.choices(active_tasks, weights=weights, k=1)[0]
        elif queue:
            split = queue.choose(("train", "replay"), replay_weights)
        else:
            split = "replay" if replay is not None and rng.random() < args.replay_fraction else "train"
        dataset = datasets[split]
        if mode == "cpt" or adaptive or joint or evidence:
            sampled_splits.append(split)
        if curriculum:
            example, draw_info = curriculum.draw(split, dataset, rng, update)
            agent_draws.append(draw_info)
            return evidence.reserve(split, example) if getattr(args, "agent_token_mixture", False) else example
        if joint:
            cap = args.difficulty_start + (1-args.difficulty_start)*(update-1)/max(1,args.steps-1)
            return joint.draw(split, dataset, tasks, rng, cap)
        if mode == "rlvr" and args.difficulty_start < 1:
            return choose_difficulty(dataset, rng, tasks, update, args, difficulty_cache)
        example = (dataset[queue.index(split, len(dataset), group.rank, group.size)] if queue
                   else draw(dataset, rng, args, update, objective))
        if getattr(args, "agent_token_mixture", False):
            return evidence.reserve(split, example)
        if online:
            return sample_reply(model, tokenizer, list(example[0][0]), limit, rng, reference, ranking_weight,
                                max_tokens=args.online_max_tokens, attempts=args.online_attempts)
        if student_fraction and rng.random() < student_fraction:
            return sample_candidates(model, tokenizer, example, limit, rng, args, objective)
        return transform_for_source(fim, split, fim_sources, example, rng) if fim else example

    from nanochat.stage_prefetch import batches, pair_plan

    def offline_batches():
        # Only the consumer advances the RNG published in a checkpoint.
        producer_rng = random.Random(0)
        producer_rng.setstate(rng.getstate())
        queue = FairSampler(fair.seed, fair.snapshot()) if fair else None
        for index in range(completed + 1, args.steps + 1):
            splits = []
            items = [sample(index, producer_rng, splits, queue) for _ in range(args.accumulation_steps)]
            yield (items, splits, producer_rng.getstate(), queue.snapshot() if queue else None), tuple(map(pair_plan, items))

    future_batches = None
    if mode != "rlvr" and not (online or student_fraction or adaptive or joint or curriculum
                               or getattr(args, "agent_token_mixture", False) or args.sampler == "hard"):
        future_batches = batches(offline_batches(), device)
        resources.callback(future_batches.close)

    recorder = None
    run_identity = None

    def publish(update, metrics, *, probe=False):
        from nanochat.training_routes.decay import base_optimizer_lineage
        metadata = {
            "model_execution": execution_record,
            "compiler_activity": compiler_activity(),
            **controls.metadata(mark_save=not probe),
            **bind_model_config(model.config),
            **(base_optimizer_lineage(source) if mode == "cpt" else {}),
            **(continual.metadata() if continual else {}),
            "precision_policy": precision.as_dict(),
            "step": update,
            "stage_training": {**binding, "before": before, "after": metrics},
            "local_data_exposure": local_exposure,
            "stage_resume": {"contract": contract, "completed": update,
                             "rank_states": [{"rank": i} for i in range(group.size)]},
        }
        if args.retention_every:
            metadata["stage_training"]["retention_pending"] = metrics is None
        if run_identity is not None:
            metadata.update(run_identity=run_identity, run_status="complete" if update == args.steps else "in_progress")
        if fair:
            metadata["stage_training"]["fairness_per_rank"] = fair.report()
        if mode != "cpt":
            metadata["chat_protocol"] = chat_protocol_record()
            if provenance:
                metadata["stage_training"]["rl_provenance"] = provenance
        state = optimizer.state_dict()
        if shard_metadata is not None:
            state["stage_optimizer_shard"] = shard_metadata
        if quant_schedule:
            state["quantization"] = quant_schedule.state()
        if evidence:
            state["agent_audit"] = evidence.state
            metadata["stage_training"]["agent_audit"] = evidence.state
        if curriculum:
            state["agent_curriculum"] = curriculum.state
            metadata["stage_training"]["agent_curriculum"] = curriculum.state
        if policy_budget is not None:
            if update == args.steps and policy_budget["active_trajectories"] < args.min_active_trajectories:
                raise ValueError("Active RLVR trajectories below budget")
            metadata["stage_training"]["budget"] = policy_budget.copy()
        if joint:
            state["joint_control"] = joint.state
            metadata["stage_training"]["joint_control"] = joint.state
        if args.retention_every:
            state["retention"] = retention
            metadata["stage_training"]["retention_best"] = retention
        if adaptive:
            state["adaptive_success"] = success.copy()
        if beta:
            state["rlvr_kl_coef"] = beta
        if actor_critic is not None:
            # Keep inference checkpoints compatible with GPT. The stage shard binds
            # the value network to its optimizer moments and sampler state.
            state["rlvr_critic"] = actor_critic.critic.state_dict()
        if exposure is not None:
            summary = exposure.summary(group)
            # Effective tokens per update have no denominator at a fresh start.
            if update and hasattr(args, "min_supervised_tokens"):
                from nanochat.training_routes.exposure import supervision_report
                metadata["stage_training"]["budget"] = supervision_report(
                    summary, windows, fair, args, update, coverage=exposure.coverage)
            if (update == args.steps and (extend or getattr(args, "require_full_length", False))
                    and not summary["train_full_length_sequences"]):
                raise ValueError("No full-length primary training sequence consumed during context extension")
            metadata["stage_training"]["exposure"] = summary
            metadata["stage_training"]["corpus_windows"] = windows.stats
            state["cpt_exposure"] = exposure.counts.copy()
        state["stage_rng"] = {
            "sampler": rng.getstate(), "cpu": torch.get_rng_state(),
            **({"fair": fair.snapshot()} if fair else {}),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        weights = checkpoint_weights(model)
        if probe:
            from nanochat.training_routes.checkpoint_probe import probe_stage_checkpoint
            probe_stage_checkpoint(args.output_dir, update, weights, state, metadata, tokenizer, group)
        else:
            save_checkpoint(args.output_dir, update, weights, state, metadata,
                            rank=group.rank, tokenizer=tokenizer)
            if mode == "dpo":
                with optimizer_restore_guard("DPO checkpoint event"):
                    if recorder is not None:
                        recorder.log("checkpoint", step=update, status=metadata["run_status"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with nullcontext() if mode == "dpo" else group.lock(args.output_dir):
        steps = [int(path.stem[5:]) for path in args.output_dir.glob("meta_*.json")
                 if path.stem[5:].isdigit()]
        if max(steps, default=0) != completed or (not completed and steps):
            raise ValueError("Resume the latest published update or choose a new output directory")
        if args.checkpoint_preflight:
            publish(completed, None, probe=True)
            if group.rank == 0:
                print(json.dumps(dict(checkpoint_preflight="read_back", step=completed, ranks=group.size)), flush=True)
        if mode == "dpo":
            from nanochat.run_identity import RunRecorder
            from nanochat.run_manager import record_lock_owner
            with optimizer_restore_guard("DPO run record"):
                if group.rank == 0:
                    previous = (resume_meta or {}).get("run_identity") or {}
                    recorder = RunRecorder(
                        args.output_dir, mode, source_root=Path(__file__).resolve().parents[1],
                        run_id=previous.get("run_id"),
                        effective_config={"model_tag": args.output_dir.resolve().name,
                                          "model_config": bind_model_config(model.config)["model_config"],
                                          "num_iterations": args.steps},
                        data_fingerprints=inputs, tokenizer_sha256=tokenizer_sha256(tokenizer),
                        source_checkpoint=binding["source"],
                    )
                    resources.callback(recorder.close)
                    run_identity = {"run_id": recorder.run_id, "attempt_id": recorder.attempt_id}
                    record_lock_owner(args.output_dir, run_identity)
                    if resume_meta is not None:
                        recorder.log("resumed", step=completed, source_checkpoint=resume_meta["checkpoint_id"],
                                     run_identity_verified=selected_run is not None)
        if evidence:
            evidence.open_log(completed)
        signals = StopSignals()
        signals.install()
        try:
            model.train()
            last_saved_step = completed
            last_saved_at = time.monotonic()
            measure_updates = (mode == "cpt" and device.type == "cuda" and group.size == 1
                               and os.environ.get("NANOCHAT_MEASURE_CUDA") == "1")
            for update in range(completed + 1, args.steps + 1):
                step = update - 1
                if measure_updates:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    update_started = time.monotonic()
                    measured_loss = torch.zeros((), device=device, dtype=torch.float32)
                stopping, budget_stopped = stop_flags(
                    signals.requested,
                    budget_guard is not None and not budget_guard.can_start_step(args.budget_expected_step_seconds),
                    device=device, distributed=group.size > 1,
                )
                ops_step_start = time.monotonic() if controls.timed else None
                if not (stopping or budget_stopped) and controls.timed:
                    budget_stopped = not controls.reserve(ops_tokens * max_sample_multiplier,
                                                          ops_samples * max_sample_multiplier, ops_flops)
                if stopping or budget_stopped:
                    if step > last_saved_step:
                        publish(step, None)
                    controls.close()
                    print(json.dumps({"interrupted_at" if stopping else "budget_stopped_at": step}), flush=True)
                    raise SystemExit(130)
                if quant_schedule:
                    quant_schedule.begin(update)
                for group_params in optimizer.param_groups:
                    group_params["lr"] = step_lr(update)
                optimizer.zero_grad(set_to_none=True)
                sampled_splits.clear()
                agent_draws.clear()
                if evidence:
                    evidence.begin(update)
                if fair:
                    started_draw = time.monotonic()
                if args.sampler == "hard":
                    examples, weights, total_weight = hard_window(
                        sample, update, args.accumulation_steps, example_weight, group)
                elif future_batches is None:
                    examples = [sample(update) for _ in range(args.accumulation_steps)]
                else:
                    (examples, splits, sampler_state, queue_state), prepared = next(future_batches)
                    if fair:
                        fair.restore(queue_state)
                    sampled_splits.extend(splits)
                    rng.setstate(sampler_state)
                observed = []
                if mode == "rlvr" and advanced:
                    from nanochat.rollout.service import snapshot
                    with snapshot(model, tokenizer, args, update) as sampler:
                        beta, metrics = policy_update(
                            model, tokenizer, examples, rng, limit, args, scorer, tasks,
                            group, device, reference, beta, optimizer, observed if adaptive else None,
                            joint=joint, splits=sampled_splits, sampler=sampler,
                            continual=continual, evidence=evidence, actor_critic=actor_critic,
                            plain_sequence_objective=plain_sequence_objective)
                        if args.joint_rollout_audit:
                            metrics["policy_version"] = getattr(sampler, "version", f"{source['checkpoint_id']}:before-{update}")
                            metrics["rollout_rank"] = group.rank
                            metrics["reward_verifiers"] = sorted({task[0] for task in tasks.values()})
                    if not (joint and args.joint_rollout_audit):
                        print(json.dumps(dict(update=update, **metrics)), flush=True)
                elif mode == "rlvr":
                    active = hits = policy_tokens = 0
                    collect = partial(rollout, model, tokenizer, limit=limit, args=args, scorer=scorer)
                    invalid = None
                    try:
                        for batch, correct in stream_groups(
                                examples, collect, rng, args.prefetch_groups,
                                group_size=args.group_size, legacy_rng=args.legacy_group_rng):
                            hits += correct
                            if adaptive:
                                observed.append(correct / args.group_size)
                            if any(adv for _, adv in batch):
                                active += 1
                                if policy_budget is not None or controls.timed:
                                    policy_tokens += sum(t != -100 for (_, labels), adv in batch if adv for t in labels)
                                backward_group(model, batch, device, 1 / (group.size * len(examples)),
                                               active_only=args.rlvr_active_only,
                                               temperature=getattr(args, "temperature", 1.))
                    except InvalidReward as exc:
                        invalid = exc
                    active, hits, failures = group.totals((active, hits, invalid is not None))
                    if failures:
                        optimizer.zero_grad(set_to_none=True)
                        if group.size == 1:
                            raise invalid
                        raise ValueError("Invalid reward on at least one rank or invalid policy trajectory/loss") from invalid
                    if not active:
                        raise ValueError("No reward variation, refusing a zero-signal RLVR update")
                    if policy_budget is not None or controls.timed:
                        metrics = dict(active_groups=active, sampled_groups=group.size * len(examples),
                                       policy_tokens=group.total(policy_tokens))
                    if group.size > 1:
                        # Ranks with constant rewards must still join every gradient reduction.
                        for param in model.parameters():
                            if param.requires_grad and param.grad is None:
                                param.grad = torch.zeros_like(param)
                    print(json.dumps(dict(update=update, active_groups=active,
                                          verified_fraction=hits / (group.size * len(examples) * args.group_size))))
                else:
                    if args.sampler != "hard":
                        weights = [example_weight(example) for example in examples]
                        total_weight = group.total(sum(weights))
                    if total_weight <= 0:
                        raise ValueError(f"No supervised targets on update {update}")
                    # Hard/online examples must be selected with the current model.
                    if future_batches is None:
                        staged = batches(((i, pair_plan(ex)) for i, ex in enumerate(examples)), device)
                    else:
                        staged = enumerate(prepared)
                    for i, tensors in staged:
                        weight = weights[i]
                        loss, _ = objective(examples[i], tensors)
                        if group.total(not torch.isfinite(loss)):
                            raise ValueError(f"Nonfinite training loss on update {update}")
                        if evidence:
                            evidence.supervised(loss, weight / total_weight, examples[i])
                        if measure_updates:
                            measured_loss.add_(loss.detach().float(), alpha=weight / total_weight)
                        (loss * (weight / total_weight)).backward()
                if adaptive:
                    for name in sorted(success):
                        scores = [v for key, v in zip(sampled_splits, observed, strict=True) if key == name]
                        count = group.total(len(scores))
                        if count:
                            mean = group.sum_float(sum(scores, 0.0)) / count
                            success[name] = 0.9 * success[name] + 0.1 * mean
                if continual:
                    continual.mix(divisor=group.size)
                if cross_rank:
                    # Non-owner replicas contribute zero before the usual gradient sum.
                    for block in model.transformer.h:
                        if not hasattr(block.mlp, "experts"):
                            continue
                        for param in block.mlp.experts.parameters():
                            if param.grad is None:
                                param.grad = torch.zeros_like(param)
                def check_gradient(gradient_norm):
                    if evidence:
                        evidence.before_step(model, gradient_norm, step_lr(update), examples, sampled_splits)
                    if (mode == "rlvr" and (args.advantage in ("ppo", "gspo") or args.overlong_buffer)
                            and gradient_norm == 0):
                        raise ValueError("No policy gradient, refusing a zero-signal update")
                    if (conditioned or cross_tokenizer) and gradient_norm == 0:
                        raise ValueError("No distillation gradient; refusing a zero-signal update")
                step_options = prepare_stage_update(trainable, group, check_gradient)
                candidate = {}
                if continual:
                    if actor_critic is not None:
                        step_options["trainable"] = trainable
                    def additional_gate():
                        # Check against a copy. Rejected attempts must never tighten the baseline.
                        from nanochat.training_routes.joint import check_retention
                        candidate["after"] = validation_metrics()
                        candidate["best"] = {key:dict(value) for key,value in retention.items()}
                        return check_retention(candidate["best"], candidate["after"], args)
                    due = args.retention_every and (
                        update % args.retention_every == 0 or update == args.steps
                        or (args.save_every and update % args.save_every == 0))
                    continual.step(optimizer, extra=additional_gate if due else None, **step_options)
                    if due:
                        retention = candidate["best"]
                else:
                    optimizer.step(**step_options)
                if measure_updates:
                    torch.cuda.synchronize(device)
                    print(json.dumps({
                        "event": "update",
                        "step": update,
                        "valid_targets": int(total_weight),
                        "loss_per_target": measured_loss.item(),
                        "step_seconds": time.monotonic() - update_started,
                        "peak_allocated": torch.cuda.max_memory_allocated(device),
                        "peak_reserved": torch.cuda.max_memory_reserved(device),
                    }, allow_nan=False), flush=True)
                if mode == "rlvr" and joint and args.joint_rollout_audit:
                    for report in metrics["tasks"].values():
                        report["successful_updates"] = args.policy_epochs if report["active_groups"] else 0
                    print(json.dumps(dict(update=update, **metrics)), flush=True)
                if evidence:
                    evidence.commit()
                if curriculum:
                    curriculum.record(agent_draws, evidence.costs, evidence.failures)
                    curriculum.promote(update, validation_metrics)
                if model.config.experts and not continual:
                    from nanochat.training_routes.experts import finish_routing
                    routing = finish_routing(model, report=update == 1 or update % 100 == 0)
                    if routing and group.rank == 0:
                        print(json.dumps(dict(update=update, routing=routing)))
                if exposure is not None:
                    # CPT weights are integer target counts after sampling and
                    # FIM, before division by the global update denominator.
                    exposure.record(examples, fim=fim is not None, splits=sampled_splits,
                                    supervised_counts=weights)
                if controls.timed:
                    if mode == "rlvr":
                        # Sampled completion work has no fixed teacher-forced length.
                        samples = metrics["sampled_groups"] * args.group_size
                        consumed = (ops_tokens // ops_samples) * samples
                        targets = metrics["policy_tokens"] * getattr(args, "policy_epochs", 1)
                    else:
                        samples = ops_samples
                        consumed, targets = group.totals((
                            sum(len(ids) for ex in examples for ids, _ in ex),
                            sum(y != -100 for ex in examples for _, labels in ex for y in labels),
                        ))
                    controls.complete(time.monotonic()-ops_step_start, consumed, targets, samples, ops_flops)
                elif ops_config:
                    controls.progress()
                if policy_budget is not None:
                    # policy_update has already reduced the counters across ranks.
                    # Reuse of a rollout increases update work, never sample count.
                    policy_budget["sampled_trajectories"] += metrics["sampled_groups"] * args.group_size
                    policy_budget["active_trajectories"] += metrics["active_groups"] * args.group_size
                    policy_budget["policy_tokens"] += metrics["policy_tokens"]
                    policy_budget["optimizer_update_tokens"] += metrics["policy_tokens"] * args.policy_epochs
                    policy_budget["successful_updates"] += args.policy_epochs
                if fair and (update == 1 or update % 100 == 0 or update == args.steps):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed = max(time.monotonic() - started_draw, 1e-9)
                    print(json.dumps(dict(update=update, rank=group.rank, fairness=fair.report(),
                                          examples_per_second=len(examples) / elapsed)), flush=True)
                stopping = group.total(signals.requested)
                periodic_save = bool(args.save_every and update % args.save_every == 0)
                if not (stopping or periodic_save or update == args.steps):
                    periodic_save = checkpoint_timer_due_on_primary(
                        time.monotonic() - last_saved_at, args.save_every_seconds,
                        device=device, distributed=group.size > 1,
                    )
                after = candidate.get("after")
                if after:
                    print(json.dumps(dict(retention=after,update=update,failures=[])),flush=True)
                if not after and args.retention_every and (update % args.retention_every == 0 or update == args.steps
                                             or stopping or periodic_save):
                    from nanochat.training_routes.joint import check_retention
                    after = validation_metrics()
                    failures = check_retention(retention, after, args)
                    print(json.dumps(dict(retention=after, update=update, failures=failures)), flush=True)
                    if group.total(len(failures)):
                        raise ValueError("Retention check failed, preserving previous checkpoint")
                if update == args.steps:
                    after = after or validation_metrics()
                    publish(update, after)
                    print(json.dumps({"after": after}), flush=True)
                elif stopping or periodic_save:
                    publish(update, after)
                    last_saved_step = update
                    last_saved_at = time.monotonic()
                if stopping and update < args.steps:
                    controls.close()
                    print(json.dumps({"interrupted_at": update}), flush=True)
                    raise SystemExit(130)
            controls.close()
        finally:
            signals.restore()
