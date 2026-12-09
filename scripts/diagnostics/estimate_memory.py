"""
Estimate nanochat training/inference memory before launching a run.

The estimator is intentionally conservative: it is meant to catch obviously
oversized configurations and suggest smaller micro-batches, not replace a real
CUDA peak-memory profile.
"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nanochat.common import autodetect_device_type
from nanochat.memory_report import (
    DTYPE_BYTES,
    estimate_training_memory,
    parameter_counts,
    resolve_memory_preflight_gib,
    round_up,
)
from nanochat.model.gpt_components import swiglu_hidden_size
from nanochat.model.gpt_config import GPTConfig

CANDIDATE_PLAN_SCHEMA = "nanochat.architecture_candidate_plan.v1"
CANDIDATE_PLAN_KEYS = frozenset({"schema", "candidates", "max_stored_parameter_delta_fraction"})
CANDIDATE_KEYS = frozenset(
    {
        "name",
        "kv_heads",
        "gqa_group_size",
        "tie_embedding",
        "mlp_hidden_mult",
        "match_baseline_parameters",
    }
)
MAX_TRAINING_CANDIDATES = 2


def load_candidate_plan(path: str | Path) -> dict[str, Any]:
    plan_path = Path(path)
    if plan_path.is_symlink() or not plan_path.is_file():
        raise ValueError(f"candidate plan must be a regular non-symlink file: {plan_path}")
    raw = plan_path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid candidate plan {plan_path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != CANDIDATE_PLAN_SCHEMA:
        raise ValueError(f"candidate plan must use schema {CANDIDATE_PLAN_SCHEMA}")
    unknown_plan_fields = sorted(set(payload) - CANDIDATE_PLAN_KEYS)
    if unknown_plan_fields:
        raise ValueError(f"candidate plan has unknown fields: {', '.join(unknown_plan_fields)}")
    parameter_tolerance = payload.get("max_stored_parameter_delta_fraction")
    if parameter_tolerance is not None:
        if (
            isinstance(parameter_tolerance, bool)
            or not isinstance(parameter_tolerance, (int, float))
            or not math.isfinite(float(parameter_tolerance))
            or not 0.0 <= float(parameter_tolerance) <= 1.0
        ):
            raise ValueError(
                "max_stored_parameter_delta_fraction must be a finite number in [0, 1]"
            )
        parameter_tolerance = float(parameter_tolerance)
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate plan must contain a non-empty candidates list")
    if len(candidates) > MAX_TRAINING_CANDIDATES:
        raise ValueError(
            f"candidate plan contains {len(candidates)} entries; "
            f"at most {MAX_TRAINING_CANDIDATES} shortlisted training candidates are allowed"
        )
    normalized = []
    names = set()
    for index, candidate in enumerate(candidates):
        source = f"candidate[{index}]"
        if not isinstance(candidate, dict):
            raise ValueError(f"{source} must be an object")
        unknown = sorted(set(candidate) - CANDIDATE_KEYS)
        if unknown:
            raise ValueError(f"{source} has unknown fields: {', '.join(unknown)}")
        name = candidate.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{source}.name must be non-empty text")
        name = name.strip()
        if name in names:
            raise ValueError(f"duplicate candidate name: {name}")
        names.add(name)
        kv_heads = candidate.get("kv_heads", 0)
        gqa_group_size = candidate.get("gqa_group_size", 0)
        tie_embedding = candidate.get("tie_embedding", False)
        mlp_hidden_mult = candidate.get("mlp_hidden_mult")
        match_baseline_parameters = candidate.get("match_baseline_parameters", False)
        for field, value in (("kv_heads", kv_heads), ("gqa_group_size", gqa_group_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{source}.{field} must be a non-negative integer")
        if kv_heads and gqa_group_size:
            raise ValueError(f"{source} cannot set both kv_heads and gqa_group_size")
        if not isinstance(tie_embedding, bool):
            raise ValueError(f"{source}.tie_embedding must be a boolean")
        if mlp_hidden_mult is not None and (
            isinstance(mlp_hidden_mult, bool)
            or not isinstance(mlp_hidden_mult, (int, float))
            or not math.isfinite(float(mlp_hidden_mult))
            or float(mlp_hidden_mult) <= 0.0
        ):
            raise ValueError(f"{source}.mlp_hidden_mult must be a positive finite number")
        if not isinstance(match_baseline_parameters, bool):
            raise ValueError(f"{source}.match_baseline_parameters must be a boolean")
        if mlp_hidden_mult is not None and match_baseline_parameters:
            raise ValueError(
                f"{source} cannot set both mlp_hidden_mult and match_baseline_parameters"
            )
        if index == 0 and match_baseline_parameters:
            raise ValueError("candidate[0] is the baseline and cannot match itself")
        normalized.append(
            {
                "name": name,
                "kv_heads": kv_heads,
                "gqa_group_size": gqa_group_size,
                "tie_embedding": tie_embedding,
                "mlp_hidden_mult": (None if mlp_hidden_mult is None else float(mlp_hidden_mult)),
                "match_baseline_parameters": match_baseline_parameters,
            }
        )
    return {
        "schema": CANDIDATE_PLAN_SCHEMA,
        "path": str(plan_path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "max_stored_parameter_delta_fraction": parameter_tolerance,
        "candidates": normalized,
    }


def _parameter_matched_swiglu_multiplier(
    args: argparse.Namespace,
    target_parameters: int,
) -> dict[str, float | int]:
    """Resolve the nearest tensor-core-aligned SwiGLU width to ``target_parameters``."""
    config = build_config(args)
    if config.mlp_activation != "swiglu":
        raise ValueError("automatic parameter matching requires --mlp-activation=swiglu")
    current_hidden = swiglu_hidden_size(config.n_embd, config.mlp_hidden_mult)
    current_parameters = parameter_counts(config)["total"]
    parameters_per_hidden_unit = 3 * config.n_layer * config.n_embd
    ideal_hidden = current_hidden + (
        (int(target_parameters) - int(current_parameters)) / parameters_per_hidden_unit
    )
    center = max(64, int(round(ideal_hidden / 64.0)) * 64)
    widths = sorted({max(64, center + offset * 64) for offset in range(-2, 3)})
    best = None
    for hidden_size in widths:
        # The half-unit offset makes int(multiplier * d) resolve to the requested
        # width even when the division is not exactly representable in binary.
        multiplier = (hidden_size + 0.5) / config.n_embd
        candidate_args = argparse.Namespace(**vars(args))
        candidate_args.mlp_hidden_mult = multiplier
        candidate_config = build_config(candidate_args)
        resolved_hidden = swiglu_hidden_size(
            candidate_config.n_embd,
            candidate_config.mlp_hidden_mult,
        )
        if resolved_hidden != hidden_size:
            raise RuntimeError("failed to resolve an aligned SwiGLU hidden size")
        total = parameter_counts(candidate_config)["total"]
        score = (abs(total - target_parameters), hidden_size)
        if best is None or score < best[0]:
            best = (score, multiplier, hidden_size, total)
    if best is None:
        raise RuntimeError("failed to search a parameter-matched SwiGLU width")
    _score, multiplier, hidden_size, total = best
    return {
        "mlp_hidden_mult": multiplier,
        "mlp_hidden_size": hidden_size,
        "stored_parameters": total,
    }


def estimate_candidate_plan(
    args: argparse.Namespace,
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    reports = []
    baseline_parameters = None
    for candidate_index, candidate in enumerate(plan["candidates"]):
        candidate_args = argparse.Namespace(**vars(args))
        candidate_args.kv_heads = candidate["kv_heads"]
        candidate_args.gqa_group_size = candidate["gqa_group_size"]
        candidate_args.tie_embedding = candidate["tie_embedding"]
        if candidate["mlp_hidden_mult"] is not None:
            candidate_args.mlp_hidden_mult = candidate["mlp_hidden_mult"]
        matched_width = None
        if candidate["match_baseline_parameters"]:
            if baseline_parameters is None:
                raise RuntimeError("candidate parameter matching requires a resolved baseline")
            matched_width = _parameter_matched_swiglu_multiplier(
                candidate_args,
                baseline_parameters,
            )
            candidate_args.mlp_hidden_mult = matched_width["mlp_hidden_mult"]
        config = build_config(candidate_args)
        if (
            config.n_kv_head < 1
            or config.n_kv_head > config.n_head
            or config.n_head % config.n_kv_head != 0
        ):
            raise ValueError(
                f"candidate {candidate['name']!r}: KV heads must divide query heads and be <= query heads"
            )
        estimate = estimate_memory(candidate_args)
        stored_parameters = estimate["model_structure"]["stored_parameters"]
        if candidate_index == 0:
            baseline_parameters = stored_parameters
        parameter_delta = stored_parameters - baseline_parameters
        parameter_delta_fraction = parameter_delta / baseline_parameters
        resolved_architecture = {
            "kv_heads": candidate_args.kv_heads,
            "gqa_group_size": candidate_args.gqa_group_size,
            "tie_embedding": candidate_args.tie_embedding,
            "mlp_hidden_mult": candidate_args.mlp_hidden_mult,
            "mlp_hidden_size": swiglu_hidden_size(
                config.n_embd,
                config.mlp_hidden_mult,
            ),
        }
        tolerance = plan["max_stored_parameter_delta_fraction"]
        within_tolerance = None if tolerance is None else abs(parameter_delta_fraction) <= tolerance
        reports.append(
            {
                "name": candidate["name"],
                "architecture": candidate,
                "resolved_architecture": resolved_architecture,
                "automatic_parameter_match": matched_width,
                "comparison_to_baseline": {
                    "baseline": plan["candidates"][0]["name"],
                    "stored_parameter_delta": parameter_delta,
                    "stored_parameter_delta_fraction": parameter_delta_fraction,
                    "within_configured_tolerance": within_tolerance,
                },
                "estimate": estimate,
            }
        )
    tolerance = plan["max_stored_parameter_delta_fraction"]
    if tolerance is not None:
        failures = [
            report
            for report in reports[1:]
            if not report["comparison_to_baseline"]["within_configured_tolerance"]
        ]
        if failures:
            details = ", ".join(
                f"{report['name']}={report['comparison_to_baseline']['stored_parameter_delta_fraction']:+.3%}"
                for report in failures
            )
            raise ValueError(
                "candidate stored parameters exceed the configured baseline tolerance "
                f"({tolerance:.3%}): {details}"
            )
    return {
        "schema": "nanochat.architecture_candidate_estimates.v1",
        "report_kind": "memory_screened_training_shortlist",
        "training_candidate_limit": MAX_TRAINING_CANDIDATES,
        "candidate_count": len(reports),
        "parameter_match": {
            "baseline": reports[0]["name"],
            "max_stored_parameter_delta_fraction": tolerance,
            "all_candidates_within_tolerance": (
                None
                if tolerance is None
                else all(
                    report["comparison_to_baseline"]["within_configured_tolerance"]
                    for report in reports
                )
            ),
        },
        "plan": plan,
        "candidates": reports,
    }


def build_config(args):
    base_dim = args.depth * args.aspect_ratio
    model_dim = round_up(base_dim, args.head_dim)
    n_head = model_dim // args.head_dim
    if args.gqa_group_size:
        if args.kv_heads:
            raise ValueError("--kv-heads and --gqa-group-size are mutually exclusive")
        if args.gqa_group_size > n_head or n_head % args.gqa_group_size:
            raise ValueError(
                f"--gqa-group-size {args.gqa_group_size} must divide query heads {n_head}"
            )
        n_kv_head = n_head // args.gqa_group_size
    else:
        n_kv_head = args.kv_heads or n_head
    return GPTConfig(
        sequence_len=args.seq_len,
        vocab_size=args.vocab_size,
        n_layer=args.depth,
        n_head=n_head,
        n_kv_head=n_kv_head,
        n_embd=model_dim,
        mlp_activation=args.mlp_activation,
        mlp_hidden_mult=args.mlp_hidden_mult,
        norm_eps=args.norm_eps,
        rope_scaling=args.rope_scaling,
        rope_scale=args.rope_scale,
        attention_pattern=args.attention_pattern,
        local_attention_window=args.local_attention_window,
        global_attention_tokens=args.global_attention_tokens,
        tie_embedding=args.tie_embedding,
    )


def estimate_memory(args):
    config = build_config(args)
    if args.device_type == "auto":
        # Keep --json strictly machine-readable; the shared detector is normally chatty.
        output = io.StringIO() if getattr(args, "json", False) else None
        with contextlib.redirect_stdout(output) if output is not None else contextlib.nullcontext():
            device_type = autodetect_device_type()
    else:
        device_type = args.device_type
    gpu_memory_gib = resolve_memory_preflight_gib(
        args.gpu_memory_gib,
        device_type=device_type,
    )
    return estimate_training_memory(
        config,
        device_batch_size=args.device_batch_size,
        world_size=args.world_size,
        compute_dtype=args.dtype,
        activation_multiplier=args.activation_multiplier,
        activation_checkpointing=args.activation_checkpointing,
        muon_state_multiplier=args.muon_state_multiplier,
        loss_impl=args.loss_impl,
        loss_chunk_size=args.loss_chunk_size,
        valid_token_ratio=args.valid_token_ratio,
        inference_batch_size=args.inference_batch_size,
        inference_context=args.inference_context,
        runtime_overhead_gib=args.runtime_overhead_gib,
        gpu_memory_gib=gpu_memory_gib,
        optimizer_impl=args.optimizer_impl,
        distributed_backend=args.distributed_backend,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Estimate nanochat memory use before training/inference",
        epilog="Use 'a800-plan --help' for the A800 scratch-training memory plan.",
    )
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--aspect-ratio", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument(
        "--kv-heads", type=int, default=0, help="key/value heads; 0 follows query heads"
    )
    parser.add_argument(
        "--gqa-group-size",
        type=int,
        default=0,
        help="query heads per KV head; 0 disables this selector",
    )
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument(
        "--mlp-activation", type=str, default="swiglu", choices=["relu2", "gelu", "swiglu"]
    )
    parser.add_argument(
        "--mlp-hidden-mult",
        type=float,
        default=None,
        help="SwiGLU hidden width multiplier; omitted keeps 8/3",
    )
    parser.add_argument("--norm-eps", type=float, default=1e-6, help="RMSNorm epsilon")
    parser.add_argument("--rope-scaling", choices=["none", "linear"], default="none")
    parser.add_argument("--rope-scale", type=float, default=1.0)
    parser.add_argument(
        "--attention-pattern",
        choices=["full", "alternating_local_global", "local_global_tokens"],
        default="full",
    )
    parser.add_argument("--local-attention-window", type=int, default=0)
    parser.add_argument("--global-attention-tokens", type=int, default=0)
    parser.add_argument(
        "--tie-embedding",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="count shared input/output embedding storage once",
    )
    parser.add_argument("--device-batch-size", type=int, default=32)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--optimizer-impl", choices=["muon", "adamw"], default="muon")
    parser.add_argument(
        "--distributed-backend", choices=["replicated", "muon_zero2", "fsdp2"], default="muon_zero2"
    )
    parser.add_argument("--dtype", choices=sorted(DTYPE_BYTES), default="bf16")
    parser.add_argument(
        "--device-type",
        choices=["auto", "cuda", "cpu", "mps"],
        default="auto",
        help="device used to auto-resolve the memory budget",
    )
    parser.add_argument(
        "--gpu-memory-gib",
        type=float,
        default=None,
        help="per-GPU memory budget; omitted auto-detects 95%% on CUDA, 0 only reports",
    )
    parser.add_argument(
        "--fail-on-oom",
        action="store_true",
        help="return a failing status when the estimate exceeds the resolved GPU budget",
    )
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--activation-multiplier", type=float, default=12.0)
    parser.add_argument("--muon-state-multiplier", type=float, default=1.5)
    parser.add_argument(
        "--loss-impl",
        choices=[
            "full", "valid_only", "chunked", "chunked_valid_only",
            "chunked_global", "chunked_valid_only_global",
        ],
        default="full",
    )
    parser.add_argument("--loss-chunk-size", type=int, default=1024)
    parser.add_argument(
        "--valid-token-ratio",
        type=float,
        default=1.0,
        help="estimated non-ignored target fraction for valid-only losses",
    )
    parser.add_argument("--inference-batch-size", type=int, default=1)
    parser.add_argument("--inference-context", type=int, default=2048)
    parser.add_argument("--runtime-overhead-gib", type=float, default=1.0)
    parser.add_argument(
        "--candidate-plan",
        type=str,
        default="",
        help="JSON shortlist with at most two memory-screened training candidates",
    )
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "a800-plan":
        return a800_main(argv[1:])
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.depth < 1 or args.seq_len < 1 or args.device_batch_size < 1 or args.world_size < 1:
        parser.error("depth, seq-len, device-batch-size and world-size must be positive")
    if args.kv_heads < 0 or args.gqa_group_size < 0:
        parser.error("--kv-heads and --gqa-group-size must be non-negative")
    if args.kv_heads and args.gqa_group_size:
        parser.error("--kv-heads and --gqa-group-size are mutually exclusive")
    if (
        not math.isfinite(args.rope_scale)
        or args.rope_scale <= 0
        or (args.rope_scaling == "none" and args.rope_scale != 1.0)
    ):
        parser.error("--rope-scale must be positive and equal to 1.0 when --rope-scaling=none")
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
            "--local-attention-window must be positive for local attention patterns"
        )
    if args.attention_pattern == "full" and args.local_attention_window != 0:
        parser.error("--local-attention-window must be 0 for full attention")
    if args.attention_pattern == "full" and args.global_attention_tokens != 0:
        parser.error("--global-attention-tokens must be 0 for full attention")
    if args.attention_pattern == "alternating_local_global" and args.global_attention_tokens != 0:
        parser.error(
            "--global-attention-tokens is only valid with --attention-pattern=local_global_tokens"
        )
    if args.attention_pattern == "local_global_tokens" and args.global_attention_tokens < 1:
        parser.error(
            "--global-attention-tokens must be positive for local_global_tokens attention"
        )
    if args.loss_chunk_size < 1:
        parser.error("--loss-chunk-size must be positive")
    if not 0 <= args.valid_token_ratio <= 1:
        parser.error("--valid-token-ratio must be in [0, 1]")
    if args.candidate_plan:
        if args.kv_heads or args.gqa_group_size or args.tie_embedding:
            parser.error(
                "--candidate-plan cannot be combined with --kv-heads, "
                "--gqa-group-size or --tie-embedding"
            )
        try:
            plan = load_candidate_plan(args.candidate_plan)
            report = estimate_candidate_plan(args, plan)
        except ValueError as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(
                f"architecture shortlist: {report['candidate_count']}/"
                f"{report['training_candidate_limit']} candidates"
            )
            for candidate in report["candidates"]:
                structure = candidate["estimate"]["model_structure"]
                memory = candidate["estimate"]["memory_gib"]
                print(
                    f"  {candidate['name']}: heads={structure['attention_heads']}/"
                    f"{structure['kv_heads']} q/kv, tied={structure['tied_embeddings']}, "
                    f"train={memory['training_total_per_gpu']:.2f} GiB, "
                    f"inference={memory['inference_total_per_gpu']:.2f} GiB"
                )
        any_oom = any(
            candidate["estimate"]["fits_training"] is False for candidate in report["candidates"]
        )
        return 2 if args.fail_on_oom and any_oom else 0
    config = build_config(args)
    if (
        config.n_kv_head < 1
        or config.n_kv_head > config.n_head
        or config.n_head % config.n_kv_head != 0
    ):
        parser.error("--kv-heads must divide query heads and be <= query heads")
    report = estimate_memory(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        mem = report["memory_gib"]
        structure = report["model_structure"]
        print("nanochat memory estimate")
        print(
            "  model: "
            f"{structure['layers']} layers, hidden={structure['hidden_size']}, "
            f"heads={structure['attention_heads']}/{structure['kv_heads']} q/kv, "
            f"context={structure['context_length']}, "
            f"tied_embeddings={structure.get('tied_embeddings', False)}"
        )
        print(
            f"  parameter count: {structure['total_parameters']:,} stored/trainable; "
            f"{structure['inference_activated_parameters_per_token']:,} active during inference"
        )
        print(f"  batch/rank={args.device_batch_size} dtype={args.dtype}")
        print(f"  parameters: {mem['parameters']:.2f} GiB")
        print(f"  gradients: {mem['gradients']:.2f} GiB")
        print(f"  optimizer/rank: {mem['optimizer_per_gpu']:.2f} GiB")
        print(f"  activations: {mem['activations']:.2f} GiB")
        print(f"  optimizer workspace/rank: {mem['optimizer_workspace']:.2f} GiB")
        print(f"  FSDP collective workspace/rank: {mem['fsdp_collective_workspace']:.2f} GiB")
        print(f"  loss/logit workspace: {mem['logits']:.2f} GiB")
        print(f"  estimated training total/rank: {mem['training_total_per_gpu']:.2f} GiB")
        print(f"  estimated inference total/rank: {mem['inference_total_per_gpu']:.2f} GiB")
        if report["fits_training"] is not None:
            print(f"  fits training budget: {report['fits_training']}")
        for item in report["recommendations"]:
            print(f"  recommend: {item}")
    return 2 if args.fail_on_oom and report["fits_training"] is False else 0


A800_PLAN_SCHEMA = "nanochat.a800_qwen3_scratch_plan.v2"
DEFAULT_PLAN_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "a800_qwen3_scratch.example.json"
)


def _require_mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return value


def _require_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonnegative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a JSON boolean")
    return value


def _optional_float(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _require_positive_float(value: Any, *, name: str) -> float:
    result = _optional_float(value, name=name)
    if result is None:
        raise TypeError(f"{name} must be a number")
    return result


def _require_nonnegative_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _require_choice(value: Any, *, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of: {', '.join(choices)}")
    return value


def _repo_relative(path: str | Path) -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        return str(Path(path).resolve().relative_to(root))
    except ValueError:
        return str(path)


def load_plan(path: str | Path | None = None) -> dict[str, Any]:
    """Load and minimally validate an A800 scratch plan JSON file."""
    plan_path = DEFAULT_PLAN_PATH if path is None else Path(path)
    with plan_path.open("r", encoding="utf-8") as handle:
        plan = json.load(handle)
    plan = _require_mapping(plan, name="plan")
    if plan.get("schema") != A800_PLAN_SCHEMA:
        raise ValueError(f"unsupported plan schema {plan.get('schema')!r}; expected {A800_PLAN_SCHEMA}")
    if plan.get("evidence_level") != "analytical_memory_estimate_only":
        raise ValueError("plan.evidence_level must declare analytical_memory_estimate_only")
    if _require_bool(
        plan.get("measured_on_target_hardware"),
        name="plan.measured_on_target_hardware",
    ):
        raise ValueError("the bundled analytical plan cannot claim target-hardware measurement")
    if plan.get("horizon_evidence") != "explicit_heuristic_not_quality_validated":
        raise ValueError(
            "plan.horizon_evidence must declare explicit_heuristic_not_quality_validated"
        )
    _require_mapping(plan.get("hardware"), name="hardware")
    tokenizer = _require_mapping(plan.get("tokenizer"), name="tokenizer")
    if not isinstance(tokenizer.get("presets"), list) or not tokenizer["presets"]:
        raise ValueError("tokenizer.presets must be a non-empty list")
    if not isinstance(plan.get("models"), list) or not plan["models"]:
        raise ValueError("models must be a non-empty list")
    return plan


def model_to_gpt_config(model: dict[str, Any]) -> GPTConfig:
    """Build the exact GPTConfig described by a scratch-plan model entry."""
    model = _require_mapping(model, name="model")
    training = _require_mapping(model.get("training"), name="model.training")
    model_name = model.get("name", "<unnamed>")
    removed_fields = {
        "qk_scale",
        "hierarchical_chunk_size",
        "hierarchical_subchunk_size",
        "hierarchical_summary_tokens",
        "hierarchical_global_layers",
        "hierarchical_bridge_interval",
        "hierarchical_summary_topk",
        "hierarchical_short_context_bypass",
        "hierarchical_summary_temperature",
        "hierarchical_summary_distance_bias",
        "hierarchical_multiscale",
        "attention_register_tokens",
        "attention_register_temperature",
        "attention_register_init_scale",
    }
    present_removed_fields = sorted(removed_fields & set(model))
    if present_removed_fields:
        raise ValueError(
            f"{model_name} uses removed architecture fields: "
            + ", ".join(present_removed_fields)
        )
    rope_theta = _require_positive_float(
        model.get("rope_theta", 1000000.0),
        name=f"{model_name}.rope_theta",
    )
    rope_scale = _require_positive_float(
        model.get("rope_scale", 1.0),
        name=f"{model_name}.rope_scale",
    )
    activation_layers = training.get("activation_checkpointing_layers", [])
    if not isinstance(activation_layers, list):
        raise TypeError(f"{model_name}.training.activation_checkpointing_layers must be a list")
    activation_layers = tuple(
        _require_nonnegative_int(
            layer,
            name=f"{model_name}.training.activation_checkpointing_layers[{index}]",
        )
        for index, layer in enumerate(activation_layers)
    )
    cfg = GPTConfig(
        sequence_len=_require_positive_int(
            model.get("sequence_len"),
            name=f"{model.get('name', '<unnamed>')}.sequence_len",
        ),
        vocab_size=_require_positive_int(
            model.get("vocab_size"),
            name=f"{model.get('name', '<unnamed>')}.vocab_size",
        ),
        n_layer=_require_positive_int(
            model.get("n_layer"),
            name=f"{model.get('name', '<unnamed>')}.n_layer",
        ),
        n_head=_require_positive_int(
            model.get("n_head"),
            name=f"{model.get('name', '<unnamed>')}.n_head",
        ),
        n_kv_head=_require_positive_int(
            model.get("n_kv_head"),
            name=f"{model.get('name', '<unnamed>')}.n_kv_head",
        ),
        n_embd=_require_positive_int(
            model.get("n_embd"),
            name=f"{model.get('name', '<unnamed>')}.n_embd",
        ),
        qk_norm=_require_bool(
            model.get("qk_norm", True),
            name=f"{model.get('name', '<unnamed>')}.qk_norm",
        ),
        mlp_activation=str(model.get("mlp_activation", "swiglu")),
        mlp_hidden_mult=_optional_float(
            model.get("mlp_hidden_mult"),
            name=f"{model.get('name', '<unnamed>')}.mlp_hidden_mult",
        ),
        tie_embedding=_require_bool(
            model.get("tie_embedding", False),
            name=f"{model.get('name', '<unnamed>')}.tie_embedding",
        ),
        lm_head_bias=_require_bool(
            model.get("lm_head_bias", False),
            name=f"{model.get('name', '<unnamed>')}.lm_head_bias",
        ),
        norm_eps=_require_positive_float(
            model.get("norm_eps", 1e-6),
            name=f"{model.get('name', '<unnamed>')}.norm_eps",
        ),
        rope_theta=rope_theta,
        rope_scaling=str(model.get("rope_scaling", "none")),
        rope_scale=rope_scale,
        attention_pattern=str(model.get("attention_pattern", "full")),
        local_attention_window=_require_nonnegative_int(
            model.get("local_attention_window", 0),
            name=f"{model_name}.local_attention_window",
        ),
        global_attention_tokens=_require_nonnegative_int(
            model.get("global_attention_tokens", 0),
            name=f"{model_name}.global_attention_tokens",
        ),
        residual_init=str(model.get("residual_init", "standard")),
        qkv_fusion=_require_bool(
            model.get("qkv_fusion", False),
            name=f"{model_name}.qkv_fusion",
        ),
        activation_checkpointing_mode=str(training.get("activation_checkpointing_mode", "full")),
        activation_checkpointing_interval=_require_positive_int(
            training.get("activation_checkpointing_interval", 1),
            name=f"{model_name}.training.activation_checkpointing_interval",
        ),
        activation_checkpointing_layers=activation_layers,
    )
    cfg.validate()
    head_dim = cfg.n_embd // cfg.n_head
    expected_head_dim = model.get("head_dim")
    if expected_head_dim is not None:
        expected_head_dim = _require_positive_int(
            expected_head_dim,
            name=f"{model_name}.head_dim",
        )
    if expected_head_dim is not None and expected_head_dim != head_dim:
        raise ValueError(
            f"{model.get('name', '<unnamed>')}.head_dim={expected_head_dim} "
            f"does not match nanochat-derived head_dim={head_dim}"
        )
    return cfg


def base_train_aspect_ratio(*, n_layer: int, n_embd: int, head_dim: int) -> int:
    """Find an integer aspect ratio that makes base_train resolve n_embd exactly."""
    n_layer = _require_positive_int(n_layer, name="n_layer")
    n_embd = _require_positive_int(n_embd, name="n_embd")
    head_dim = _require_positive_int(head_dim, name="head_dim")
    for aspect_ratio in range(1, n_embd + 1):
        resolved = ((n_layer * aspect_ratio + head_dim - 1) // head_dim) * head_dim
        if resolved == n_embd:
            return aspect_ratio
    raise ValueError(
        f"cannot express hidden size {n_embd} with depth={n_layer} and head_dim={head_dim}"
    )


def build_base_train_args(model: dict[str, Any]) -> list[str]:
    """Return a launch argument list for scripts.base_train."""
    cfg = model_to_gpt_config(model)
    training = _require_mapping(model.get("training"), name="model.training")
    head_dim = cfg.n_embd // cfg.n_head
    aspect_ratio = base_train_aspect_ratio(
        n_layer=cfg.n_layer,
        n_embd=cfg.n_embd,
        head_dim=head_dim,
    )
    optimizer_impl = _require_choice(
        training.get("optimizer_impl", "muon"),
        name="optimizer_impl",
        choices=("muon", "adamw"),
    )
    hardware_preset = _require_choice(
        training.get("hardware_preset", "a800"),
        name="hardware_preset",
        choices=("off", "auto", "a800", "a100"),
    )
    attention_backend = _require_choice(
        training.get("attention_backend", "sdpa"),
        name="attention_backend",
        choices=("sdpa", "fa2"),
    )
    distributed_backend = _require_choice(
        training.get("base_train_distributed_backend", "legacy"),
        name="base_train_distributed_backend",
        choices=("legacy", "fsdp2"),
    )
    loss_impl = _require_choice(
        training.get("loss_impl", "chunked"),
        name="loss_impl",
        choices=("full", "chunked", "chunked_global", "liger_fused"),
    )
    if distributed_backend == "fsdp2" and optimizer_impl != "adamw":
        raise ValueError("base_train fsdp2 plans require optimizer_impl='adamw'")
    if cfg.tie_embedding and optimizer_impl != "adamw":
        raise ValueError("tie_embedding plans require optimizer_impl='adamw'")
    if cfg.qkv_fusion and optimizer_impl != "adamw":
        raise ValueError("qkv_fusion plans require optimizer_impl='adamw'")
    memory_preflight_gib = _require_nonnegative_float(
        training.get("memory_preflight_gib", 76.0),
        name="memory_preflight_gib",
    )
    runtime_overhead_gib = _require_nonnegative_float(
        training.get("runtime_overhead_gib", 4.0),
        name="runtime_overhead_gib",
    )
    args = [
        "python",
        "-m",
        "scripts.base.base_train",
        "--device-type",
        "cuda",
        "--attention-backend",
        attention_backend,
        "--hardware-preset",
        hardware_preset,
        "--distributed-backend",
        distributed_backend,
        "--depth",
        str(cfg.n_layer),
        "--aspect-ratio",
        str(aspect_ratio),
        "--head-dim",
        str(head_dim),
        "--kv-heads",
        str(cfg.n_kv_head),
        "--max-seq-len",
        str(cfg.sequence_len),
        "--norm-eps",
        str(cfg.norm_eps),
        "--rope-theta",
        str(cfg.rope_theta),
        "--rope-scaling",
        cfg.rope_scaling,
        "--rope-scale",
        str(cfg.rope_scale),
        "--attention-pattern",
        cfg.attention_pattern,
        "--local-attention-window",
        str(cfg.local_attention_window),
        "--global-attention-tokens",
        str(cfg.global_attention_tokens),
        "--mlp-activation",
        cfg.mlp_activation,
        "--optimizer-impl",
        optimizer_impl,
        "--device-batch-size",
        str(_require_positive_int(training.get("device_batch_size"), name="device_batch_size")),
        "--total-batch-size",
        str(_require_positive_int(training.get("total_batch_size"), name="total_batch_size")),
        "--activation-checkpointing-mode",
        cfg.activation_checkpointing_mode,
        "--loss-impl",
        loss_impl,
        "--loss-chunk-size",
        str(_require_positive_int(training.get("loss_chunk_size", 1024), name="loss_chunk_size")),
        "--memory-preflight-gib",
        str(memory_preflight_gib),
        "--memory-runtime-overhead-gib",
        str(runtime_overhead_gib),
        "--model-tag",
        str(model.get("name", "a800_scratch")),
    ]
    horizon_fields = tuple(
        name
        for name in ("num_iterations", "target_flops", "target_tokens_per_param")
        if training.get(name) is not None
    )
    if len(horizon_fields) != 1:
        raise ValueError(
            f"{model.get('name', '<unnamed>')}.training must set exactly one explicit "
            "horizon: num_iterations, target_flops, or target_tokens_per_param"
        )
    horizon_name = horizon_fields[0]
    if horizon_name == "num_iterations":
        horizon_value: int | float = _require_positive_int(
            training[horizon_name],
            name=f"{model.get('name', '<unnamed>')}.training.{horizon_name}",
        )
    else:
        horizon_value = _require_positive_float(
            training[horizon_name],
            name=f"{model.get('name', '<unnamed>')}.training.{horizon_name}",
    )
    args.extend(["--" + horizon_name.replace("_", "-"), str(horizon_value)])
    args.append("--qk-norm" if cfg.qk_norm else "--no-qk-norm")
    args.append("--tie-embedding" if cfg.tie_embedding else "--no-tie-embedding")
    args.append("--lm-head-bias" if cfg.lm_head_bias else "--no-lm-head-bias")
    args.append("--qkv-fusion" if cfg.qkv_fusion else "--no-qkv-fusion")
    args.extend(["--residual-init", cfg.residual_init])
    if cfg.mlp_hidden_mult is not None:
        args.extend(["--mlp-hidden-mult", str(cfg.mlp_hidden_mult)])
    if cfg.activation_checkpointing_mode == "selective":
        args.extend(
            [
                "--activation-checkpointing-interval",
                str(cfg.activation_checkpointing_interval),
            ]
        )
        if cfg.activation_checkpointing_layers:
            args.extend(
                [
                    "--activation-checkpointing-layers",
                    ",".join(str(layer) for layer in cfg.activation_checkpointing_layers),
                ]
            )
    if optimizer_impl == "adamw":
        adamw_lr = _optional_float(training.get("adamw_lr"), name="adamw_lr")
        if adamw_lr is None:
            raise ValueError("adamw presets must set training.adamw_lr")
        args.extend(["--adamw-lr", str(adamw_lr)])
        adamw_fused = _require_choice(
            training.get("adamw_fused", "off"),
            name="adamw_fused",
            choices=("off", "on", "auto"),
        )
        args.extend(["--adamw-fused", adamw_fused])
    elif "adamw_lr" in training or "adamw_fused" in training:
        raise ValueError("Muon plans cannot set adamw_lr or adamw_fused")
    return args


def estimate_model(
    plan: dict[str, Any],
    model: dict[str, Any],
    *,
    gpu_memory_gib: float | None = None,
) -> dict[str, Any]:
    """Return an analytical memory estimate, not a hardware benchmark."""
    cfg = model_to_gpt_config(model)
    training = _require_mapping(model.get("training"), name="model.training")
    hardware = _require_mapping(plan.get("hardware"), name="hardware")
    budget = _require_positive_float(
        hardware.get("single_gpu_budget_gib", 76.0)
        if gpu_memory_gib is None
        else gpu_memory_gib,
        name="gpu_memory_gib",
    )
    activation_mode = _require_choice(
        training.get("activation_checkpointing_mode", "full"),
        name="activation_checkpointing_mode",
        choices=("none", "full", "selective"),
    )
    memory_backend = _require_choice(
        training.get("memory_distributed_backend", "replicated"),
        name="memory_distributed_backend",
        choices=("replicated", "muon_zero2", "fsdp2"),
    )
    optimizer_impl = _require_choice(
        training.get("optimizer_impl", "muon"),
        name="optimizer_impl",
        choices=("muon", "adamw"),
    )
    report = estimate_training_memory(
        cfg,
        device_batch_size=_require_positive_int(
            training.get("device_batch_size"),
            name=f"{model.get('name', '<unnamed>')}.training.device_batch_size",
        ),
        world_size=1,
        compute_dtype=str(training.get("dtype", "bf16")),
        activation_checkpointing=activation_mode != "none",
        activation_checkpointing_fraction=1.0 if activation_mode == "full" else None,
        loss_impl=str(training.get("loss_impl", "chunked")),
        loss_chunk_size=_require_positive_int(
            training.get("loss_chunk_size", 1024),
            name=f"{model.get('name', '<unnamed>')}.training.loss_chunk_size",
        ),
        runtime_overhead_gib=_require_nonnegative_float(
            training.get(
                "runtime_overhead_gib",
                hardware.get("runtime_overhead_gib", 4.0),
            ),
            name="runtime_overhead_gib",
        ),
        gpu_memory_gib=budget,
        optimizer_impl=optimizer_impl,
        distributed_backend=memory_backend,
    )
    counts = parameter_counts(cfg)
    return {
        "name": model.get("name"),
        "evidence_level": "analytical_memory_estimate_only",
        "measured_on_target_hardware": False,
        "tier": model.get("tier"),
        "recommendation": model.get("recommendation"),
        "tokenizer_preset": model.get("tokenizer_preset"),
        "nanochat_exact": _require_bool(
            model.get("nanochat_exact", True),
            name=f"{model.get('name', '<unnamed>')}.nanochat_exact",
        ),
        "qwen3_reference": model.get("qwen3_reference"),
        "head_dim": cfg.n_embd // cfg.n_head,
        "gqa_group_size": cfg.n_head // cfg.n_kv_head,
        "parameter_count": counts["total"],
        "parameter_b": counts["total"] / 1_000_000_000,
        "fits_training": report["fits_training"],
        "training_gib": report["memory_gib"]["training_total_per_gpu"],
        "base_train_args": (base_train_args := build_base_train_args(model)),
        "base_train_command": shlex.join(base_train_args),
        "estimate": report,
    }


def estimate_plan(
    plan: dict[str, Any],
    *,
    include_upper: bool = True,
    gpu_memory_gib: float | None = None,
) -> list[dict[str, Any]]:
    _require_bool(include_upper, name="include_upper")
    estimates = []
    for model in plan["models"]:
        if not _require_bool(
            model.get("scratch_feasible", True),
            name=f"{model.get('name', '<unnamed>')}.scratch_feasible",
        ):
            continue
        if not include_upper and model.get("tier") == "upper":
            continue
        estimates.append(estimate_model(plan, model, gpu_memory_gib=gpu_memory_gib))
    return estimates


def render_markdown_table(estimates: list[dict[str, Any]]) -> str:
    lines = [
        "| preset | params | tokenizer | L | d_model | heads q/kv | seq | batch | opt | estimated GiB | estimated fit |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for item in estimates:
        cfg = item["estimate"]["config"]
        inputs = item["estimate"]["inputs"]
        lines.append(
            "| {name} | {params:.2f}B | {tok} | {layers} | {hidden} | "
            "{heads}/{kv} | {seq} | {batch} | {opt} | {gib:.2f} | {fit} |".format(
                name=item["name"],
                params=item["parameter_b"],
                tok=item["tokenizer_preset"],
                layers=cfg["n_layer"],
                hidden=cfg["n_embd"],
                heads=cfg["n_head"],
                kv=cfg["n_kv_head"],
                seq=cfg["sequence_len"],
                batch=inputs["device_batch_size"],
                opt=inputs["optimizer_impl"],
                gib=item["training_gib"],
                fit="yes" if item["fits_training"] else "no",
            )
        )
    return "\n".join(lines)


def build_a800_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate analytical A800 scratch-memory candidates; this does not benchmark training"
    )
    parser.add_argument("--plan", default=str(DEFAULT_PLAN_PATH))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-upper", action="store_true", help="hide tight upper-limit presets")
    parser.add_argument("--gpu-memory-gib", type=float, default=None)
    return parser


def a800_main(argv: list[str] | None = None) -> int:
    args = build_a800_arg_parser().parse_args(argv)
    plan = load_plan(args.plan)
    estimates = estimate_plan(
        plan,
        include_upper=not args.no_upper,
        gpu_memory_gib=args.gpu_memory_gib,
    )
    if args.json:
        print(json.dumps(estimates, indent=2, sort_keys=True))
    else:
        print(render_markdown_table(estimates))
        print()
        print(f"plan: {_repo_relative(args.plan)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
