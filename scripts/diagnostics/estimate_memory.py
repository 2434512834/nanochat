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
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nanochat.common import autodetect_device_type
from nanochat.model.gpt_components import swiglu_hidden_size
from nanochat.model.gpt_config import GPTConfig
from nanochat.memory_report import (
    DTYPE_BYTES,
    estimate_training_memory,
    parameter_counts,
    resolve_memory_preflight_gib,
    round_up,
)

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
        description="Estimate nanochat memory use before training/inference"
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
        choices=["full", "valid_only", "chunked", "chunked_valid_only"],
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


if __name__ == "__main__":
    raise SystemExit(main())
