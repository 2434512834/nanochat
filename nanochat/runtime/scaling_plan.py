"""Authenticated scaling-law command plans and result aggregation.

The planner is deliberately non-executing.  It binds every run to exact model,
optimizer, tokenizer and data identities, then emits commands whose generated
launcher remains a dry run unless ``SCALING_EXECUTE=1`` is set explicitly.
Result aggregation consumes a separate, contract-bound JSONL file; a command
plan is never interpreted as evidence that training happened. Completed rows
can be derived from stable BASE profile snapshots with
``scaling_result_from_profile``.
"""

from __future__ import annotations

import math
import re
import shlex
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from nanochat.data_loaders.base_data_mix import load_base_data_mix
from nanochat.data_quality.data_catalog import (
    governance_catalog_binding,
    load_verified_data_catalog_snapshot,
)
from nanochat.fingerprints import (
    canonical_json_sha256,
    is_sha256_fingerprint,
    require_unchanged_file_snapshot,
    resolve_tokenizer_generation,
    snapshot_tokenizer_sidecars,
    tokenizer_artifact_fingerprint,
)
from nanochat.model.gpt_config import GPTConfig, resolve_padded_vocab_size
from nanochat.memory_report import parameter_counts
from tasks.p0_contract import load_verified_data_audit_snapshot
from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir, resolve_tokenizer_dir
from nanochat.runtime.training_contract import validate_training_contract_integrity

SCALING_CONFIG_SCHEMA = "nanochat.scaling_law_config.v1"
SCALING_PLAN_SCHEMA = "nanochat.scaling_plan.v1"
SCALING_RESULT_SCHEMA = "nanochat.scaling_result.v1"
SCALING_AGGREGATE_SCHEMA = "nanochat.scaling_aggregate.v1"

_SAFE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_BOUND_EXTRA_FLAGS = frozenset(
    {
        "--seed",
        "--depth",
        "--aspect-ratio",
        "--head-dim",
        "--kv-heads",
        "--gqa-group-size",
        "--max-seq-len",
        "--norm-eps",
        "--rope-theta",
        "--rope-scaling",
        "--rope-scale",
        "--attention-pattern",
        "--local-attention-window",
        "--global-attention-tokens",
        "--hierarchical-chunk-size",
        "--hierarchical-subchunk-size",
        "--hierarchical-summary-tokens",
        "--hierarchical-global-layers",
        "--hierarchical-bridge-interval",
        "--hierarchical-summary-topk",
        "--hierarchical-short-context-bypass",
        "--hierarchical-summary-temperature",
        "--hierarchical-summary-distance-bias",
        "--hierarchical-multiscale",
        "--no-hierarchical-multiscale",
        "--attention-register-tokens",
        "--attention-register-temperature",
        "--attention-register-init-scale",
        "--qk-norm",
        "--no-qk-norm",
        "--qk-scale",
        "--mlp-activation",
        "--mlp-hidden-mult",
        "--tie-embedding",
        "--no-tie-embedding",
        "--lm-head-bias",
        "--no-lm-head-bias",
        "--qkv-fusion",
        "--no-qkv-fusion",
        "--residual-init",
        "--num-iterations",
        "--target-flops",
        "--target-tokens-per-param",
        "--optimizer-impl",
        "--adamw-lr",
        "--adamw-fused",
        "--adamw-embedding-weight-decay",
        "--adamw-lm-head-weight-decay",
        "--adamw-norm-weight-decay",
        "--adamw-bias-weight-decay",
        "--adamw-matrix-weight-decay",
        "--embedding-lr",
        "--unembedding-lr",
        "--matrix-lr",
        "--weight-decay",
        "--grad-clip-norm",
        "--device-batch-size",
        "--total-batch-size",
        "--batch-size-schedule",
        "--device-type",
        "--hardware-preset",
        "--compile",
        "--no-compile",
        "--eval-every",
        "--eval-tokens",
        "--save-every",
        "--core-metric-every",
        "--data-dir",
        "--data-audit-report",
        "--data-mix-config",
        "--data-catalog",
        "--data-catalog-root",
        "--allow-unaudited-data",
        "--model-tag",
        "--run",
        "--profile-jsonl",
        "--distributed-backend",
        "--resume-from-step",
        "--resume-latest",
        "--resume-best",
    }
)

# Two-sided 95% Student-t critical values for df=1..30.  Larger samples use
# the normal approximation; scaling experiments normally have only 2-10 seeds.
_T95 = (
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return dict(value)


def _reject_unknown(mapping: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unsupported fields: {', '.join(unknown)}")


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


def _safe_name(value: object, name: str) -> str:
    value = _text(value, name)
    if _SAFE_NAME_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must match {_SAFE_NAME_RE.pattern!r}")
    return value


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a JSON boolean")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _minus_one_or_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be -1 or a positive integer")
    if value == 0 or value < -1:
        raise ValueError(f"{name} must be -1 or a positive integer")
    return value


def _finite_float(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        suffix = "" if minimum is None else f" >= {minimum:g}"
        raise ValueError(f"{name} must be finite{suffix}")
    return result


def _positive_float(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _choice(value: object, name: str, choices: set[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of: {', '.join(sorted(choices))}")
    return value


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _external_directory(value: object, name: str) -> str:
    path = Path(_text(value, name)).expanduser().resolve(strict=False)
    repo_root = Path(__file__).resolve().parents[2]
    if path == repo_root or _is_within(path, repo_root):
        raise ValueError(f"{name} must be outside the source repository: {repo_root}")
    return str(path)


def _external_lexical_path(value: object, name: str) -> str:
    """Return an absolute path without erasing symlinks before a strict loader sees it."""
    lexical = Path(_text(value, name)).expanduser().absolute()
    resolved = lexical.resolve(strict=False)
    repo_root = Path(__file__).resolve().parents[2]
    if resolved == repo_root or _is_within(resolved, repo_root):
        raise ValueError(f"{name} must be outside the source repository: {repo_root}")
    return str(lexical)


def _expected_fingerprint(actual: str | None, expected: object, name: str) -> None:
    if expected is None:
        return
    if not is_sha256_fingerprint(expected):
        raise ValueError(f"{name} must be a lowercase, prefixed SHA-256 digest")
    if actual != expected:
        raise ValueError(f"{name} mismatch: expected={expected}, actual={actual}")


def _normalize_seeds(value: object) -> list[int]:
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError("seeds must contain at least two integers")
    seeds = [_nonnegative_int(seed, f"seeds[{index}]") for index, seed in enumerate(value)]
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must not contain duplicates")
    return seeds


def _normalize_budgets(value: object, *, total_batch_size: int) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError("budgets must be a non-empty list")
    budgets = []
    names = set()
    modes = set()
    for index, raw in enumerate(value):
        budget = _mapping(raw, f"budgets[{index}]")
        _reject_unknown(
            budget,
            {"name", "mode", "value", "tolerance_ratio"},
            f"budgets[{index}]",
        )
        name = _safe_name(budget.get("name"), f"budgets[{index}].name")
        if name in names:
            raise ValueError(f"repeated budget name: {name}")
        names.add(name)
        mode = _choice(
            budget.get("mode"),
            f"budgets[{index}].mode",
            {"fixed_flops", "fixed_tokens"},
        )
        modes.add(mode)
        tolerance = _finite_float(
            budget.get("tolerance_ratio", 0.02 if mode == "fixed_flops" else 0.0),
            f"budgets[{index}].tolerance_ratio",
            minimum=0.0,
        )
        if tolerance > 0.25:
            raise ValueError(f"budgets[{index}].tolerance_ratio must be <= 0.25")
        if mode == "fixed_tokens":
            amount: int | float = _positive_int(budget.get("value"), f"budgets[{index}].value")
            if amount % total_batch_size:
                raise ValueError(
                    f"fixed token budget {amount} is not divisible by total_batch_size "
                    f"{total_batch_size}; exact fixed-token comparison would be impossible"
                )
            resolved_steps = amount // total_batch_size
        else:
            amount = _positive_float(budget.get("value"), f"budgets[{index}].value")
            resolved_steps = None
        budgets.append(
            {
                "name": name,
                "mode": mode,
                "value": amount,
                "tolerance_ratio": tolerance,
                "resolved_steps": resolved_steps,
                "fingerprint": canonical_json_sha256(
                    {
                        "schema": "nanochat.scaling_budget.v1",
                        "name": name,
                        "mode": mode,
                        "value": amount,
                        "tolerance_ratio": tolerance,
                        "total_batch_size": total_batch_size,
                    },
                    ensure_ascii=False,
                ),
            }
        )
    if modes != {"fixed_tokens", "fixed_flops"}:
        raise ValueError("budgets must include both fixed_tokens and fixed_flops modes")
    return budgets


def _normalize_architecture(value: object, *, sequence_len: int) -> dict[str, Any]:
    architecture = _mapping(value, "architecture")
    removed_hierarchical_fields = {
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
    }
    if removed_hierarchical_fields & set(architecture):
        raise ValueError("hierarchical compressed attention has been removed")
    removed_attention_register_fields = {
        "attention_register_tokens",
        "attention_register_temperature",
        "attention_register_init_scale",
    }
    if removed_attention_register_fields & set(architecture):
        raise ValueError("attention registers have been removed")
    if "qk_scale" in architecture:
        raise ValueError("qk_scale has been removed")
    _reject_unknown(
        architecture,
        {
            "head_dim",
            "gqa_group_size",
            "preferred_aspect_ratio",
            "min_aspect_ratio",
            "max_aspect_ratio",
            "min_depth",
            "max_depth",
            "max_heads",
            "max_parameter_error_ratio",
            "qk_norm",
            "mlp_activation",
            "mlp_hidden_mult",
            "tie_embedding",
            "lm_head_bias",
            "qkv_fusion",
            "residual_init",
            "norm_eps",
            "rope_theta",
            "rope_scaling",
            "rope_scale",
            "attention_pattern",
            "local_attention_window",
            "global_attention_tokens",
        },
        "architecture",
    )
    normalized = {
        "sequence_len": sequence_len,
        "head_dim": _positive_int(architecture.get("head_dim", 128), "architecture.head_dim"),
        "gqa_group_size": _positive_int(
            architecture.get("gqa_group_size", 2), "architecture.gqa_group_size"
        ),
        "preferred_aspect_ratio": _positive_float(
            architecture.get("preferred_aspect_ratio", 64.0),
            "architecture.preferred_aspect_ratio",
        ),
        "min_aspect_ratio": _positive_float(
            architecture.get("min_aspect_ratio", 16.0),
            "architecture.min_aspect_ratio",
        ),
        "max_aspect_ratio": _positive_float(
            architecture.get("max_aspect_ratio", 128.0),
            "architecture.max_aspect_ratio",
        ),
        "min_depth": _positive_int(architecture.get("min_depth", 4), "architecture.min_depth"),
        "max_depth": _positive_int(architecture.get("max_depth", 96), "architecture.max_depth"),
        "max_heads": _positive_int(
            architecture.get("max_heads", 64), "architecture.max_heads"
        ),
        "max_parameter_error_ratio": _positive_float(
            architecture.get("max_parameter_error_ratio", 0.06),
            "architecture.max_parameter_error_ratio",
        ),
        "qk_norm": _bool(architecture.get("qk_norm", True), "architecture.qk_norm"),
        "mlp_activation": _choice(
            architecture.get("mlp_activation", "swiglu"),
            "architecture.mlp_activation",
            {"gelu", "relu2", "swiglu"},
        ),
        "mlp_hidden_mult": architecture.get("mlp_hidden_mult"),
        "tie_embedding": _bool(
            architecture.get("tie_embedding", False), "architecture.tie_embedding"
        ),
        "lm_head_bias": _bool(
            architecture.get("lm_head_bias", False), "architecture.lm_head_bias"
        ),
        "qkv_fusion": _bool(
            architecture.get("qkv_fusion", False), "architecture.qkv_fusion"
        ),
        "residual_init": _choice(
            architecture.get("residual_init", "depth_scaled"),
            "architecture.residual_init",
            {"depth_scaled", "standard"},
        ),
        "norm_eps": _positive_float(
            architecture.get("norm_eps", 1e-6), "architecture.norm_eps"
        ),
        "rope_theta": _positive_float(
            architecture.get("rope_theta", 100000.0), "architecture.rope_theta"
        ),
        "rope_scaling": _choice(
            architecture.get("rope_scaling", "none"),
            "architecture.rope_scaling",
            {"linear", "none"},
        ),
        "rope_scale": _positive_float(
            architecture.get("rope_scale", 1.0), "architecture.rope_scale"
        ),
        "attention_pattern": _choice(
            architecture.get("attention_pattern", "full"),
            "architecture.attention_pattern",
            {"alternating_local_global", "full", "local_global_tokens"},
        ),
        "local_attention_window": _nonnegative_int(
            architecture.get("local_attention_window", 0),
            "architecture.local_attention_window",
        ),
        "global_attention_tokens": _nonnegative_int(
            architecture.get("global_attention_tokens", 0),
            "architecture.global_attention_tokens",
        ),
    }
    if (
        "local_attention_window" not in architecture
        and normalized["attention_pattern"] == "full"
    ):
        normalized["local_attention_window"] = 0
    if (
        "global_attention_tokens" not in architecture
        and normalized["attention_pattern"] != "local_global_tokens"
    ):
        normalized["global_attention_tokens"] = 0
    if normalized["min_depth"] > normalized["max_depth"]:
        raise ValueError("architecture.min_depth must be <= architecture.max_depth")
    if not (
        normalized["min_aspect_ratio"]
        <= normalized["preferred_aspect_ratio"]
        <= normalized["max_aspect_ratio"]
    ):
        raise ValueError(
            "architecture aspect ratios must satisfy min <= preferred <= max"
        )
    if normalized["max_parameter_error_ratio"] > 0.25:
        raise ValueError("architecture.max_parameter_error_ratio must be <= 0.25")
    hidden_mult = normalized["mlp_hidden_mult"]
    if hidden_mult is not None:
        normalized["mlp_hidden_mult"] = _positive_float(
            hidden_mult, "architecture.mlp_hidden_mult"
        )
    if normalized["mlp_activation"] != "swiglu" and hidden_mult is not None:
        raise ValueError("architecture.mlp_hidden_mult is only valid for swiglu")
    if normalized["rope_scaling"] == "none" and normalized["rope_scale"] != 1.0:
        raise ValueError("architecture.rope_scale must be 1.0 when rope_scaling=none")
    if normalized["rope_scaling"] == "linear" and normalized["rope_scale"] < 1.0:
        raise ValueError("architecture.rope_scale must be >= 1.0 for linear scaling")
    if normalized["attention_pattern"] == "full" and normalized["local_attention_window"] != 0:
        raise ValueError("local_attention_window must be 0 for full attention")
    if normalized["attention_pattern"] == "full" and normalized["global_attention_tokens"] != 0:
        raise ValueError("global_attention_tokens must be 0 for full attention")
    if (
        normalized["attention_pattern"] in {"alternating_local_global", "local_global_tokens"}
        and normalized["local_attention_window"] < 1
    ):
        raise ValueError("local attention patterns need a positive local window")
    if (
        normalized["attention_pattern"] == "alternating_local_global"
        and normalized["global_attention_tokens"] != 0
    ):
        raise ValueError("global_attention_tokens is only valid for local_global_tokens")
    if (
        normalized["attention_pattern"] == "local_global_tokens"
        and normalized["global_attention_tokens"] < 1
    ):
        raise ValueError("local_global_tokens needs positive global_attention_tokens")
    return normalized


def _normalize_optimizer(value: object, *, name: str = "optimizer") -> dict[str, Any]:
    optimizer = _mapping(value, name)
    _reject_unknown(
        optimizer,
        {
            "impl",
            "adamw_lr",
            "adamw_fused",
            "embedding_lr",
            "unembedding_lr",
            "matrix_lr",
            "weight_decay",
            "grad_clip_norm",
        },
        name,
    )
    impl = _choice(optimizer.get("impl", "adamw"), f"{name}.impl", {"adamw", "muon"})
    normalized = {
        "impl": impl,
        "weight_decay": _finite_float(
            optimizer.get("weight_decay", 0.0), f"{name}.weight_decay", minimum=0.0
        ),
        "grad_clip_norm": _finite_float(
            optimizer.get("grad_clip_norm", 1.0), f"{name}.grad_clip_norm", minimum=0.0
        ),
    }
    if impl == "adamw":
        normalized.update(
            {
                "adamw_lr": _positive_float(optimizer.get("adamw_lr"), f"{name}.adamw_lr"),
                "adamw_fused": _choice(
                    optimizer.get("adamw_fused", "auto"),
                    f"{name}.adamw_fused",
                    {"auto", "off", "on"},
                ),
            }
        )
    else:
        normalized.update(
            {
                "embedding_lr": _positive_float(
                    optimizer.get("embedding_lr", 0.3), f"{name}.embedding_lr"
                ),
                "unembedding_lr": _positive_float(
                    optimizer.get("unembedding_lr", 0.008), f"{name}.unembedding_lr"
                ),
                "matrix_lr": _positive_float(
                    optimizer.get("matrix_lr", 0.02), f"{name}.matrix_lr"
                ),
            }
        )
    return normalized


def _normalize_training(value: object) -> dict[str, Any]:
    training = _mapping(value, "training")
    _reject_unknown(
        training,
        {
            "device_batch_size",
            "total_batch_size",
            "max_seq_len",
            "device_type",
            "hardware_preset",
            "distributed_backend",
            "compile",
            "eval_every",
            "eval_tokens",
            "save_every",
            "core_metric_every",
            "extra_args",
        },
        "training",
    )
    normalized = {
        "device_batch_size": _positive_int(
            training.get("device_batch_size", 1), "training.device_batch_size"
        ),
        "total_batch_size": _positive_int(
            training.get("total_batch_size", 524288), "training.total_batch_size"
        ),
        "max_seq_len": _positive_int(training.get("max_seq_len", 2048), "training.max_seq_len"),
        "device_type": _choice(
            training.get("device_type", "cuda"),
            "training.device_type",
            {"cpu", "cuda", "mps"},
        ),
        "hardware_preset": _choice(
            training.get("hardware_preset", "off"),
            "training.hardware_preset",
            {"a100", "a800", "auto", "off"},
        ),
        "distributed_backend": _choice(
            training.get("distributed_backend", "legacy"),
            "training.distributed_backend",
            {"fsdp2", "legacy"},
        ),
        "compile": _bool(training.get("compile", False), "training.compile"),
        "eval_every": _minus_one_or_positive_int(
            training.get("eval_every", 250), "training.eval_every"
        ),
        "eval_tokens": _positive_int(training.get("eval_tokens", 1048576), "training.eval_tokens"),
        "save_every": _minus_one_or_positive_int(
            training.get("save_every", -1), "training.save_every"
        ),
        "core_metric_every": _minus_one_or_positive_int(
            training.get("core_metric_every", -1), "training.core_metric_every"
        ),
    }
    world_tokens = normalized["device_batch_size"] * normalized["max_seq_len"]
    if normalized["total_batch_size"] % world_tokens:
        raise ValueError(
            "training.total_batch_size must be divisible by "
            "device_batch_size * max_seq_len"
        )
    extra_args = training.get("extra_args", [])
    if not isinstance(extra_args, list) or any(
        not isinstance(arg, str) or not arg for arg in extra_args
    ):
        raise ValueError("training.extra_args must be a list of non-empty strings")
    for arg in extra_args:
        flag = arg.split("=", 1)[0]
        if flag == "--" or (
            flag.startswith("--")
            and any(bound.startswith(flag) for bound in _BOUND_EXTRA_FLAGS)
        ):
            raise ValueError(f"training.extra_args may not override bound option {flag}")
    normalized["extra_args"] = list(extra_args)
    return normalized


def _normalize_fit(value: object) -> dict[str, Any]:
    fit = _mapping(value or {}, "fit")
    _reject_unknown(fit, {"metric", "objective", "min_points", "min_seeds_per_point"}, "fit")
    return {
        "metric": _text(fit.get("metric", "validation_bpb"), "fit.metric"),
        "objective": _choice(fit.get("objective", "min"), "fit.objective", {"max", "min"}),
        "min_points": max(3, _positive_int(fit.get("min_points", 3), "fit.min_points")),
        "min_seeds_per_point": max(
            2,
            _positive_int(fit.get("min_seeds_per_point", 2), "fit.min_seeds_per_point"),
        ),
    }


def _normalize_points(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError("parameter_points must be a non-empty list")
    normalized = []
    names = set()
    targets = set()
    for index, raw in enumerate(value):
        if isinstance(raw, int) and not isinstance(raw, bool):
            target = _positive_int(raw, f"parameter_points[{index}]")
            name = f"p{target}"
            point = {}
        else:
            point = _mapping(raw, f"parameter_points[{index}]")
            _reject_unknown(
                point,
                {"name", "target_parameters", "depth", "n_embd", "optimizer_overrides"},
                f"parameter_points[{index}]",
            )
            target = _positive_int(
                point.get("target_parameters"), f"parameter_points[{index}].target_parameters"
            )
            name = _safe_name(point.get("name"), f"parameter_points[{index}].name")
        if name in names or target in targets:
            raise ValueError("parameter point names and target sizes must be unique")
        names.add(name)
        targets.add(target)
        depth = point.get("depth")
        n_embd = point.get("n_embd")
        if (depth is None) != (n_embd is None):
            raise ValueError(f"parameter point {name} must provide both depth and n_embd or neither")
        normalized.append(
            {
                "name": name,
                "target_parameters": target,
                "depth": None if depth is None else _positive_int(depth, f"{name}.depth"),
                "n_embd": None if n_embd is None else _positive_int(n_embd, f"{name}.n_embd"),
                "optimizer_overrides": _mapping(
                    point.get("optimizer_overrides", {}), f"{name}.optimizer_overrides"
                ),
            }
        )
    return normalized


def _base_train_aspect_ratio(depth: int, n_embd: int, head_dim: int) -> int:
    desired = max(1, round(n_embd / depth))
    for distance in range(n_embd + 1):
        for candidate in (desired - distance, desired + distance):
            if candidate < 1:
                continue
            resolved = math.ceil(depth * candidate / head_dim) * head_dim
            if resolved == n_embd:
                return candidate
    raise ValueError(f"cannot express depth={depth}, n_embd={n_embd}, head_dim={head_dim}")


def _gpt_config(
    *,
    depth: int,
    n_embd: int,
    vocab_size: int,
    architecture: Mapping[str, Any],
) -> GPTConfig:
    head_dim = architecture["head_dim"]
    if n_embd % head_dim:
        raise ValueError(f"n_embd={n_embd} must be divisible by head_dim={head_dim}")
    n_head = n_embd // head_dim
    group_size = architecture["gqa_group_size"]
    if n_head % group_size:
        raise ValueError(f"n_head={n_head} must be divisible by gqa_group_size={group_size}")
    config = GPTConfig(
        sequence_len=architecture["sequence_len"],
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=n_head,
        n_kv_head=n_head // group_size,
        n_embd=n_embd,
        qk_norm=architecture["qk_norm"],
        mlp_activation=architecture["mlp_activation"],
        mlp_hidden_mult=architecture["mlp_hidden_mult"],
        tie_embedding=architecture["tie_embedding"],
        lm_head_bias=architecture["lm_head_bias"],
        norm_eps=architecture["norm_eps"],
        rope_theta=architecture["rope_theta"],
        rope_scaling=architecture["rope_scaling"],
        rope_scale=architecture["rope_scale"],
        attention_pattern=architecture["attention_pattern"],
        local_attention_window=architecture["local_attention_window"],
        global_attention_tokens=architecture["global_attention_tokens"],
        qkv_fusion=architecture["qkv_fusion"],
        residual_init=architecture["residual_init"],
    )
    return config.validate()


def _resolve_point_architecture(
    point: Mapping[str, Any], *, vocab_size: int, architecture: Mapping[str, Any]
) -> dict[str, Any]:
    target = point["target_parameters"]
    candidates = []
    explicit = point["depth"] is not None
    depths: Sequence[int]
    heads: Sequence[int]
    if explicit:
        depths = (point["depth"],)
        n_embd = point["n_embd"]
        if n_embd % architecture["head_dim"]:
            raise ValueError(
                f"point {point['name']} n_embd must be divisible by architecture.head_dim"
            )
        heads = (n_embd // architecture["head_dim"],)
    else:
        depths = range(architecture["min_depth"], architecture["max_depth"] + 1)
        heads = range(2, architecture["max_heads"] + 1)
    for depth in depths:
        for n_head in heads:
            if n_head % architecture["gqa_group_size"]:
                continue
            n_embd = n_head * architecture["head_dim"]
            try:
                config = _gpt_config(
                    depth=depth,
                    n_embd=n_embd,
                    vocab_size=vocab_size,
                    architecture=architecture,
                )
            except (TypeError, ValueError):
                continue
            counts = dict(parameter_counts(config))
            lm_head_bias_parameters = (
                resolve_padded_vocab_size(config.vocab_size, config.pad_vocab_size_to)
                if config.lm_head_bias
                else 0
            )
            counts["lm_head_bias"] = lm_head_bias_parameters
            if lm_head_bias_parameters:
                counts["scalars"] += lm_head_bias_parameters
                counts["non_embedding"] += lm_head_bias_parameters
                counts["transformer_lm_head"] += lm_head_bias_parameters
                counts["total"] += lm_head_bias_parameters
            actual = counts["total"]
            relative_error = abs(actual - target) / target
            aspect = n_embd / depth
            if not architecture["min_aspect_ratio"] <= aspect <= architecture["max_aspect_ratio"]:
                continue
            shape_penalty = 0.01 * abs(
                math.log2(aspect / architecture["preferred_aspect_ratio"])
            )
            candidates.append((relative_error + shape_penalty, relative_error, config, counts))
    if not candidates:
        raise ValueError(f"no valid architecture candidates for point {point['name']}")
    _, relative_error, config, counts = min(
        candidates,
        key=lambda item: (
            item[0],
            item[1],
            abs(item[2].n_embd / item[2].n_layer - architecture["preferred_aspect_ratio"]),
            item[2].n_layer,
            item[2].n_embd,
        ),
    )
    if relative_error > architecture["max_parameter_error_ratio"]:
        raise ValueError(
            f"point {point['name']} nearest model has {relative_error:.3%} parameter error, "
            f"above architecture.max_parameter_error_ratio="
            f"{architecture['max_parameter_error_ratio']:.3%}"
        )
    model = asdict(config)
    model.update(
        {
            "name": point["name"],
            "target_parameters": point["target_parameters"],
            "actual_parameters": counts["total"],
            "parameter_error_ratio": relative_error,
            "parameter_counts": counts,
            "head_dim": config.n_embd // config.n_head,
            "gqa_group_size": config.n_head // config.n_kv_head,
            "aspect_ratio_cli": _base_train_aspect_ratio(
                config.n_layer, config.n_embd, config.n_embd // config.n_head
            ),
        }
    )
    model["fingerprint"] = canonical_json_sha256(
        {"schema": "nanochat.scaling_architecture.v1", "model": model},
        ensure_ascii=False,
    )
    return model


def _resolve_artifacts(config: Mapping[str, Any], *, base_dir: str) -> dict[str, Any]:
    artifacts = _mapping(config.get("artifacts"), "artifacts")
    _reject_unknown(
        artifacts,
        {
            "tokenizer_dir",
            "data_audit_report",
            "data_mix_config",
            "data_catalog",
            "data_catalog_root",
            "expected_tokenizer_fingerprint",
            "expected_tokenizer_artifact_fingerprint",
            "expected_data_fingerprint",
            "expected_data_mix_fingerprint",
            "expected_data_catalog_fingerprint",
            "expected_training_manifest_fingerprint",
            "expected_corpus_fingerprint",
            "expected_data_catalog_snapshot_set_fingerprint",
        },
        "artifacts",
    )
    runtime_tokenizer_dir = Path(resolve_tokenizer_dir(base_dir)).resolve()
    declared_tokenizer_dir = artifacts.get("tokenizer_dir")
    if declared_tokenizer_dir is not None:
        declared = resolve_tokenizer_generation(_text(declared_tokenizer_dir, "artifacts.tokenizer_dir"))
        if declared != runtime_tokenizer_dir:
            raise ValueError(
                "artifacts.tokenizer_dir differs from the tokenizer that base_train will load "
                f"from base_dir: declared={declared}, runtime={runtime_tokenizer_dir}"
            )
    sidecars, semantic_digest, tokenizer_sidecar_identity = snapshot_tokenizer_sidecars(
        runtime_tokenizer_dir
    )
    tokenizer_semantic = "sha256:" + semantic_digest
    tokenizer_artifact = "sha256:" + tokenizer_artifact_fingerprint(runtime_tokenizer_dir)
    catalog_tokenizer = None

    def catalog_token_count(text):
        nonlocal catalog_tokenizer
        if catalog_tokenizer is None:
            catalog_tokenizer = load_tokenizer_from_dir(runtime_tokenizer_dir)[0]
        return len(catalog_tokenizer.encode_ordinary(text))
    _expected_fingerprint(
        tokenizer_semantic,
        artifacts.get("expected_tokenizer_fingerprint"),
        "artifacts.expected_tokenizer_fingerprint",
    )
    _expected_fingerprint(
        tokenizer_artifact,
        artifacts.get("expected_tokenizer_artifact_fingerprint"),
        "artifacts.expected_tokenizer_artifact_fingerprint",
    )
    metadata = sidecars["tokenizer_meta.json"]
    if not isinstance(metadata, Mapping):
        raise ValueError("tokenizer metadata must be an object")
    vocab_size = _positive_int(metadata.get("vocab_size"), "tokenizer metadata vocab_size")

    audit_path = Path(
        _external_lexical_path(
            artifacts.get("data_audit_report"),
            "artifacts.data_audit_report",
        )
    )
    audit, audit_identity = load_verified_data_audit_snapshot(audit_path, require_p0=True)
    if audit.get("tokenizer_fingerprint") != tokenizer_semantic:
        raise ValueError("data audit tokenizer fingerprint differs from the selected tokenizer")
    data_fingerprint = audit.get("data_fingerprint")
    if not is_sha256_fingerprint(data_fingerprint):
        raise ValueError("data audit has no valid data_fingerprint")
    _expected_fingerprint(
        data_fingerprint,
        artifacts.get("expected_data_fingerprint"),
        "artifacts.expected_data_fingerprint",
    )
    data_dir = Path(_text(audit.get("data_dir"), "data audit data_dir")).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    if data_dir == repo_root or _is_within(data_dir, repo_root):
        raise ValueError("audited training data must be outside the source repository")

    mix_path_value = artifacts.get("data_mix_config")
    mix_identity = None
    mix_path = None
    if mix_path_value:
        mix_path = str(Path(_text(mix_path_value, "artifacts.data_mix_config")).resolve())
        entries = audit.get("data_fingerprint_files")
        if not isinstance(entries, list) or not entries:
            raise ValueError("data audit has no data_fingerprint_files")
        allowed_train_paths = [
            data_dir / entry["relative_path"]
            for entry in entries
            if isinstance(entry, Mapping) and entry.get("split") == "train"
        ]
        mix = load_base_data_mix(
            mix_path,
            data_root=data_dir,
            allowed_train_paths=allowed_train_paths,
        )
        mix_identity = mix["fingerprint"]
    _expected_fingerprint(
        mix_identity,
        artifacts.get("expected_data_mix_fingerprint"),
        "artifacts.expected_data_mix_fingerprint",
    )

    catalog_path = None
    catalog_root = None
    catalog_file_identity = None
    catalog_fingerprint = None
    training_manifest_fingerprint = None
    corpus_fingerprint = None
    catalog_verification = None
    catalog_path_value = artifacts.get("data_catalog")
    catalog_root_value = artifacts.get("data_catalog_root")
    if (catalog_path_value is None) != (catalog_root_value is None):
        raise ValueError(
            "artifacts.data_catalog and artifacts.data_catalog_root must be provided together"
        )
    if catalog_path_value is None:
        raise ValueError(
            "scaling-law runs require artifacts.data_catalog and "
            "artifacts.data_catalog_root so every run is bound to one frozen, "
            "training-eligible source/benchmark snapshot set"
        )
    catalog_path = _external_lexical_path(
        catalog_path_value,
        "artifacts.data_catalog",
    )
    catalog_root = _external_lexical_path(
        catalog_root_value,
        "artifacts.data_catalog_root",
    )
    catalog, catalog_file_identity, catalog_verification = (
        load_verified_data_catalog_snapshot(
            catalog_path,
            source_root=catalog_root,
            token_counter=catalog_token_count,
            tokenizer_fingerprint=tokenizer_semantic,
            require_frozen=True,
            require_training_eligible=True,
        )
    )
    manifest = catalog["training_manifest"]
    catalog_fingerprint = catalog["catalog_fingerprint"]
    training_manifest_fingerprint = manifest["manifest_fingerprint"]
    corpus_fingerprint = manifest["corpus_fingerprint"]
    if manifest["tokenizer_fingerprint"] != tokenizer_semantic:
        raise ValueError(
            "frozen data catalog tokenizer fingerprint differs from the selected tokenizer"
        )
    _expected_fingerprint(
        catalog_fingerprint,
        artifacts.get("expected_data_catalog_fingerprint"),
        "artifacts.expected_data_catalog_fingerprint",
    )
    _expected_fingerprint(
        training_manifest_fingerprint,
        artifacts.get("expected_training_manifest_fingerprint"),
        "artifacts.expected_training_manifest_fingerprint",
    )
    _expected_fingerprint(
        corpus_fingerprint,
        artifacts.get("expected_corpus_fingerprint"),
        "artifacts.expected_corpus_fingerprint",
    )
    _expected_fingerprint(
        catalog_verification["snapshot_set_fingerprint"],
        artifacts.get("expected_data_catalog_snapshot_set_fingerprint"),
        "artifacts.expected_data_catalog_snapshot_set_fingerprint",
    )
    corpus_layout = audit.get("corpus_layout")
    custom_manifest = (
        corpus_layout.get("custom_manifest") if isinstance(corpus_layout, Mapping) else None
    )
    parquet_catalog_binding = (
        custom_manifest.get("governance_catalog")
        if isinstance(custom_manifest, Mapping)
        else None
    )
    expected_parquet_catalog_binding = governance_catalog_binding(
        catalog_file_identity,
        catalog_verification,
    )
    if parquet_catalog_binding != expected_parquet_catalog_binding:
        raise ValueError(
            "P0-audited Parquet corpus is not bound to the selected frozen data catalog"
        )
    parquet_catalog_binding_fingerprint = canonical_json_sha256(
        expected_parquet_catalog_binding,
        ensure_ascii=False,
    )

    require_unchanged_file_snapshot(audit_path, audit_identity)
    if Path(resolve_tokenizer_dir(base_dir)) != runtime_tokenizer_dir:
        raise RuntimeError("tokenizer generation changed while the scaling plan was being built")
    _final_sidecars, final_semantic_digest, final_sidecar_identity = (
        snapshot_tokenizer_sidecars(runtime_tokenizer_dir)
    )
    final_artifact = "sha256:" + tokenizer_artifact_fingerprint(runtime_tokenizer_dir)
    if (
        "sha256:" + final_semantic_digest != tokenizer_semantic
        or final_artifact != tokenizer_artifact
        or final_sidecar_identity != tokenizer_sidecar_identity
    ):
        raise RuntimeError("tokenizer artifacts changed while the scaling plan was being built")
    return {
        "base_dir": base_dir,
        "tokenizer_dir": str(runtime_tokenizer_dir),
        "tokenizer_fingerprint": tokenizer_semantic,
        "tokenizer_artifact_fingerprint": tokenizer_artifact,
        "tokenizer_sidecar_identity": tokenizer_sidecar_identity,
        "vocab_size": vocab_size,
        "data_audit_report": str(audit_path),
        "data_audit_file_identity": audit_identity,
        "data_dir": str(data_dir),
        "data_fingerprint": data_fingerprint,
        "data_mix_config": mix_path,
        "data_mix_fingerprint": mix_identity,
        "data_catalog": catalog_path,
        "data_catalog_root": catalog_root,
        "data_catalog_file_identity": catalog_file_identity,
        "data_catalog_fingerprint": catalog_fingerprint,
        "training_manifest_fingerprint": training_manifest_fingerprint,
        "corpus_fingerprint": corpus_fingerprint,
        "data_catalog_verification": catalog_verification,
        "parquet_catalog_binding_fingerprint": parquet_catalog_binding_fingerprint,
    }


def _merge_optimizer(
    base: Mapping[str, Any], overrides: Mapping[str, Any], *, name: str
) -> dict[str, Any]:
    combined = dict(base)
    combined.update(overrides)
    return _normalize_optimizer(combined, name=name)


def _optimizer_args(optimizer: Mapping[str, Any]) -> list[str]:
    args = [
        "--optimizer-impl",
        optimizer["impl"],
        "--weight-decay",
        str(optimizer["weight_decay"]),
        "--grad-clip-norm",
        str(optimizer["grad_clip_norm"]),
    ]
    if optimizer["impl"] == "adamw":
        args += [
            "--adamw-lr",
            str(optimizer["adamw_lr"]),
            "--adamw-fused",
            optimizer["adamw_fused"],
        ]
    else:
        args += [
            "--embedding-lr",
            str(optimizer["embedding_lr"]),
            "--unembedding-lr",
            str(optimizer["unembedding_lr"]),
            "--matrix-lr",
            str(optimizer["matrix_lr"]),
        ]
    return args


def _model_args(model: Mapping[str, Any]) -> list[str]:
    args = [
        "--depth",
        str(model["n_layer"]),
        "--aspect-ratio",
        str(model["aspect_ratio_cli"]),
        "--head-dim",
        str(model["head_dim"]),
        "--kv-heads",
        str(model["n_kv_head"]),
        "--max-seq-len",
        str(model["sequence_len"]),
        "--norm-eps",
        str(model["norm_eps"]),
        "--rope-theta",
        str(model["rope_theta"]),
        "--rope-scaling",
        model["rope_scaling"],
        "--rope-scale",
        str(model["rope_scale"]),
        "--attention-pattern",
        model["attention_pattern"],
        "--local-attention-window",
        str(model["local_attention_window"]),
        "--global-attention-tokens",
        str(model["global_attention_tokens"]),
        "--mlp-activation",
        model["mlp_activation"],
        "--residual-init",
        model["residual_init"],
    ]
    args.append("--qk-norm" if model["qk_norm"] else "--no-qk-norm")
    args.append("--tie-embedding" if model["tie_embedding"] else "--no-tie-embedding")
    args.append("--lm-head-bias" if model["lm_head_bias"] else "--no-lm-head-bias")
    args.append("--qkv-fusion" if model["qkv_fusion"] else "--no-qkv-fusion")
    if model["mlp_hidden_mult"] is not None:
        args += ["--mlp-hidden-mult", str(model["mlp_hidden_mult"])]
    return args


def _training_args(training: Mapping[str, Any]) -> list[str]:
    args = [
        "--device-type",
        training["device_type"],
        "--hardware-preset",
        training["hardware_preset"],
        "--distributed-backend",
        training["distributed_backend"],
        "--device-batch-size",
        str(training["device_batch_size"]),
        "--total-batch-size",
        str(training["total_batch_size"]),
        "--eval-every",
        str(training["eval_every"]),
        "--eval-tokens",
        str(training["eval_tokens"]),
        "--save-every",
        str(training["save_every"]),
        "--core-metric-every",
        str(training["core_metric_every"]),
    ]
    args.append("--compile" if training["compile"] else "--no-compile")
    args.extend(training["extra_args"])
    return args


def _budget_args(budget: Mapping[str, Any]) -> list[str]:
    if budget["mode"] == "fixed_tokens":
        return ["--num-iterations", str(budget["resolved_steps"])]
    return ["--target-flops", str(budget["value"])]


def _base_train_command(
    *,
    command_prefix: Sequence[str],
    seed: int,
    model_tag: str,
    profile_path: str,
    artifacts: Mapping[str, Any],
    model: Mapping[str, Any],
    optimizer: Mapping[str, Any],
    training: Mapping[str, Any],
    budget: Mapping[str, Any],
) -> list[str]:
    """Deterministically render one BASE command from canonical plan fields."""
    command = [
        *command_prefix,
        "-m",
        "scripts.base.base_train",
        "--seed",
        str(seed),
        "--model-tag",
        model_tag,
        "--run",
        model_tag,
        "--profile-jsonl",
        profile_path,
        "--data-dir",
        artifacts["data_dir"],
        "--data-audit-report",
        artifacts["data_audit_report"],
        *_model_args(model),
        *_optimizer_args(optimizer),
        *_training_args(training),
        *_budget_args(budget),
    ]
    if artifacts["data_mix_config"] is not None:
        command += ["--data-mix-config", artifacts["data_mix_config"]]
    command += [
        "--data-catalog",
        artifacts["data_catalog"],
        "--data-catalog-root",
        artifacts["data_catalog_root"],
    ]
    return command


def _run_bindings(
    *,
    config_fingerprint: str,
    model: Mapping[str, Any],
    optimizer: Mapping[str, Any],
    budget: Mapping[str, Any],
    artifacts: Mapping[str, Any],
) -> dict[str, str | None]:
    catalog_file_identity = artifacts["data_catalog_file_identity"]
    catalog_verification = artifacts["data_catalog_verification"]
    return {
        "config": config_fingerprint,
        "architecture": model["fingerprint"],
        "optimizer": optimizer["fingerprint"],
        "budget": budget["fingerprint"],
        "tokenizer": artifacts["tokenizer_fingerprint"],
        "tokenizer_artifact": artifacts["tokenizer_artifact_fingerprint"],
        "data": artifacts["data_fingerprint"],
        "data_audit_file": artifacts["data_audit_file_identity"]["sha256"],
        "data_mix": artifacts["data_mix_fingerprint"],
        "data_catalog": artifacts["data_catalog_fingerprint"],
        "data_catalog_file": (
            None if catalog_file_identity is None else catalog_file_identity["sha256"]
        ),
        "data_catalog_snapshot_set": (
            None
            if catalog_verification is None
            else catalog_verification["snapshot_set_fingerprint"]
        ),
        "data_catalog_verification": (
            None
            if catalog_verification is None
            else catalog_verification["verification_fingerprint"]
        ),
        "training_manifest": artifacts["training_manifest_fingerprint"],
        "corpus": artifacts["corpus_fingerprint"],
        "parquet_catalog_binding": artifacts["parquet_catalog_binding_fingerprint"],
    }


def _planned_base_train_argv(command: object, *, name: str) -> list[str]:
    """Extract the exact BASE argv suffix from one authenticated launch command."""
    if not isinstance(command, list) or not command or any(
        not isinstance(part, str) or not part for part in command
    ):
        raise ValueError(f"{name} must be a non-empty string list")
    markers = [
        index
        for index in range(len(command) - 1)
        if command[index : index + 2] == ["-m", "scripts.base.base_train"]
    ]
    if len(markers) != 1:
        raise ValueError(
            f"{name} must contain exactly one '-m scripts.base.base_train' module marker"
        )
    return list(command[markers[0] + 2 :])


def build_scaling_plan(config: Mapping[str, object]) -> dict[str, Any]:
    """Build a cross-product scaling plan without launching any command."""
    config = _mapping(config, "config")
    _reject_unknown(
        config,
        {
            "schema",
            "experiment",
            "base_dir",
            "output_root",
            "command_prefix",
            "seeds",
            "budgets",
            "parameter_points",
            "architecture",
            "optimizer",
            "training",
            "artifacts",
            "fit",
        },
        "config",
    )
    if config.get("schema") != SCALING_CONFIG_SCHEMA:
        raise ValueError(
            f"unsupported config schema {config.get('schema')!r}; expected {SCALING_CONFIG_SCHEMA}"
        )
    experiment = _safe_name(config.get("experiment"), "experiment")
    base_dir = _external_directory(config.get("base_dir"), "base_dir")
    output_root = _external_directory(config.get("output_root"), "output_root")
    base_path = Path(base_dir)
    output_path = Path(output_root)
    if _is_within(output_path, base_path) or _is_within(base_path, output_path):
        raise ValueError("base_dir and output_root must be disjoint directory trees")
    command_prefix = config.get("command_prefix", ["python"])
    if (
        not isinstance(command_prefix, list)
        or not command_prefix
        or any(not isinstance(part, str) or not part for part in command_prefix)
    ):
        raise ValueError("command_prefix must be a non-empty list of command strings")
    training = _normalize_training(config.get("training"))
    if training["device_type"] == "cuda" and not any(
        arg.split("=", 1)[0] == "--attention-backend" for arg in training["extra_args"]
    ):
        training["extra_args"] += ["--attention-backend", "sdpa"]
    optimizer_base = _normalize_optimizer(config.get("optimizer"))
    if training["distributed_backend"] == "fsdp2" and optimizer_base["impl"] != "adamw":
        raise ValueError("FSDP2 scaling runs require optimizer.impl=adamw")
    architecture = _normalize_architecture(
        config.get("architecture"), sequence_len=training["max_seq_len"]
    )
    if architecture["tie_embedding"] and optimizer_base["impl"] != "adamw":
        raise ValueError("tied embeddings require optimizer.impl=adamw")
    if architecture["qkv_fusion"] and optimizer_base["impl"] != "adamw":
        raise ValueError("qkv_fusion requires optimizer.impl=adamw")
    seeds = _normalize_seeds(config.get("seeds"))
    budgets = _normalize_budgets(
        config.get("budgets"), total_batch_size=training["total_batch_size"]
    )
    points = _normalize_points(config.get("parameter_points"))
    fit = _normalize_fit(config.get("fit", {}))
    if len(points) < fit["min_points"]:
        raise ValueError(
            "parameter_points must contain at least fit.min_points distinct sizes: "
            f"required={fit['min_points']}, actual={len(points)}"
        )
    if len(seeds) < fit["min_seeds_per_point"]:
        raise ValueError(
            "seeds must contain at least fit.min_seeds_per_point entries: "
            f"required={fit['min_seeds_per_point']}, actual={len(seeds)}"
        )
    artifacts = _resolve_artifacts(config, base_dir=base_dir)

    models = []
    point_optimizers = {}
    for point in points:
        model = _resolve_point_architecture(
            point,
            vocab_size=artifacts["vocab_size"],
            architecture=architecture,
        )
        point_optimizer = _merge_optimizer(
            optimizer_base,
            point["optimizer_overrides"],
            name=f"parameter_points.{point['name']}.optimizer",
        )
        if training["distributed_backend"] == "fsdp2" and point_optimizer["impl"] != "adamw":
            raise ValueError(f"point {point['name']} selects Muon but FSDP2 requires AdamW")
        if model["tie_embedding"] and point_optimizer["impl"] != "adamw":
            raise ValueError(f"point {point['name']} tied embeddings require AdamW")
        if model["qkv_fusion"] and point_optimizer["impl"] != "adamw":
            raise ValueError(f"point {point['name']} qkv_fusion requires AdamW")
        point_optimizer["fingerprint"] = canonical_json_sha256(
            {"schema": "nanochat.scaling_optimizer.v1", "optimizer": point_optimizer},
            ensure_ascii=False,
        )
        models.append(model)
        point_optimizers[point["name"]] = point_optimizer
    actual_parameter_counts = [model["actual_parameters"] for model in models]
    if len(actual_parameter_counts) != len(set(actual_parameter_counts)):
        raise ValueError(
            "parameter_points resolve to duplicate actual model sizes; choose farther-apart "
            "targets or explicit depth/n_embd values"
        )

    config_fingerprint = canonical_json_sha256(config, ensure_ascii=False)
    runs = []
    run_ids = set()
    for budget in budgets:
        for model in models:
            optimizer = point_optimizers[model["name"]]
            for seed in seeds:
                run_id = f"{experiment}:{budget['name']}:{model['name']}:seed{seed}"
                model_tag = f"{experiment}-{budget['name']}-{model['name']}-s{seed}"
                if run_id in run_ids:
                    raise RuntimeError(f"duplicate derived run id: {run_id}")
                _safe_name(model_tag, "derived model tag")
                run_ids.add(run_id)
                profile_path = str(Path(output_root, "profiles", model_tag + ".jsonl"))
                log_path = str(Path(output_root, "logs", model_tag + ".log"))
                command = _base_train_command(
                    command_prefix=command_prefix,
                    seed=seed,
                    model_tag=model_tag,
                    profile_path=profile_path,
                    artifacts=artifacts,
                    model=model,
                    optimizer=optimizer,
                    training=training,
                    budget=budget,
                )
                _planned_base_train_argv(command, name=f"derived command for {run_id}")
                bindings = _run_bindings(
                    config_fingerprint=config_fingerprint,
                    model=model,
                    optimizer=optimizer,
                    budget=budget,
                    artifacts=artifacts,
                )
                run_core = {
                    "run_id": run_id,
                    "model_tag": model_tag,
                    "point": model["name"],
                    "seed": seed,
                    "budget": budget["name"],
                    "bindings": bindings,
                    "command": command,
                    "environment": {"NANOCHAT_BASE_DIR": base_dir},
                }
                run_fingerprint = canonical_json_sha256(
                    {"schema": "nanochat.scaling_run.v1", **run_core},
                    ensure_ascii=False,
                )
                runs.append(
                    {
                        **run_core,
                        "run_fingerprint": run_fingerprint,
                        "log_path": log_path,
                        "profile_path": profile_path,
                        "execution_status": "not_started",
                        "evidence_level": "command_plan_only_no_training_executed",
                    }
                )
    plan = {
        "schema": SCALING_PLAN_SCHEMA,
        "experiment": experiment,
        "training_artifacts_created": False,
        "trained": False,
        "executed_runs": 0,
        "evidence_level": "plan_only_no_training_executed",
        "execution_default": "dry_run",
        "execution_opt_in": "SCALING_EXECUTE=1",
        "data_governance_level": (
            "frozen_catalog_and_p0_audit"
            if artifacts["data_catalog_fingerprint"] is not None
            else "p0_audit_only"
        ),
        "config_fingerprint": config_fingerprint,
        "command_prefix": list(command_prefix),
        "base_dir": base_dir,
        "output_root": output_root,
        "artifacts": artifacts,
        "training": training,
        "architecture_family": architecture,
        "optimizer_base": optimizer_base,
        "seeds": seeds,
        "budgets": budgets,
        "models": models,
        "point_optimizers": point_optimizers,
        "fit_contract": fit,
        "result_contract": {
            "schema": SCALING_RESULT_SCHEMA,
            "required_fields": [
                "schema",
                "plan_fingerprint",
                "run_fingerprint",
                "run_id",
                "status",
                "bindings",
                "metrics",
                "actual",
                "failure",
                "profile_identity",
            ],
            "required_statuses": ["completed", "failed"],
            "completed_actual_fields": [
                "parameter_count",
                "training_tokens",
                "training_flops",
                "training_contract_fingerprint",
            ],
            "completed_failure_value": None,
            "completed_profile_identity_fields": ["path", "bytes", "sha256"],
            "failed_failure_fields": ["stage", "type", "message"],
            "fit_metric": fit["metric"],
            "note": "A plan is not a result; only separately supplied bound JSONL rows aggregate.",
        },
        "runs": runs,
    }
    plan["plan_fingerprint"] = canonical_json_sha256(plan, ensure_ascii=False)
    return plan


def validate_scaling_plan(plan: Mapping[str, object]) -> dict[str, Any]:
    plan = _mapping(plan, "plan")
    if plan.get("schema") != SCALING_PLAN_SCHEMA:
        raise ValueError(f"unsupported plan schema: {plan.get('schema')!r}")
    expected = plan.get("plan_fingerprint")
    if not is_sha256_fingerprint(expected):
        raise ValueError("plan has no valid plan_fingerprint")
    canonical = dict(plan)
    canonical.pop("plan_fingerprint", None)
    actual = canonical_json_sha256(canonical, ensure_ascii=False)
    if expected != actual:
        raise ValueError(f"plan_fingerprint mismatch: expected={expected}, actual={actual}")
    if (
        plan.get("trained") is not False
        or plan.get("executed_runs") != 0
        or plan.get("evidence_level") != "plan_only_no_training_executed"
    ):
        raise ValueError("a scaling plan must not claim training execution or result evidence")
    base_dir = _external_directory(plan.get("base_dir"), "plan.base_dir")
    output_root = _external_directory(plan.get("output_root"), "plan.output_root")
    base_path = Path(base_dir)
    output_path = Path(output_root)
    if _is_within(output_path, base_path) or _is_within(base_path, output_path):
        raise ValueError("plan.base_dir and plan.output_root must be disjoint directory trees")
    command_prefix = plan.get("command_prefix")
    if (
        not isinstance(command_prefix, list)
        or not command_prefix
        or any(not isinstance(part, str) or not part for part in command_prefix)
    ):
        raise ValueError("plan.command_prefix must be a non-empty list of command strings")
    if plan.get("data_governance_level") != "frozen_catalog_and_p0_audit":
        raise ValueError("scaling plans require a frozen catalog and a successful P0 data audit")
    runs = plan.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("plan.runs must be non-empty")
    models = plan.get("models")
    budgets = plan.get("budgets")
    seeds = plan.get("seeds")
    point_optimizers = plan.get("point_optimizers")
    artifacts = plan.get("artifacts")
    if not isinstance(models, list) or not models:
        raise ValueError("plan.models must be non-empty")
    if not isinstance(budgets, list) or not budgets:
        raise ValueError("plan.budgets must be non-empty")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("plan.seeds must be non-empty")
    if not isinstance(point_optimizers, Mapping) or not isinstance(artifacts, Mapping):
        raise ValueError("plan optimizer/artifact contracts must be objects")
    training = _normalize_training(plan.get("training"))
    if plan.get("training") != training:
        raise ValueError("plan.training is not canonical")
    fit_contract = _normalize_fit(plan.get("fit_contract"))
    if plan.get("fit_contract") != fit_contract:
        raise ValueError("plan.fit_contract is not canonical")
    if len(models) < fit_contract["min_points"]:
        raise ValueError("plan has too few distinct model points for its fit contract")
    for field in (
        "data_fingerprint",
        "data_catalog_fingerprint",
        "training_manifest_fingerprint",
        "corpus_fingerprint",
        "parquet_catalog_binding_fingerprint",
    ):
        if not is_sha256_fingerprint(artifacts.get(field)):
            raise ValueError(f"plan.artifacts.{field} is invalid")
    catalog_file_identity = artifacts.get("data_catalog_file_identity")
    catalog_verification = artifacts.get("data_catalog_verification")
    try:
        expected_catalog_binding = governance_catalog_binding(
            catalog_file_identity,
            catalog_verification,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"plan catalog evidence is invalid: {exc}") from exc
    expected_binding_fingerprint = canonical_json_sha256(
        expected_catalog_binding,
        ensure_ascii=False,
    )
    if artifacts.get("parquet_catalog_binding_fingerprint") != expected_binding_fingerprint:
        raise ValueError("plan Parquet/catalog binding fingerprint is inconsistent")
    for artifact_field, verification_field in (
        ("data_catalog_fingerprint", "catalog_fingerprint"),
        ("training_manifest_fingerprint", "manifest_fingerprint"),
        ("corpus_fingerprint", "corpus_fingerprint"),
        ("tokenizer_fingerprint", "tokenizer_fingerprint"),
    ):
        if artifacts.get(artifact_field) != catalog_verification.get(verification_field):
            raise ValueError(
                f"plan.artifacts.{artifact_field} disagrees with catalog verification"
            )
    config_fingerprint = plan.get("config_fingerprint")
    if not is_sha256_fingerprint(config_fingerprint):
        raise ValueError("plan.config_fingerprint is invalid")

    model_by_name = {}
    actual_parameter_counts = set()
    for index, raw_model in enumerate(models):
        model = _mapping(raw_model, f"plan.models[{index}]")
        name = _safe_name(model.get("name"), f"plan.models[{index}].name")
        if name in model_by_name:
            raise ValueError(f"plan has duplicate model point {name!r}")
        fingerprint = model.get("fingerprint")
        model_identity = dict(model)
        model_identity.pop("fingerprint", None)
        actual_model_fingerprint = canonical_json_sha256(
            {"schema": "nanochat.scaling_architecture.v1", "model": model_identity},
            ensure_ascii=False,
        )
        if fingerprint != actual_model_fingerprint:
            raise ValueError(f"plan model {name!r} fingerprint mismatch")
        actual_parameters = _positive_int(
            model.get("actual_parameters"),
            f"plan.models[{index}].actual_parameters",
        )
        if actual_parameters in actual_parameter_counts:
            raise ValueError("plan model points must have distinct actual parameter counts")
        actual_parameter_counts.add(actual_parameters)
        model_by_name[name] = model

    budget_by_name = {}
    total_batch_size = training["total_batch_size"]
    normalized_budgets = _normalize_budgets(
        [
            {
                key: budget[key]
                for key in ("name", "mode", "value", "tolerance_ratio")
                if key in budget
            }
            if isinstance(budget, Mapping)
            else budget
            for budget in budgets
        ],
        total_batch_size=total_batch_size,
    )
    if budgets != normalized_budgets:
        raise ValueError("plan.budgets is not canonical")
    for index, raw_budget in enumerate(budgets):
        budget = _mapping(raw_budget, f"plan.budgets[{index}]")
        name = _safe_name(budget.get("name"), f"plan.budgets[{index}].name")
        if name in budget_by_name:
            raise ValueError(f"plan has duplicate budget {name!r}")
        actual_budget_fingerprint = canonical_json_sha256(
            {
                "schema": "nanochat.scaling_budget.v1",
                "name": name,
                "mode": budget.get("mode"),
                "value": budget.get("value"),
                "tolerance_ratio": budget.get("tolerance_ratio"),
                "total_batch_size": total_batch_size,
            },
            ensure_ascii=False,
        )
        if budget.get("fingerprint") != actual_budget_fingerprint:
            raise ValueError(f"plan budget {name!r} fingerprint mismatch")
        budget_by_name[name] = budget

    normalized_seeds = _normalize_seeds(seeds)
    if len(normalized_seeds) < fit_contract["min_seeds_per_point"]:
        raise ValueError("plan has too few seeds per point for its fit contract")
    optimizer_by_point = {}
    for name, raw_optimizer in point_optimizers.items():
        if name not in model_by_name:
            raise ValueError(f"plan optimizer references unknown model point {name!r}")
        optimizer = _mapping(raw_optimizer, f"plan.point_optimizers.{name}")
        optimizer_identity = dict(optimizer)
        fingerprint = optimizer_identity.pop("fingerprint", None)
        actual_optimizer_fingerprint = canonical_json_sha256(
            {"schema": "nanochat.scaling_optimizer.v1", "optimizer": optimizer_identity},
            ensure_ascii=False,
        )
        if fingerprint != actual_optimizer_fingerprint:
            raise ValueError(f"plan optimizer for point {name!r} fingerprint mismatch")
        optimizer_by_point[name] = optimizer
    if set(optimizer_by_point) != set(model_by_name):
        raise ValueError("plan must contain exactly one optimizer contract per model point")

    expected_combinations = {
        (budget_name, point_name, seed)
        for budget_name in budget_by_name
        for point_name in model_by_name
        for seed in normalized_seeds
    }
    observed_combinations = set()
    run_ids = set()
    model_tags = set()
    run_core_fields = (
        "run_id",
        "model_tag",
        "point",
        "seed",
        "budget",
        "bindings",
        "command",
        "environment",
    )
    for index, raw_run in enumerate(runs):
        run = _mapping(raw_run, f"plan.runs[{index}]")
        try:
            point_name = _safe_name(run["point"], f"plan.runs[{index}].point")
            budget_name = _safe_name(run["budget"], f"plan.runs[{index}].budget")
            seed = _nonnegative_int(run["seed"], f"plan.runs[{index}].seed")
            run_id = _text(run["run_id"], f"plan.runs[{index}].run_id")
            model_tag = _safe_name(run["model_tag"], f"plan.runs[{index}].model_tag")
        except KeyError as exc:
            raise ValueError(f"plan.runs[{index}] is missing {exc.args[0]!r}") from exc
        combination = (budget_name, point_name, seed)
        if combination not in expected_combinations:
            raise ValueError(f"plan.runs[{index}] has an unknown budget/point/seed combination")
        if combination in observed_combinations:
            raise ValueError(f"plan has duplicate run combination {combination!r}")
        if run_id in run_ids or model_tag in model_tags:
            raise ValueError("plan run_id and model_tag values must be unique")
        observed_combinations.add(combination)
        run_ids.add(run_id)
        model_tags.add(model_tag)
        expected_bindings = _run_bindings(
            config_fingerprint=config_fingerprint,
            model=model_by_name[point_name],
            optimizer=optimizer_by_point[point_name],
            budget=budget_by_name[budget_name],
            artifacts=artifacts,
        )
        if run.get("bindings") != expected_bindings:
            raise ValueError(f"plan.runs[{index}].bindings do not match plan identities")
        command = run.get("command")
        environment = run.get("environment")
        _planned_base_train_argv(command, name=f"plan.runs[{index}].command")
        if not isinstance(environment, Mapping) or any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            for key, value in environment.items()
        ):
            raise ValueError(f"plan.runs[{index}].environment must map strings to strings")
        if dict(environment) != {"NANOCHAT_BASE_DIR": base_dir}:
            raise ValueError(f"plan.runs[{index}].environment must bind the exact base_dir")
        expected_profile = Path(output_root, "profiles", model_tag + ".jsonl").resolve(
            strict=False
        )
        expected_log = Path(output_root, "logs", model_tag + ".log").resolve(strict=False)
        actual_profile = Path(
            _text(run.get("profile_path"), f"plan.runs[{index}].profile_path")
        ).expanduser().resolve(strict=False)
        actual_log = Path(
            _text(run.get("log_path"), f"plan.runs[{index}].log_path")
        ).expanduser().resolve(strict=False)
        if actual_profile != expected_profile or actual_log != expected_log:
            raise ValueError(
                f"plan.runs[{index}] log/profile paths must remain under output_root"
            )
        expected_command = _base_train_command(
            command_prefix=command_prefix,
            seed=seed,
            model_tag=model_tag,
            profile_path=str(expected_profile),
            artifacts=artifacts,
            model=model_by_name[point_name],
            optimizer=optimizer_by_point[point_name],
            training=training,
            budget=budget_by_name[budget_name],
        )
        if command != expected_command:
            mismatch = next(
                (
                    position
                    for position, (actual_token, expected_token) in enumerate(
                        zip(command, expected_command, strict=False)
                    )
                    if actual_token != expected_token
                ),
                min(len(command), len(expected_command)),
            )
            actual_token = command[mismatch] if mismatch < len(command) else "<missing>"
            expected_token = (
                expected_command[mismatch] if mismatch < len(expected_command) else "<end>"
            )
            raise ValueError(
                f"plan.runs[{index}].command differs from canonical fields at token "
                f"{mismatch}: actual={actual_token!r}, expected={expected_token!r}"
            )
        run_core = {field: run[field] for field in run_core_fields}
        actual_run_fingerprint = canonical_json_sha256(
            {"schema": "nanochat.scaling_run.v1", **run_core},
            ensure_ascii=False,
        )
        if run.get("run_fingerprint") != actual_run_fingerprint:
            raise ValueError(f"plan.runs[{index}].run_fingerprint mismatch")
        if (
            run.get("execution_status") != "not_started"
            or run.get("evidence_level") != "command_plan_only_no_training_executed"
        ):
            raise ValueError(f"plan.runs[{index}] must remain an unexecuted command plan")
    if observed_combinations != expected_combinations:
        raise ValueError("plan.runs does not cover the complete budget/point/seed matrix")
    return plan


def shell_script_for_plan(plan: Mapping[str, object]) -> str:
    """Return a launcher that only prints commands unless explicitly opted in."""
    plan = validate_scaling_plan(plan)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# This file is a command plan, not evidence of completed training.",
        'if [[ "${SCALING_EXECUTE:-0}" != "1" ]]; then',
        "  echo 'DRY RUN: no training command will execute.'",
        "  echo 'Review the authenticated JSON plan, then opt in with SCALING_EXECUTE=1.'",
    ]
    for run in plan["runs"]:
        env_command = [
            "env",
            *[f"{key}={value}" for key, value in sorted(run["environment"].items())],
            *run["command"],
        ]
        lines.append(f"  echo {shlex.quote('[DRY RUN] ' + shlex.join(env_command))}")
    lines += ["  exit 0", "fi", ""]
    log_dir = str(Path(plan["output_root"], "logs"))
    profile_dir = str(Path(plan["output_root"], "profiles"))
    lines.append(f"mkdir -p {shlex.quote(log_dir)} {shlex.quote(profile_dir)}")
    for run in plan["runs"]:
        env_command = [
            "env",
            *[f"{key}={value}" for key, value in sorted(run["environment"].items())],
            *run["command"],
        ]
        lines.append(f"echo {shlex.quote('[' + run['run_id'] + ']')}")
        lines.append(
            f"{shlex.join(env_command)} 2>&1 | tee {shlex.quote(run['log_path'])}"
        )
    return "\n".join(lines) + "\n"


def _t95(df: int) -> float:
    if df < 1:
        raise ValueError("confidence interval needs at least one degree of freedom")
    return _T95[df - 1] if df <= len(_T95) else 1.96


def _summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot summarize an empty sample")
    mean = statistics.fmean(values)
    if len(values) == 1:
        return {
            "n": 1,
            "mean": mean,
            "sample_stddev": None,
            "standard_error": None,
            "confidence_interval_95": None,
            "confidence_interval_status": "insufficient_seeds",
        }
    stdev = statistics.stdev(values)
    sem = stdev / math.sqrt(len(values))
    half_width = _t95(len(values) - 1) * sem
    return {
        "n": len(values),
        "mean": mean,
        "sample_stddev": stdev,
        "standard_error": sem,
        "confidence_interval_95": [mean - half_width, mean + half_width],
        "confidence_interval_status": "student_t",
    }


def _power_law_fit(points: Sequence[tuple[int, float]], *, min_points: int) -> dict[str, Any]:
    if len(points) < min_points:
        return {
            "status": "skipped",
            "reason": "insufficient_distinct_parameter_points",
            "required_points": min_points,
            "available_points": len(points),
        }
    if any(parameters <= 0 or metric <= 0 for parameters, metric in points):
        return {
            "status": "skipped",
            "reason": "log_log_fit_requires_positive_parameters_and_metric",
            "required_points": min_points,
            "available_points": len(points),
        }
    xs = [math.log(parameters) for parameters, _ in points]
    ys = [math.log(metric) for _, metric in points]
    x_bar = statistics.fmean(xs)
    y_bar = statistics.fmean(ys)
    sxx = sum((x - x_bar) ** 2 for x in xs)
    if sxx <= 0:
        return {
            "status": "skipped",
            "reason": "parameter_points_are_not_distinct",
            "required_points": min_points,
            "available_points": len(points),
        }
    slope = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys, strict=True)) / sxx
    intercept = y_bar - slope * x_bar
    predictions = [intercept + slope * x for x in xs]
    residuals = [y - prediction for y, prediction in zip(ys, predictions, strict=True)]
    sse = sum(residual * residual for residual in residuals)
    sst = sum((y - y_bar) ** 2 for y in ys)
    degrees = len(points) - 2
    residual_variance = sse / degrees
    slope_se = math.sqrt(residual_variance / sxx)
    intercept_se = math.sqrt(residual_variance * (1 / len(points) + x_bar * x_bar / sxx))
    critical = _t95(degrees)
    slope_ci = [slope - critical * slope_se, slope + critical * slope_se]
    intercept_ci = [
        intercept - critical * intercept_se,
        intercept + critical * intercept_se,
    ]
    return {
        "status": "fit",
        "model": "metric = coefficient * parameters ** exponent",
        "irreducible_floor_fitted": False,
        "points": len(points),
        "coefficient": math.exp(intercept),
        "coefficient_confidence_interval_95": [math.exp(value) for value in intercept_ci],
        "exponent": slope,
        "exponent_confidence_interval_95": slope_ci,
        "alpha_if_written_as_inverse_power": -slope,
        "alpha_confidence_interval_95": [-slope_ci[1], -slope_ci[0]],
        "r_squared_log_space": None if sst == 0 else 1 - sse / sst,
        "residual_degrees_of_freedom": degrees,
    }


def _normalize_file_identity(value: object, name: str) -> dict[str, Any]:
    identity = _mapping(value, name)
    _reject_unknown(identity, {"path", "bytes", "sha256"}, name)
    normalized = {
        "path": _text(identity.get("path"), f"{name}.path"),
        "bytes": _nonnegative_int(identity.get("bytes"), f"{name}.bytes"),
        "sha256": identity.get("sha256"),
    }
    if not is_sha256_fingerprint(normalized["sha256"]):
        raise ValueError(f"{name}.sha256 must be a prefixed SHA-256 digest")
    return normalized


def _expected_profile_user_config(
    *,
    plan: Mapping[str, Any],
    run: Mapping[str, Any],
    model: Mapping[str, Any],
    optimizer: Mapping[str, Any],
    budget: Mapping[str, Any],
) -> dict[str, Any]:
    """Return plan-owned BASE argparse fields that must appear in run_start."""
    training = plan["training"]
    artifacts = plan["artifacts"]
    expected = {
        "seed": run["seed"],
        "model_tag": run["model_tag"],
        "run": run["model_tag"],
        "profile_jsonl": run["profile_path"],
        "data_dir": artifacts["data_dir"],
        "data_audit_report": artifacts["data_audit_report"],
        "data_mix_config": artifacts["data_mix_config"] or "",
        "data_catalog": artifacts["data_catalog"],
        "data_catalog_root": artifacts["data_catalog_root"],
        "allow_unaudited_data": False,
        "resume_from_step": -1,
        "resume_latest": False,
        "resume_best": False,
        "depth": model["n_layer"],
        "aspect_ratio": model["aspect_ratio_cli"],
        "head_dim": model["head_dim"],
        "kv_heads": model["n_kv_head"],
        "max_seq_len": model["sequence_len"],
        "norm_eps": model["norm_eps"],
        "rope_theta": model["rope_theta"],
        "rope_scaling": model["rope_scaling"],
        "rope_scale": model["rope_scale"],
        "attention_pattern": model["attention_pattern"],
        "local_attention_window": model["local_attention_window"],
        "global_attention_tokens": model["global_attention_tokens"],
        "qk_norm": model["qk_norm"],
        "mlp_activation": model["mlp_activation"],
        "mlp_hidden_mult": model["mlp_hidden_mult"],
        "tie_embedding": model["tie_embedding"],
        "lm_head_bias": model["lm_head_bias"],
        "qkv_fusion": model["qkv_fusion"],
        "residual_init": model["residual_init"],
        "optimizer_impl": optimizer["impl"],
        "weight_decay": optimizer["weight_decay"],
        "grad_clip_norm": optimizer["grad_clip_norm"],
        "device_batch_size": training["device_batch_size"],
        "total_batch_size": training["total_batch_size"],
        "device_type": training["device_type"],
        "hardware_preset_requested": training["hardware_preset"],
        "distributed_backend": training["distributed_backend"],
        "compile": training["compile"],
        "eval_every": training["eval_every"],
        "eval_tokens": training["eval_tokens"],
        "save_every": training["save_every"],
        "core_metric_every": training["core_metric_every"],
        "num_iterations": budget["resolved_steps"] if budget["mode"] == "fixed_tokens" else -1,
        "target_flops": budget["value"] if budget["mode"] == "fixed_flops" else -1.0,
        "target_tokens_per_param": None,
    }
    if optimizer["impl"] == "adamw":
        expected.update(
            {
                "adamw_lr": optimizer["adamw_lr"],
                "adamw_fused": optimizer["adamw_fused"],
            }
        )
    else:
        expected.update(
            {
                "embedding_lr": optimizer["embedding_lr"],
                "unembedding_lr": optimizer["unembedding_lr"],
                "matrix_lr": optimizer["matrix_lr"],
                "adamw_lr": None,
                "adamw_fused": "off",
            }
        )
    return expected


def _same_number(actual: object, expected: float) -> bool:
    return (
        not isinstance(actual, bool)
        and isinstance(actual, (int, float))
        and math.isfinite(float(actual))
        and math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=0.0)
    )


def _completed_profile_step(end: Mapping[str, Any], schedule: Mapping[str, Any]) -> int:
    final_step = _nonnegative_int(end.get("final_step"), "profile run_end.final_step")
    horizon = _positive_int(
        schedule.get("training_horizon_steps"),
        "profile training contract schedule.training_horizon_steps",
    )
    if end.get("early_stop_triggered") is not False or final_step != horizon:
        raise ValueError(
            "scaling profile did not complete its training horizon: "
            f"final_step={final_step}, expected={horizon}, "
            f"early_stop_triggered={end.get('early_stop_triggered')!r}"
        )
    return final_step


def scaling_result_from_profile(
    plan: Mapping[str, object],
    *,
    run_id: str,
    rows: Sequence[object],
    profile_identity: Mapping[str, object],
) -> dict[str, Any]:
    """Build one completed result from a unique, contract-bound BASE profile."""
    plan = validate_scaling_plan(plan)
    run_id = _text(run_id, "run_id")
    run_by_id = {run["run_id"]: run for run in plan["runs"]}
    if run_id not in run_by_id:
        raise ValueError(f"unknown scaling run_id {run_id!r}")
    run = run_by_id[run_id]
    identity = _normalize_file_identity(profile_identity, "profile_identity")
    expected_profile = Path(run["profile_path"]).expanduser().resolve(strict=False)
    actual_profile = Path(identity["path"]).expanduser().resolve(strict=False)
    if actual_profile != expected_profile:
        raise ValueError(
            "profile snapshot path does not match the selected run: "
            f"expected={expected_profile}, actual={actual_profile}"
        )
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("profile rows must be a non-empty sequence")
    records = []
    for index, raw in enumerate(rows, start=1):
        record = _mapping(raw, f"profile row {index}")
        _text(record.get("event"), f"profile row {index}.event")
        records.append(record)
    starts = [(index, row) for index, row in enumerate(records) if row["event"] == "run_start"]
    ends = [(index, row) for index, row in enumerate(records) if row["event"] == "run_end"]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError(
            "profile must contain exactly one run_start and one run_end; "
            f"found run_start={len(starts)}, run_end={len(ends)}"
        )
    start_index, start = starts[0]
    end_index, end = ends[0]
    if start_index != 0 or end_index != len(records) - 1 or start_index >= end_index:
        raise ValueError("profile must start with run_start and end with its unique run_end")
    if start.get("phase") != "base_train" or end.get("phase") != "base_train":
        raise ValueError("profile run_start/run_end phase must be base_train")
    if start.get("model_tag") != run["model_tag"]:
        raise ValueError("profile run_start model_tag does not match the selected run")
    start_seed = _nonnegative_int(start.get("seed"), "profile run_start.seed")
    if start_seed != run["seed"]:
        raise ValueError("profile run_start seed does not match the selected run")
    if start.get("data_fingerprint") != run["bindings"]["data"]:
        raise ValueError("profile run_start data_fingerprint does not match the selected run")
    if start.get("base_data_mix_fingerprint") != run["bindings"]["data_mix"]:
        raise ValueError(
            "profile run_start base_data_mix_fingerprint does not match the selected run"
        )
    planned_argv = _planned_base_train_argv(
        run["command"],
        name=f"plan command for {run_id}",
    )
    if start.get("invocation_argv") != planned_argv:
        raise ValueError(
            "profile run_start invocation_argv does not match the authenticated plan command"
        )
    if start.get("resume_from_step") is not None:
        raise ValueError("scaling profiles must come from fresh, non-resumed BASE runs")
    if start.get("tokenizer_fingerprint") != run["bindings"]["tokenizer"]:
        raise ValueError("profile run_start tokenizer fingerprint does not match the plan")
    if start.get("data_audit") != plan["artifacts"]["data_audit_file_identity"]:
        raise ValueError("profile run_start data-audit snapshot does not match the plan")
    expected_catalog_evidence = {
        "schema": "nanochat.base_training_data_catalog_binding.v1",
        "file_identity": plan["artifacts"]["data_catalog_file_identity"],
        "verification": plan["artifacts"]["data_catalog_verification"],
    }
    if start.get("data_catalog") != expected_catalog_evidence:
        raise ValueError("profile run_start frozen data-catalog evidence does not match the plan")

    profile_model_config = _mapping(start.get("model_config"), "profile run_start.model_config")
    try:
        runtime_model = asdict(GPTConfig(**profile_model_config).validate())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"profile run_start.model_config is invalid: {exc}") from exc
    model = next(model for model in plan["models"] if model["name"] == run["point"])
    optimizer = plan["point_optimizers"][run["point"]]
    budget = next(budget for budget in plan["budgets"] if budget["name"] == run["budget"])
    non_structural_runtime_fields = {
        "activation_checkpointing_mode",
        "activation_checkpointing_interval",
        "activation_checkpointing_layers",
    }
    for field in asdict(GPTConfig()):
        if field in non_structural_runtime_fields:
            continue
        if runtime_model[field] != model[field]:
            raise ValueError(
                f"profile run_start model_config.{field} does not match the planned architecture"
            )

    profile_user_config = _mapping(
        start.get("user_config"),
        "profile run_start.user_config",
    )
    expected_user_config = _expected_profile_user_config(
        plan=plan,
        run=run,
        model=model,
        optimizer=optimizer,
        budget=budget,
    )
    for field, expected_value in expected_user_config.items():
        if profile_user_config.get(field) != expected_value:
            raise ValueError(
                f"profile run_start user_config.{field} does not match the canonical plan: "
                f"actual={profile_user_config.get(field)!r}, expected={expected_value!r}"
            )

    training_contract = _mapping(
        start.get("training_contract"),
        "profile run_start.training_contract",
    )
    try:
        validate_training_contract_integrity(training_contract)
    except ValueError as exc:
        raise ValueError(f"profile run_start training contract is invalid: {exc}") from exc
    if training_contract.get("phase") != "base_train":
        raise ValueError("profile run_start training contract phase must be base_train")
    contract_configuration = _mapping(
        training_contract.get("configuration"),
        "profile run_start.training_contract.configuration",
    )
    contract_runtime = _mapping(
        training_contract.get("runtime"),
        "profile run_start.training_contract.runtime",
    )
    if contract_configuration.get("seed") != run["seed"]:
        raise ValueError("profile training contract seed does not match the plan")
    if contract_configuration.get("compile") is not plan["training"]["compile"]:
        raise ValueError("profile training contract compile policy does not match the plan")
    contract_optimizer = _mapping(
        contract_configuration.get("optimizer"),
        "profile run_start.training_contract.configuration.optimizer",
    )
    if contract_optimizer.get("implementation") != optimizer["impl"]:
        raise ValueError("profile training contract optimizer implementation does not match")
    for field in ("weight_decay", "grad_clip_norm"):
        if not _same_number(contract_optimizer.get(field), optimizer[field]):
            raise ValueError(f"profile training contract optimizer {field} does not match")
    if contract_optimizer.get("experimental_muon_extensions") != []:
        raise ValueError("scaling runs do not permit experimental Muon optimizer extensions")
    if optimizer["impl"] == "adamw":
        lr_scale = math.sqrt(plan["training"]["total_batch_size"] / (2**19))
        if not _same_number(
            contract_optimizer.get("adamw_lr"),
            optimizer["adamw_lr"] * lr_scale,
        ):
            raise ValueError("profile training contract applied AdamW LR does not match the plan")
        if contract_optimizer.get("adamw_fused") != optimizer["adamw_fused"]:
            raise ValueError("profile training contract AdamW fused policy does not match")
        fused_resolved = _bool(
            contract_optimizer.get("adamw_fused_resolved"),
            "profile training contract optimizer.adamw_fused_resolved",
        )
        if optimizer["adamw_fused"] == "on" and not fused_resolved:
            raise ValueError("profile did not resolve required fused AdamW execution")
        if optimizer["adamw_fused"] == "off" and fused_resolved:
            raise ValueError("profile resolved fused AdamW despite an off policy")
    else:
        for field in ("embedding_lr", "unembedding_lr", "matrix_lr"):
            if not _same_number(contract_optimizer.get(field), optimizer[field]):
                raise ValueError(f"profile training contract Muon {field} does not match")
        if contract_optimizer.get("adamw_lr") is not None:
            raise ValueError("Muon scaling profile unexpectedly reports an AdamW LR")

    contract_batching = _mapping(
        contract_configuration.get("batching"),
        "profile run_start.training_contract.configuration.batching",
    )
    for field in ("device_batch_size", "total_batch_size"):
        if contract_batching.get(field) != plan["training"][field]:
            raise ValueError(f"profile training contract batching {field} does not match")
    if contract_batching.get("batch_size_schedule") != "":
        raise ValueError("scaling runs require the planned constant total batch size")

    contract_evaluation = _mapping(
        contract_configuration.get("evaluation"),
        "profile run_start.training_contract.configuration.evaluation",
    )
    for field in ("eval_every", "eval_tokens", "core_metric_every"):
        if contract_evaluation.get(field) != plan["training"][field]:
            raise ValueError(f"profile training contract evaluation {field} does not match")
    if contract_configuration.get("allow_unaudited_data") is not False:
        raise ValueError("scaling profile training contract permits unaudited data")
    contract_schedule = _mapping(
        contract_configuration.get("schedule"),
        "profile run_start.training_contract.configuration.schedule",
    )
    if (
        budget["mode"] == "fixed_tokens"
        and contract_schedule.get("training_horizon_steps") != budget["resolved_steps"]
    ):
        raise ValueError("profile training contract fixed-token horizon does not match the plan")
    if contract_runtime.get("model_config") != profile_model_config:
        raise ValueError("profile model_config disagrees with its training contract")
    if contract_runtime.get("device_type") != plan["training"]["device_type"]:
        raise ValueError("profile training contract device type does not match the plan")
    if contract_runtime.get("distributed_backend") != plan["training"]["distributed_backend"]:
        raise ValueError("profile training contract distributed backend does not match the plan")
    if contract_runtime.get("tokenizer_fingerprint") != run["bindings"]["tokenizer"]:
        raise ValueError("profile training contract tokenizer fingerprint does not match the plan")
    if contract_runtime.get("data_audit_sha256") != run["bindings"]["data_audit_file"]:
        raise ValueError("profile training contract data-audit fingerprint does not match the plan")
    runtime_mix = contract_runtime.get("base_data_mix")
    runtime_mix_fingerprint = (
        runtime_mix.get("fingerprint") if isinstance(runtime_mix, Mapping) else None
    )
    if runtime_mix_fingerprint != run["bindings"]["data_mix"]:
        raise ValueError("profile training contract data-mix fingerprint does not match the plan")
    fit_metric = plan["fit_contract"]["metric"]
    if fit_metric != "validation_bpb":
        raise ValueError(
            "collect-profile can derive only validation_bpb from run_end.min_val_bpb; "
            f"the plan requests {fit_metric!r}"
        )
    parameter_count = _positive_int(end.get("parameter_count"), "profile run_end.parameter_count")
    training_tokens = _positive_int(
        end.get("total_training_tokens_seen"),
        "profile run_end.total_training_tokens_seen",
    )
    training_flops = _positive_float(
        end.get("total_training_flops_seen"),
        "profile run_end.total_training_flops_seen",
    )
    validation_bpb = _positive_float(end.get("min_val_bpb"), "profile run_end.min_val_bpb")
    final_step = _completed_profile_step(end, contract_schedule)
    if parameter_count != model["actual_parameters"]:
        raise ValueError(
            "profile run_end parameter_count does not match the planned architecture: "
            f"reported={parameter_count}, planned={model['actual_parameters']}"
        )
    actual_budget = training_tokens if budget["mode"] == "fixed_tokens" else training_flops
    relative_budget_error = abs(actual_budget - budget["value"]) / budget["value"]
    if relative_budget_error > budget["tolerance_ratio"]:
        raise ValueError(
            f"profile run_end {budget['mode']} budget mismatch: actual={actual_budget}, "
            f"requested={budget['value']}, relative_error={relative_budget_error:.6g}, "
            f"tolerance={budget['tolerance_ratio']:.6g}"
        )
    return {
        "schema": SCALING_RESULT_SCHEMA,
        "plan_fingerprint": plan["plan_fingerprint"],
        "run_fingerprint": run["run_fingerprint"],
        "run_id": run_id,
        "status": "completed",
        "bindings": run["bindings"],
        "metrics": {"validation_bpb": validation_bpb},
        "actual": {
            "parameter_count": parameter_count,
            "training_tokens": training_tokens,
            "training_flops": training_flops,
            "profile_final_step": final_step,
            "profile_stop_reason": end.get("stop_reason"),
            "profile_early_stop_triggered": end.get("early_stop_triggered"),
            "training_contract_fingerprint": training_contract["fingerprint"],
        },
        "failure": None,
        "profile_identity": identity,
    }


def _validate_result_row(
    row: object,
    *,
    source: str,
    run: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    row = _mapping(row, source)
    required = {
        "schema",
        "plan_fingerprint",
        "run_fingerprint",
        "run_id",
        "status",
        "bindings",
        "metrics",
        "actual",
        "failure",
        "profile_identity",
    }
    if set(row) != required:
        raise ValueError(f"{source} must contain exactly {sorted(required)}")
    if row["schema"] != SCALING_RESULT_SCHEMA:
        raise ValueError(f"{source} has unsupported schema {row['schema']!r}")
    for key in ("plan_fingerprint", "run_fingerprint", "run_id", "bindings"):
        expected = plan["plan_fingerprint"] if key == "plan_fingerprint" else run[key]
        if row[key] != expected:
            raise ValueError(f"{source}.{key} does not match the authenticated plan")
    status = _choice(row["status"], f"{source}.status", {"completed", "failed"})
    metrics = _mapping(row["metrics"], f"{source}.metrics")
    for name, value in metrics.items():
        _text(name, f"{source}.metrics key")
        _finite_float(value, f"{source}.metrics.{name}")
    actual = _mapping(row["actual"], f"{source}.actual")
    failure = row["failure"]
    profile_identity = row["profile_identity"]
    if status == "failed":
        failure = _mapping(failure, f"{source}.failure")
        for key in ("stage", "type", "message"):
            _text(failure.get(key), f"{source}.failure.{key}")
        if profile_identity is not None:
            profile_identity = _normalize_file_identity(
                profile_identity,
                f"{source}.profile_identity",
            )
    elif failure is not None:
        raise ValueError(f"{source}.failure must be null for completed results")
    else:
        profile_identity = _normalize_file_identity(
            profile_identity,
            f"{source}.profile_identity",
        )
        if profile_identity["bytes"] == 0:
            raise ValueError(f"{source}.profile_identity must describe a non-empty profile")
        if not is_sha256_fingerprint(actual.get("training_contract_fingerprint")):
            raise ValueError(
                f"{source}.actual.training_contract_fingerprint must be a SHA-256 digest"
            )
    if profile_identity is not None:
        expected_profile = Path(run["profile_path"]).expanduser().resolve(strict=False)
        actual_profile = Path(profile_identity["path"]).expanduser().resolve(strict=False)
        if actual_profile != expected_profile:
            raise ValueError(f"{source}.profile_identity.path does not match the planned run")
    return {
        **row,
        "status": status,
        "metrics": metrics,
        "actual": actual,
        "failure": failure,
        "profile_identity": profile_identity,
    }


def aggregate_scaling_results(
    plan: Mapping[str, object],
    rows: Sequence[object],
    *,
    result_source_identity: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Aggregate contract-bound JSONL result rows and fit per-budget power laws."""
    plan = validate_scaling_plan(plan)
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise TypeError("rows must be a sequence of result objects")
    normalized_source_identity = None
    if result_source_identity is not None:
        normalized_source_identity = _normalize_file_identity(
            result_source_identity,
            "result_source_identity",
        )
    run_by_id = {run["run_id"]: run for run in plan["runs"]}
    model_by_name = {model["name"]: model for model in plan["models"]}
    budget_by_name = {budget["name"]: budget for budget in plan["budgets"]}
    observed = {}
    failures = []
    usable = []
    for index, raw in enumerate(rows, start=1):
        if not isinstance(raw, Mapping):
            raise TypeError(f"results row {index} must be an object")
        run_id = raw.get("run_id")
        if run_id not in run_by_id:
            raise ValueError(f"results row {index} references unknown run_id {run_id!r}")
        if run_id in observed:
            raise ValueError(f"duplicate result row for run_id {run_id!r}")
        row = _validate_result_row(
            raw,
            source=f"results row {index}",
            run=run_by_id[run_id],
            plan=plan,
        )
        observed[run_id] = row
        if row["status"] == "failed":
            failures.append({"run_id": run_id, "kind": "reported_failure", **row["failure"]})
            continue
        model = model_by_name[run_by_id[run_id]["point"]]
        budget = budget_by_name[run_by_id[run_id]["budget"]]
        actual = row["actual"]
        try:
            parameter_count = _positive_int(
                actual.get("parameter_count"), f"{run_id}.actual.parameter_count"
            )
            training_tokens = _positive_int(
                actual.get("training_tokens"), f"{run_id}.actual.training_tokens"
            )
            training_flops = _positive_float(
                actual.get("training_flops"), f"{run_id}.actual.training_flops"
            )
        except (TypeError, ValueError) as exc:
            failures.append(
                {
                    "run_id": run_id,
                    "kind": "invalid_completed_result",
                    "stage": "aggregation",
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            continue
        if parameter_count != model["actual_parameters"]:
            failures.append(
                {
                    "run_id": run_id,
                    "kind": "parameter_contract_mismatch",
                    "stage": "aggregation",
                    "type": "ContractMismatch",
                    "message": (
                        f"reported parameter_count={parameter_count}, "
                        f"planned={model['actual_parameters']}"
                    ),
                }
            )
            continue
        actual_budget = training_tokens if budget["mode"] == "fixed_tokens" else training_flops
        relative_budget_error = abs(actual_budget - budget["value"]) / budget["value"]
        if relative_budget_error > budget["tolerance_ratio"]:
            failures.append(
                {
                    "run_id": run_id,
                    "kind": "budget_contract_mismatch",
                    "stage": "aggregation",
                    "type": "ContractMismatch",
                    "message": (
                        f"actual {budget['mode']}={actual_budget}, requested={budget['value']}, "
                        f"relative_error={relative_budget_error:.6g} exceeds "
                        f"tolerance={budget['tolerance_ratio']:.6g}"
                    ),
                }
            )
            continue
        usable.append(
            {
                **row,
                "point": run_by_id[run_id]["point"],
                "budget": run_by_id[run_id]["budget"],
                "seed": run_by_id[run_id]["seed"],
                "parameter_count": parameter_count,
                "training_tokens": training_tokens,
                "training_flops": training_flops,
                "relative_budget_error": relative_budget_error,
            }
        )
    for run_id in sorted(set(run_by_id) - set(observed)):
        failures.append(
            {
                "run_id": run_id,
                "kind": "missing_result",
                "stage": "result_collection",
                "type": "MissingResult",
                "message": "planned run has no JSONL result row; no training completion is inferred",
            }
        )

    metric_name = plan["fit_contract"]["metric"]
    invalid_fit_metric_run_ids = set()
    for row in usable:
        if metric_name not in row["metrics"]:
            failures.append(
                {
                    "run_id": row["run_id"],
                    "kind": "missing_fit_metric",
                    "stage": "aggregation",
                    "type": "MissingMetric",
                    "message": f"completed result does not report required metric {metric_name!r}",
                }
            )
            invalid_fit_metric_run_ids.add(row["run_id"])
        elif float(row["metrics"][metric_name]) <= 0:
            failures.append(
                {
                    "run_id": row["run_id"],
                    "kind": "invalid_fit_metric",
                    "stage": "aggregation",
                    "type": "InvalidMetric",
                    "message": (
                        f"power-law fit metric {metric_name!r} must be positive for log space"
                    ),
                }
            )
            invalid_fit_metric_run_ids.add(row["run_id"])
    fit_usable = [
        row for row in usable if row["run_id"] not in invalid_fit_metric_run_ids
    ]
    result_gate_passed = not failures
    summaries = []
    for budget in plan["budgets"]:
        for model in plan["models"]:
            selected = [
                row
                for row in fit_usable
                if row["budget"] == budget["name"]
                and row["point"] == model["name"]
                and metric_name in row["metrics"]
            ]
            values = [float(row["metrics"][metric_name]) for row in selected]
            summary = None if not values else _summary(values)
            summaries.append(
                {
                    "budget": budget["name"],
                    "budget_mode": budget["mode"],
                    "point": model["name"],
                    "target_parameters": model["target_parameters"],
                    "actual_parameters": model["actual_parameters"],
                    "completed_seeds": sorted(row["seed"] for row in selected),
                    "metric": metric_name,
                    "metric_summary": summary,
                    "fit_eligible": bool(
                        summary
                        and summary["n"] >= plan["fit_contract"]["min_seeds_per_point"]
                    ),
                }
            )

    fits = []
    for budget in plan["budgets"]:
        eligible = [
            summary
            for summary in summaries
            if summary["budget"] == budget["name"] and summary["fit_eligible"]
        ]
        points_for_fit = [
            (summary["actual_parameters"], summary["metric_summary"]["mean"])
            for summary in eligible
        ]
        fits.append(
            {
                "budget": budget["name"],
                "budget_mode": budget["mode"],
                "metric": metric_name,
                "fit": (
                    _power_law_fit(
                        points_for_fit,
                        min_points=plan["fit_contract"]["min_points"],
                    )
                    if result_gate_passed
                    else {
                        "status": "blocked",
                        "reason": "result_gate_failed",
                        "required_points": plan["fit_contract"]["min_points"],
                        "available_points": len(points_for_fit),
                    }
                ),
                "eligible_points": [summary["point"] for summary in eligible],
            }
        )
    failure_kinds = {}
    for failure in failures:
        kind = failure["kind"]
        failure_kinds[kind] = failure_kinds.get(kind, 0) + 1
    rejected_run_ids = sorted({failure["run_id"] for failure in failures})
    aggregate = {
        "schema": SCALING_AGGREGATE_SCHEMA,
        "plan_fingerprint": plan["plan_fingerprint"],
        "experiment": plan["experiment"],
        "evidence_level": "reported_results_bound_to_plan_not_independently_reproduced",
        "plan_is_training_evidence": False,
        "planned_runs": len(plan["runs"]),
        "result_rows": len(rows),
        "result_source_identity": normalized_source_identity,
        "usable_completed_runs": len(fit_usable),
        "valid_completed_runs": len(usable),
        "fit_usable_completed_runs": len(fit_usable),
        "failure_count": len(failures),
        "rejected_or_missing_run_count": len(rejected_run_ids),
        "result_gate": {
            "passed": result_gate_passed,
            "complete_matrix": len(observed) == len(plan["runs"]),
            "curve_claim_allowed": result_gate_passed,
            "failure_kinds": dict(sorted(failure_kinds.items())),
            "rejected_or_missing_run_ids": rejected_run_ids,
        },
        "failures": failures,
        "metric": metric_name,
        "objective": plan["fit_contract"]["objective"],
        "summaries": summaries,
        "power_law_fits": fits,
    }
    aggregate["report_fingerprint"] = canonical_json_sha256(aggregate, ensure_ascii=False)
    return aggregate


__all__ = [
    "SCALING_AGGREGATE_SCHEMA",
    "SCALING_CONFIG_SCHEMA",
    "SCALING_PLAN_SCHEMA",
    "SCALING_RESULT_SCHEMA",
    "aggregate_scaling_results",
    "build_scaling_plan",
    "shell_script_for_plan",
    "scaling_result_from_profile",
    "validate_scaling_plan",
]
