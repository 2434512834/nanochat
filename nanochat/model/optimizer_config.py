"""Canonical parsing and validation for optimizer configuration."""

from __future__ import annotations

import math
from collections.abc import Mapping

ALLOWED_MUON_EXTENSIONS = frozenset(
    {
        "polar_express",
        "equilibrate",
        "frobenius_norm",
        "variance_reduction",
        "cautious_decay",
    }
)


def normalize_muon_extensions(values):
    """Return a validated, order-preserving tuple of Muon extension names."""
    if isinstance(values, str):
        values = (item.strip() for item in values.split(","))
    try:
        normalized = tuple(item.strip() for item in values if item.strip())
    except (AttributeError, TypeError) as exc:
        raise ValueError("Muon extensions must be strings") from exc
    unknown = sorted(set(normalized) - ALLOWED_MUON_EXTENSIONS)
    if unknown:
        raise ValueError(f"unknown Muon extensions: {', '.join(unknown)}")
    if len(normalized) != len(set(normalized)):
        raise ValueError("Muon extensions cannot contain duplicates")
    return normalized


def resolve_muon_compile(requested, *, checkpoint_configuration=None):
    """Default to eager for new runs and require explicit policy for resumes."""
    if requested is not None:
        return requested
    if checkpoint_configuration is None:
        return False
    saved = checkpoint_configuration.get("compile_optimizer")
    if not isinstance(saved, bool):
        raise ValueError("resume checkpoint requires an explicit compile_optimizer policy")
    return saved


def resolve_optimizer_selection(
    *,
    optimizer_impl=None,
    adamw_lr=None,
    adamw_fused=None,
    source_user_config=None,
    stage="training",
):
    """Resolve a post-training optimizer from explicit flags or its source.

    An AdamW source carries its global LR and fused-kernel policy forward unless
    the new lineage explicitly overrides them. Sources without an optimizer
    selector are not safe to inherit and must start a new lineage.
    """
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be non-empty text")
    if source_user_config is None:
        source_user_config = {}
    if not isinstance(source_user_config, Mapping):
        raise TypeError("source_user_config must be a mapping")
    if optimizer_impl not in {None, "muon", "adamw"}:
        raise ValueError("optimizer_impl must be 'muon', 'adamw', or None")
    # Preserve the most specific explicit-option error even when the source
    # metadata is incomplete; otherwise fail closed on the missing lineage
    # selector instead of guessing Muon for an old or corrupt checkpoint.
    if optimizer_impl == "muon" and adamw_lr is not None:
        raise ValueError("--adamw-lr is only valid with optimizer_impl='adamw'")
    if optimizer_impl == "muon" and adamw_fused not in {None, "off"}:
        raise ValueError("--adamw-fused is only valid with optimizer_impl='adamw'")
    if "optimizer_impl" not in source_user_config:
        raise ValueError(
            f"{stage} source checkpoint is missing optimizer_impl; use a current-schema "
            "source checkpoint and start a new lineage"
        )
    source_impl = source_user_config["optimizer_impl"]
    if source_impl not in {"muon", "adamw"}:
        raise ValueError(f"source checkpoint has unsupported optimizer_impl={source_impl!r}")
    resolved_impl = source_impl if optimizer_impl is None else optimizer_impl

    if resolved_impl == "adamw":
        resolved_lr = source_user_config.get("adamw_lr") if adamw_lr is None else adamw_lr
        if (
            isinstance(resolved_lr, bool)
            or not isinstance(resolved_lr, (int, float))
            or not math.isfinite(float(resolved_lr))
            or float(resolved_lr) <= 0.0
        ):
            raise ValueError(
                f"{stage} AdamW requires --adamw-lr or a positive adamw_lr in the source checkpoint"
            )
        if adamw_fused is None:
            resolved_fused = (
                source_user_config.get("adamw_fused", "off") if source_impl == "adamw" else "off"
            )
            if resolved_fused is None:
                resolved_fused = "off"
        else:
            resolved_fused = adamw_fused
        if resolved_fused not in {"off", "on", "auto"}:
            raise ValueError("adamw_fused must be 'off', 'on', or 'auto'")
        return {
            "optimizer_impl": "adamw",
            "adamw_lr": float(resolved_lr),
            "adamw_fused": resolved_fused,
            "source_optimizer_impl": source_impl,
        }

    if adamw_lr is not None:
        raise ValueError("--adamw-lr is only valid with optimizer_impl='adamw'")
    if adamw_fused not in {None, "off"}:
        raise ValueError("--adamw-fused is only valid with optimizer_impl='adamw'")
    return {
        "optimizer_impl": "muon",
        "adamw_lr": None,
        "adamw_fused": "off",
        "source_optimizer_impl": source_impl,
    }
