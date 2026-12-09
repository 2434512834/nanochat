"""Checkpoint identity helpers that do not import torch."""

from __future__ import annotations

import re
from collections.abc import Mapping

from nanochat.fingerprints import is_sha256_fingerprint

TOKENIZER_FINGERPRINT_KEY = "tokenizer_fingerprint"
CHECKPOINT_SHA256_KEY = "checkpoint_sha256"
CHECKPOINT_ARTIFACTS_KEY = "checkpoint_artifacts"
PARENT_CHECKPOINT_KEY = "parent_checkpoint"
CONVERSION_METHOD_KEY = "conversion_method"
RESOLVED_CHECKPOINT_KEY = "resolved_checkpoint"
RESOLVED_BEST_VERSION_KEY = "_resolved_best_version"
RESOLVED_CHECKPOINT_STEP_KEY = "_resolved_checkpoint_step"
RESOLVED_CHECKPOINT_PATH_KEY = "_resolved_checkpoint_path"

_PARENT_CHECKPOINT_REQUIRED_FIELDS = frozenset(
    {
        "source",
        "model_tag",
        "step",
    }
)
_PARENT_CHECKPOINT_OPTIONAL_FIELDS = frozenset({CHECKPOINT_SHA256_KEY})
_PARENT_CHECKPOINT_FIELDS = _PARENT_CHECKPOINT_REQUIRED_FIELDS | _PARENT_CHECKPOINT_OPTIONAL_FIELDS


def normalize_parent_checkpoint(parent_checkpoint, source="parent_checkpoint"):
    """Validate and normalize a direct parent checkpoint reference."""
    if parent_checkpoint is None:
        return None
    if not isinstance(parent_checkpoint, Mapping):
        raise TypeError(f"{source} must be an object or null")
    normalized = dict(parent_checkpoint)
    unknown = sorted(set(normalized) - _PARENT_CHECKPOINT_FIELDS)
    missing = sorted(_PARENT_CHECKPOINT_REQUIRED_FIELDS - set(normalized))
    if unknown:
        raise ValueError(f"{source} has unknown fields: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{source} is missing fields: {', '.join(missing)}")
    for key in ("source", "model_tag"):
        value = normalized[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{source}.{key} must be a non-empty string")
        normalized[key] = value.strip()
    step = normalized["step"]
    if isinstance(step, bool) or not isinstance(step, (int, str)):
        raise TypeError(f"{source}.step must be an integer or checkpoint name")
    if isinstance(step, int) and step < 0:
        raise ValueError(f"{source}.step must be non-negative")
    if isinstance(step, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", step) is None:
        raise ValueError(f"{source}.step has an invalid checkpoint name: {step!r}")
    checkpoint_sha256 = normalized.get(CHECKPOINT_SHA256_KEY)
    if checkpoint_sha256 is not None and (
        not isinstance(checkpoint_sha256, str) or not is_sha256_fingerprint(checkpoint_sha256)
    ):
        raise ValueError(f"{source}.{CHECKPOINT_SHA256_KEY} must be a prefixed SHA256 digest")
    ordered = {
        key: normalized[key]
        for key in (
            "source",
            "model_tag",
            "step",
        )
    }
    if checkpoint_sha256 is not None:
        ordered[CHECKPOINT_SHA256_KEY] = checkpoint_sha256
    return ordered


def normalize_checkpoint_lineage(payload, source="<memory>"):
    """Return the required canonical checkpoint lineage fields."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"Checkpoint lineage payload must be an object: {source}")
    missing = [key for key in (PARENT_CHECKPOINT_KEY, CONVERSION_METHOD_KEY) if key not in payload]
    if missing:
        raise ValueError(
            f"New checkpoints require explicit lineage metadata; missing fields: {', '.join(missing)}"
        )
    parent_checkpoint = normalize_parent_checkpoint(
        payload.get(PARENT_CHECKPOINT_KEY),
        source=f"{source}.{PARENT_CHECKPOINT_KEY}",
    )
    conversion_method = payload[CONVERSION_METHOD_KEY]
    if not isinstance(conversion_method, str) or not conversion_method.strip():
        raise ValueError(f"{source}.{CONVERSION_METHOD_KEY} must be a non-empty string")
    return {
        PARENT_CHECKPOINT_KEY: parent_checkpoint,
        CONVERSION_METHOD_KEY: conversion_method.strip(),
    }


def validate_checkpoint_lineage(payload, expected=None, source="<memory>"):
    """Normalize lineage and reject disagreement with another artifact."""
    lineage = normalize_checkpoint_lineage(payload, source=source)
    if expected is not None:
        expected_lineage = normalize_checkpoint_lineage(
            expected,
            source=f"expected lineage for {source}",
        )
        if lineage != expected_lineage:
            raise ValueError(
                f"Checkpoint lineage mismatch for {source}: "
                f"stored={lineage!r}, expected={expected_lineage!r}"
            )
    return lineage
