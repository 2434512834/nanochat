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
