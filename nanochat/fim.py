"""Fill-in-the-middle data transforms for code-oriented pretraining."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

FIM_PREFIX = "<|fim_prefix|>"
FIM_MIDDLE = "<|fim_middle|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_PAD = "<|fim_pad|>"
FIM_TOKENS = (FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX, FIM_PAD)
FIM_TRANSFORM_SCHEMA = "nanochat.fim_transform.v1"


@dataclass(frozen=True)
class FIMConfig:
    rate: float = 0.0
    spm_rate: float = 0.5
    seed: int = 42
    min_chars: int = 256
    min_middle_chars: int = 16
    max_middle_fraction: float = 0.5
    apply_to_val: bool = False

    def __post_init__(self):
        _unit_interval(self.rate, "rate")
        _unit_interval(self.spm_rate, "spm_rate")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        _positive_int(self.min_chars, "min_chars")
        _positive_int(self.min_middle_chars, "min_middle_chars")
        if isinstance(self.max_middle_fraction, bool) or not isinstance(
            self.max_middle_fraction, (int, float)
        ):
            raise TypeError("max_middle_fraction must be numeric")
        value = float(self.max_middle_fraction)
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError("max_middle_fraction must be in (0, 1]")
        if not isinstance(self.apply_to_val, bool):
            raise TypeError("apply_to_val must be bool")

    @property
    def enabled(self):
        return self.rate > 0.0

    def as_dict(self):
        return {
            "schema": FIM_TRANSFORM_SCHEMA,
            "enabled": self.enabled,
            "rate": float(self.rate),
            "spm_rate": float(self.spm_rate),
            "seed": self.seed,
            "min_chars": self.min_chars,
            "min_middle_chars": self.min_middle_chars,
            "max_middle_fraction": float(self.max_middle_fraction),
            "apply_to_val": self.apply_to_val,
        }


def _unit_interval(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def rng_for_fim(*, seed: int, source: str, digest: bytes):
    """Return a deterministic per-document RNG."""
    if not isinstance(digest, bytes) or len(digest) == 0:
        raise ValueError("digest must be non-empty bytes")
    material = (
        str(seed).encode("ascii")
        + b"\0"
        + source.encode("utf-8", errors="surrogatepass")
        + b"\0"
        + digest
    )
    value = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(value)


def sample_fim_span(text, rng, *, min_middle_chars=16, max_middle_fraction=0.5):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be random.Random")
    _positive_int(min_middle_chars, "min_middle_chars")
    if isinstance(max_middle_fraction, bool) or not isinstance(max_middle_fraction, (int, float)):
        raise TypeError("max_middle_fraction must be numeric")
    max_middle_fraction = float(max_middle_fraction)
    if not math.isfinite(max_middle_fraction) or not 0.0 < max_middle_fraction <= 1.0:
        raise ValueError("max_middle_fraction must be in (0, 1]")

    n = len(text)
    if n < min_middle_chars + 2:
        return None
    max_middle = min(n - 2, max(min_middle_chars, int(n * max_middle_fraction)))
    if max_middle < min_middle_chars:
        return None
    middle_len = rng.randint(min_middle_chars, max_middle)
    start = rng.randint(1, n - middle_len - 1)
    return start, start + middle_len


def apply_fim(text, rng, config: FIMConfig):
    """Return ``(text, metadata)`` after optional FIM transformation."""
    if not isinstance(config, FIMConfig):
        raise TypeError("config must be FIMConfig")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be random.Random")
    if not config.enabled or rng.random() >= config.rate:
        return text, {"applied": False, "reason": "rate"}
    if len(text) < config.min_chars:
        return text, {"applied": False, "reason": "too_short"}
    span = sample_fim_span(
        text,
        rng,
        min_middle_chars=config.min_middle_chars,
        max_middle_fraction=config.max_middle_fraction,
    )
    if span is None:
        return text, {"applied": False, "reason": "no_valid_span"}

    start, end = span
    prefix = text[:start]
    middle = text[start:end]
    suffix = text[end:]
    if not prefix or not middle or not suffix:
        return text, {"applied": False, "reason": "empty_segment"}
    if rng.random() < config.spm_rate:
        transformed = f"{FIM_SUFFIX}{suffix}{FIM_PREFIX}{prefix}{FIM_MIDDLE}{middle}"
        fmt = "SPM"
    else:
        transformed = f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}{middle}"
        fmt = "PSM"
    return transformed, {
        "applied": True,
        "format": fmt,
        "prefix_chars": len(prefix),
        "middle_chars": len(middle),
        "suffix_chars": len(suffix),
    }


__all__ = [
    "FIMConfig",
    "FIM_MIDDLE",
    "FIM_PAD",
    "FIM_PREFIX",
    "FIM_SUFFIX",
    "FIM_TOKENS",
    "FIM_TRANSFORM_SCHEMA",
    "apply_fim",
    "rng_for_fim",
    "sample_fim_span",
]
