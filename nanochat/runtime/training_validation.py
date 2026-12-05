"""Small, dependency-free validation primitives shared by training CLIs."""

from __future__ import annotations

import math


def require_int(value, source, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{source} must be an integer >= {minimum}")
    return value


def optional_finite_float(value, source, *, minimum=None, maximum=None):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source} must be numeric or null")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{source} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{source} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{source} must be <= {maximum}")
    return value


def require_finite_float(value, source, *, minimum=0.0, maximum=None):
    result = optional_finite_float(value, source, minimum=minimum, maximum=maximum)
    if result is None:
        raise ValueError(f"{source} must be numeric")
    return result


def optional_nonempty_string(value, source):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source} must be a non-empty string or null")
    return value


def require_bool(value, source):
    if not isinstance(value, bool):
        raise ValueError(f"{source} must be a boolean")
    return value


def require_positive_int(value, option):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{option} must be a positive integer")
    return value


def require_finite_nonnegative(value, option):
    try:
        require_finite_float(value, option, minimum=0.0)
    except ValueError:
        raise ValueError(f"{option} must be finite and non-negative") from None
    return value


def require_finite_range(value, option, *, minimum=None, maximum=None, maximum_inclusive=True):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{option} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{option} must be >= {minimum}")
    if maximum is not None:
        outside = value > maximum if maximum_inclusive else value >= maximum
        if outside:
            operator = "<=" if maximum_inclusive else "<"
            raise ValueError(f"{option} must be {operator} {maximum}")
    return value


def validate_finite_nonnegative_fields(fields):
    """Validate an iterable of ``(CLI option, value)`` pairs."""
    return tuple(require_finite_nonnegative(value, option) for option, value in fields)


def validate_learning_rates(fields, *, subject="policy"):
    values = validate_finite_nonnegative_fields(fields)
    if not any(value > 0 for value in values):
        raise ValueError(f"at least one {subject} learning rate must be positive")
    return values


def validate_early_stop(patience, min_delta, *, available=True, subject="early stopping"):
    require_bool(available, f"{subject} validation availability")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < -1:
        raise ValueError("--early-stop-patience must be -1 or non-negative")
    require_finite_nonnegative(min_delta, "--early-stop-min-delta")
    if patience >= 0 and not available:
        raise ValueError(f"{subject} requires validation with a positive evaluation interval")


def validate_memory_preflight(memory_gib, activation_multiplier, runtime_overhead_gib):
    if memory_gib is not None:
        require_finite_nonnegative(memory_gib, "--memory-preflight-gib")
    require_finite_range(
        activation_multiplier,
        "--memory-activation-multiplier",
        minimum=0.0,
    )
    if activation_multiplier == 0:
        raise ValueError("--memory-activation-multiplier must be positive")
    require_finite_nonnegative(runtime_overhead_gib, "--memory-runtime-overhead-gib")


def validate_loss_regularization(label_smoothing, z_loss_coeff):
    """Validate the shared CE label-smoothing and z-loss controls."""
    require_finite_range(
        label_smoothing,
        "--label-smoothing",
        minimum=0.0,
        maximum=1.0,
        maximum_inclusive=False,
    )
    require_finite_nonnegative(z_loss_coeff, "--z-loss-coeff")


def validate_fractional_lr_schedule(warmup_ratio, warmdown_ratio, final_lr_frac):
    """Validate the inclusive MID/SFT fractional learning-rate schedule."""
    for value, option in (
        (warmup_ratio, "--warmup-ratio"),
        (warmdown_ratio, "--warmdown-ratio"),
        (final_lr_frac, "--final-lr-frac"),
    ):
        require_finite_range(value, option, minimum=0.0, maximum=1.0)
    if warmup_ratio + warmdown_ratio > 1.0:
        raise ValueError("--warmup-ratio + --warmdown-ratio must be <= 1")
