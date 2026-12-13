"""Plan a next-run data mixture from measured supervised Token counts.

This module only reports candidate sampling multipliers. Actual Token yield,
repetition, and validation quality must be measured after any new run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping


def _count_map(values: Mapping[str, int], name: str) -> dict[str, int]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result = {}
    for label, value in values.items():
        if not isinstance(label, str) or not label:
            raise ValueError(f"{name} labels must be nonempty strings")
        if type(value) is not int or value < 0:
            raise ValueError(f"{name}[{label!r}] must be a nonnegative integer")
        result[label] = value
    return result


def _target_map(values: Mapping[str, object]) -> dict[str, Fraction]:
    if not isinstance(values, Mapping):
        raise TypeError("target fractions must be a mapping")
    result = {}
    for label, value in values.items():
        if not isinstance(label, str) or not label:
            raise ValueError("target labels must be nonempty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
            raise ValueError(f"target fraction for {label!r} must be numeric")
        try:
            fraction = Fraction(str(value))
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            raise ValueError(f"invalid target fraction for {label!r}") from error
        if fraction < 0:
            raise ValueError(f"target fraction for {label!r} must be nonnegative")
        result[label] = fraction
    if sum(result.values()) <= 0:
        raise ValueError("at least one target fraction must be positive")
    return result


@dataclass(frozen=True)
class CalibrationResult:
    total_supervised_tokens: int
    observed_fractions: dict[str, Fraction]
    requested_fractions: dict[str, Fraction]
    proposed_multipliers: dict[str, float | None]
    projected_fractions: dict[str, float]
    repeat_factors: dict[str, float | None]
    projected_repeat_factors: dict[str, float | None]
    diagnostics: tuple[dict[str, str], ...]

    def as_report(self) -> dict:
        """Return a JSON-friendly report with exact numerator/denominator ratios."""
        def ratio(value: Fraction) -> dict:
            return {
                "numerator": value.numerator,
                "denominator": value.denominator,
                "decimal": float(value),
            }

        return {
            "total_supervised_tokens": self.total_supervised_tokens,
            "observed_fractions": {name: ratio(value) for name, value in self.observed_fractions.items()},
            "requested_fractions": {name: ratio(value) for name, value in self.requested_fractions.items()},
            "proposed_multipliers": self.proposed_multipliers,
            "projected_fractions": self.projected_fractions,
            "repeat_factors": self.repeat_factors,
            "projected_repeat_factors": self.projected_repeat_factors,
            "diagnostics": list(self.diagnostics),
            "status": "advisory_only",
            "measurement": "effective supervised Tokens in successful optimizer updates",
            "unlabeled_policy": "samples without domain labels are grouped as unlabeled",
            "assumptions": [
                "The next run uses the same total training budget and similar supervised Token yield per sampled item.",
                "Projected repetition is an estimate; validate actual exposures and per-domain quality after the run.",
            ],
        }


def calibrate_mixture(
    supervised_tokens: Mapping[str, int],
    target_fractions: Mapping[str, object],
    *,
    min_weight: float = 0.25,
    max_weight: float = 4.0,
    exposure_counts: Mapping[str, int] | None = None,
    unique_samples: Mapping[str, int] | None = None,
    repeat_threshold: float = 4.0,
) -> CalibrationResult:
    """Estimate capped sampling multipliers for the *next* run.

    ``supervised_tokens`` must count the final, unmasked targets used by actual
    optimizer updates. A multiplier approximates a desired sampling change if
    token yield per sampled item stays stable. It is never applied here.
    """
    counts = _count_map(supervised_tokens, "supervised_tokens")
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("no measured supervised Tokens")
    targets = _target_map(target_fractions)
    if not (math.isfinite(min_weight) and math.isfinite(max_weight) and
            0 <= min_weight <= max_weight and max_weight > 0):
        raise ValueError("sampling weight bounds must satisfy 0 <= min <= max and max > 0")
    if not math.isfinite(repeat_threshold) or repeat_threshold < 1:
        raise ValueError("repeat_threshold must be finite and at least one")
    exposures = _count_map(exposure_counts, "exposure_counts") if exposure_counts is not None else None
    unique = _count_map(unique_samples, "unique_samples") if unique_samples is not None else None
    if (exposures is None) != (unique is None):
        raise ValueError("exposure_counts and unique_samples must be supplied together")

    names = sorted(set(counts) | set(targets))
    target_total = sum(targets.values())
    observed = {name: Fraction(counts.get(name, 0), total) for name in names}
    requested = {name: targets.get(name, Fraction(0)) / target_total for name in names}
    weights: dict[str, float | None] = {}
    diagnostics: list[dict[str, str]] = []
    for name in names:
        if observed[name] == 0:
            weights[name] = None
            if requested[name] > 0:
                diagnostics.append({
                    "code": "zero_support", "label": name,
                    "message": "No measured supervised Tokens; add eligible data before assigning a sampling weight.",
                })
            continue
        ideal = float(requested[name] / observed[name])
        weight = min(max(ideal, min_weight), max_weight)
        weights[name] = weight
        if weight < ideal:
            diagnostics.append({
                "code": "weight_capped", "label": name,
                "message": "Requested share exceeds the configured maximum multiplier.",
            })
        elif weight > ideal:
            diagnostics.append({
                "code": "weight_floored", "label": name,
                "message": "Requested share is below the configured minimum multiplier.",
            })
    weighted_total = sum(float(observed[name]) * (weights[name] or 0) for name in names)
    if weighted_total <= 0:
        raise ValueError("weight bounds leave no eligible data to sample")
    projected = {
        name: float(observed[name]) * (weights[name] or 0) / weighted_total for name in names
    }
    repeat_factors: dict[str, float | None] = {}
    projected_repeat: dict[str, float | None] = {}
    for name in names:
        if exposures is None:
            repeat_factors[name] = None
            projected_repeat[name] = None
            continue
        exposure_count = exposures.get(name, 0)
        unique_count = unique.get(name, 0)
        if exposure_count and not unique_count:
            raise ValueError(f"{name!r} has exposures but zero unique samples")
        repeat = exposure_count / unique_count if unique_count else None
        repeat_factors[name] = repeat
        projected_repeat[name] = (
            repeat * (weights[name] or 0) / weighted_total if repeat is not None else None
        )
        if projected_repeat[name] is not None and projected_repeat[name] > repeat_threshold:
            diagnostics.append({
                "code": "repeat_risk", "label": name,
                "message": "Projected exposures per unique sample exceed the configured threshold.",
            })
    return CalibrationResult(
        total, observed, requested, weights, projected, repeat_factors,
        projected_repeat, tuple(diagnostics),
    )
