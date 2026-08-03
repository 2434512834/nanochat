"""Calibration diagnostics for CORE-style top-label evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import torch

TOP_LABEL_CALIBRATION_SCHEMA = "nanochat.top_label_calibration.v1"


def _as_finite_vector(values, name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().float().cpu().reshape(-1)
    elif isinstance(values, Iterable) and not isinstance(values, (str, bytes, Mapping)):
        tensor = torch.tensor(list(values), dtype=torch.float32)
    else:
        raise TypeError(f"{name} must be a tensor or numeric iterable")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _validate_probability_vector(values, name: str) -> torch.Tensor:
    tensor = _as_finite_vector(values, name)
    if not torch.all((0.0 <= tensor) & (tensor <= 1.0)):
        raise ValueError(f"{name} must be in [0, 1]")
    return tensor


def top_label_calibration_metrics(
    confidences,
    correctness,
    *,
    num_bins: int = 10,
    overconfidence_threshold: float = 0.9,
    selective_thresholds: Iterable[float] = (0.5, 0.8, 0.9),
) -> dict[str, object]:
    confidence = _validate_probability_vector(confidences, "confidences")
    target = _validate_probability_vector(correctness, "correctness")
    if target.shape != confidence.shape:
        raise ValueError("correctness must have the same shape as confidences")
    if not torch.all((target == 0.0) | (target == 1.0)):
        raise ValueError("correctness must contain only binary values")
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("num_bins must be a positive integer")
    if (
        isinstance(overconfidence_threshold, bool)
        or not isinstance(overconfidence_threshold, (int, float))
        or not math.isfinite(float(overconfidence_threshold))
        or not 0.0 <= float(overconfidence_threshold) <= 1.0
    ):
        raise ValueError("overconfidence_threshold must be a finite number in [0, 1]")
    overconfidence_threshold = float(overconfidence_threshold)

    thresholds = []
    for index, threshold in enumerate(selective_thresholds):
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError(f"selective_thresholds[{index}] must be in [0, 1]")
        threshold = float(threshold)
        if threshold not in thresholds:
            thresholds.append(threshold)

    bin_edges = torch.linspace(0.0, 1.0, num_bins + 1)
    bins = []
    ece = torch.tensor(0.0)
    for index in range(num_bins):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == num_bins - 1 else confidence < upper
        )
        count = int(mask.sum().item())
        if count == 0:
            continue
        mean_confidence = confidence[mask].mean()
        accuracy = target[mask].mean()
        gap = torch.abs(mean_confidence - accuracy)
        ece = ece + mask.float().mean() * gap
        bins.append(
            {
                "lower": float(lower.item()),
                "upper": float(upper.item()),
                "count": count,
                "mean_confidence": float(mean_confidence.item()),
                "accuracy": float(accuracy.item()),
                "absolute_gap": float(gap.item()),
            }
        )

    brier = torch.mean((confidence - target) ** 2)
    order = torch.argsort(confidence, descending=True, stable=True)
    sorted_errors = 1.0 - target[order]
    prefix_count = torch.arange(1, confidence.numel() + 1, dtype=torch.float32)
    risk_by_coverage = torch.cumsum(sorted_errors, dim=0) / prefix_count
    overconfident_errors = (confidence >= overconfidence_threshold) & (target == 0.0)

    selective = {}
    for threshold in thresholds:
        mask = confidence >= threshold
        selected = int(mask.sum().item())
        selective[f"confidence_at_least_{threshold:g}"] = {
            "threshold": threshold,
            "selected_examples": selected,
            "coverage": selected / confidence.numel(),
            "accuracy": float(target[mask].mean().item()) if selected else None,
            "risk": float((1.0 - target[mask]).mean().item()) if selected else None,
        }

    return {
        "schema": TOP_LABEL_CALIBRATION_SCHEMA,
        "confidence_semantics": "caller_supplied_top_label_confidence",
        "examples": int(confidence.numel()),
        "num_bins": num_bins,
        "accuracy": float(target.mean().item()),
        "confidence_mean": float(confidence.mean().item()),
        "calibration_ece": float(ece.item()),
        "brier_score": float(brier.item()),
        "aurc": float(risk_by_coverage.mean().item()),
        "overconfidence_threshold": overconfidence_threshold,
        "overconfident_error_count": int(overconfident_errors.sum().item()),
        "overconfident_error_rate": float(overconfident_errors.float().mean().item()),
        "bins": bins,
        "selective": selective,
    }


__all__ = ["TOP_LABEL_CALIBRATION_SCHEMA", "top_label_calibration_metrics"]
