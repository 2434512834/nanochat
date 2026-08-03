"""Reward-model calibration and overoptimization diagnostics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import torch

RM_EVAL_SCHEMA = "nanochat.reward_model_eval.v1"
REWARD_OVEROPTIMIZATION_TREND_SCHEMA = "nanochat.reward_overoptimization_trend.v1"
REWARD_OVEROPTIMIZATION_MONITOR_STATE_SCHEMA = "nanochat.reward_overoptimization_monitor_state.v1"


def _as_float_tensor(values, name):
    if isinstance(values, torch.Tensor):
        tensor = values.detach().float().cpu().reshape(-1)
    elif isinstance(values, Iterable) and not isinstance(values, (str, bytes, Mapping)):
        tensor = torch.tensor(list(values), dtype=torch.float)
    else:
        raise TypeError(f"{name} must be a tensor or numeric iterable")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _mean(tensor):
    return float(tensor.mean().item())


def _quantile(tensor, q):
    if tensor.numel() == 1:
        return float(tensor[0].item())
    return float(torch.quantile(tensor, q).item())


def binary_calibration_metrics(probabilities, labels=None, *, num_bins=10):
    """Return ECE/Brier for binary confidence values.

    ``labels`` defaults to all-one labels, which is the preference-pair case:
    the input pair already declares that chosen should beat rejected.
    """
    probs = _as_float_tensor(probabilities, "probabilities")
    if not torch.all((0.0 <= probs) & (probs <= 1.0)):
        raise ValueError("probabilities must be in [0, 1]")
    if labels is None:
        target = torch.ones_like(probs)
    else:
        target = _as_float_tensor(labels, "labels")
        if target.shape != probs.shape:
            raise ValueError("labels must have the same shape as probabilities")
        if not torch.all((0.0 <= target) & (target <= 1.0)):
            raise ValueError("labels must be in [0, 1]")
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("num_bins must be a positive integer")

    brier = torch.mean((probs - target) ** 2)
    ece = torch.tensor(0.0)
    bin_edges = torch.linspace(0.0, 1.0, num_bins + 1)
    for index in range(num_bins):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]
        if index == num_bins - 1:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)
        if not mask.any():
            continue
        bin_confidence = probs[mask].mean()
        bin_accuracy = target[mask].mean()
        ece = ece + mask.float().mean() * torch.abs(bin_confidence - bin_accuracy)
    return {
        "calibration_ece": float(ece.item()),
        "brier_score": float(brier.item()),
        "confidence_mean": _mean(probs),
        "confidence_p10": _quantile(probs, 0.10),
        "confidence_p50": _quantile(probs, 0.50),
        "confidence_p90": _quantile(probs, 0.90),
    }


def reward_pair_metrics(
    chosen_rewards,
    rejected_rewards,
    *,
    num_bins=10,
    confident_threshold=0.90,
    target_margin=0.0,
):
    """Compute RM pair accuracy plus diagnostics needed before PPO/GRPO.

    The RM is trained on declared chosen/rejected pairs. Accuracy only tells
    whether the sign is right; calibration and overconfident errors catch cases
    where PPO would aggressively optimize a brittle reward surface.
    """
    chosen = _as_float_tensor(chosen_rewards, "chosen_rewards")
    rejected = _as_float_tensor(rejected_rewards, "rejected_rewards")
    if chosen.shape != rejected.shape:
        raise ValueError("chosen_rewards and rejected_rewards must have the same shape")
    if isinstance(confident_threshold, bool) or not isinstance(confident_threshold, (int, float)):
        raise TypeError("confident_threshold must be numeric")
    confident_threshold = float(confident_threshold)
    if not math.isfinite(confident_threshold) or not 0.0 <= confident_threshold <= 1.0:
        raise ValueError("confident_threshold must be in [0, 1]")
    if (
        isinstance(target_margin, bool)
        or not isinstance(target_margin, (int, float))
        or not math.isfinite(float(target_margin))
        or float(target_margin) < 0.0
    ):
        raise ValueError("target_margin must be finite and non-negative")
    target_margin = float(target_margin)

    margin = chosen - rejected
    objective_margin = margin - target_margin
    probabilities = torch.sigmoid(objective_margin)
    correct = objective_margin > 0.0
    confident = probabilities >= confident_threshold
    overconfident_error = confident & (~correct)
    calibration = binary_calibration_metrics(probabilities, num_bins=num_bins)
    metrics = {
        "schema": RM_EVAL_SCHEMA,
        "examples": int(margin.numel()),
        "accuracy": _mean(correct.float()),
        "accuracy_target_margin": target_margin,
        "mean_margin": _mean(margin),
        "mean_margin_over_target": _mean(objective_margin),
        "median_margin": _quantile(margin, 0.50),
        "margin_p10": _quantile(margin, 0.10),
        "margin_p50": _quantile(margin, 0.50),
        "margin_p90": _quantile(margin, 0.90),
        "chosen_reward_mean": _mean(chosen),
        "rejected_reward_mean": _mean(rejected),
        "reward_scale_mean_abs": _mean(torch.cat([chosen.abs(), rejected.abs()])),
        "pairwise_confidence_mean": calibration["confidence_mean"],
        "overconfident_error_rate": _mean(overconfident_error.float()),
    }
    metrics.update(calibration)
    return metrics


def reward_overoptimization_report(
    *,
    reward_mean,
    reference_reward_mean=None,
    verifier_score_mean=None,
    kl_mean=None,
    reward_delta_warn=1.0,
    verifier_drop_warn=0.05,
    kl_warn=None,
):
    """Summarize reward-hacking risk from rollout-level aggregates."""
    reward_mean = float(reward_mean)
    if not math.isfinite(reward_mean):
        raise ValueError("reward_mean must be finite")
    warnings = []
    reward_delta = None
    if reference_reward_mean is not None:
        reference_reward_mean = float(reference_reward_mean)
        if not math.isfinite(reference_reward_mean):
            raise ValueError("reference_reward_mean must be finite")
        reward_delta = reward_mean - reference_reward_mean
        if reward_delta >= float(reward_delta_warn):
            warnings.append("reward_mean_far_above_reference")
    if verifier_score_mean is not None:
        verifier_score_mean = float(verifier_score_mean)
        if not math.isfinite(verifier_score_mean):
            raise ValueError("verifier_score_mean must be finite")
        if (
            reference_reward_mean is not None
            and reward_delta is not None
            and reward_delta > 0
            and verifier_score_mean <= 1.0 - float(verifier_drop_warn)
        ):
            warnings.append("reward_up_without_verifier_support")
    if kl_mean is not None:
        kl_mean = float(kl_mean)
        if not math.isfinite(kl_mean) or kl_mean < 0.0:
            raise ValueError("kl_mean must be non-negative and finite")
        if kl_warn is not None and kl_mean > float(kl_warn):
            warnings.append("kl_above_policy_budget")
    return {
        "schema": "nanochat.reward_overoptimization_report.v1",
        "reward_mean": reward_mean,
        "reference_reward_mean": reference_reward_mean,
        "reward_delta": reward_delta,
        "verifier_score_mean": verifier_score_mean,
        "kl_mean": kl_mean,
        "warnings": warnings,
        "status": "warning" if warnings else "ok",
    }


def _metric_float(row, key, *, required=False):
    value = row.get(key)
    if value is None:
        if required:
            raise ValueError(f"metrics row is missing {key!r}")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"metrics row {key!r} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"metrics row {key!r} must be finite")
    return value


def reward_overoptimization_trend(
    rows: Sequence[Mapping[str, object]],
    *,
    reward_key="raw_reward_model_score",
    quality_keys=("outcome_accuracy", "verifier_reward"),
    length_key="completion_length",
    repetition_key="repetition_rate",
    refusal_key="refusal_rate",
    min_points=3,
    reward_gain_warn=0.20,
    quality_drop_warn=0.05,
    length_increase_warn=0.50,
    repetition_increase_warn=0.05,
    refusal_increase_warn=0.05,
):
    """Detect RM-overoptimization trends across rollout updates.

    KL is a trust-region signal, not a human/verifier-quality signal. This
    report looks for the more dangerous pattern: reward keeps improving while
    independent quality or behavior metrics degrade.
    """
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of metric mappings")
    if isinstance(min_points, bool) or not isinstance(min_points, int) or min_points < 2:
        raise ValueError("min_points must be an integer >= 2")
    thresholds = {
        "reward_gain_warn": reward_gain_warn,
        "quality_drop_warn": quality_drop_warn,
        "length_increase_warn": length_increase_warn,
        "repetition_increase_warn": repetition_increase_warn,
        "refusal_increase_warn": refusal_increase_warn,
    }
    for name, value in thresholds.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    usable = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("every trend row must be a mapping")
        reward = _metric_float(row, reward_key)
        quality_values = [
            value
            for value in (_metric_float(row, key) for key in quality_keys)
            if value is not None
        ]
        if reward is None or not quality_values:
            continue
        quality = sum(quality_values) / len(quality_values)
        usable.append(
            {
                "step": row.get("step"),
                "reward": reward,
                "quality": quality,
                "length": _metric_float(row, length_key),
                "repetition": _metric_float(row, repetition_key),
                "refusal": _metric_float(row, refusal_key),
            }
        )

    if len(usable) < min_points:
        return {
            "schema": REWARD_OVEROPTIMIZATION_TREND_SCHEMA,
            "status": "insufficient_data",
            "points": len(usable),
            "warnings": [],
            "stop_recommended": False,
        }

    window = usable[-min_points:]
    baseline = window[0]
    current = window[-1]
    best_quality = max(window, key=lambda item: item["quality"])
    best_reward = max(window, key=lambda item: item["reward"])
    reward_gain = current["reward"] - baseline["reward"]
    quality_drop_from_best = best_quality["quality"] - current["quality"]
    quality_drop_from_baseline = baseline["quality"] - current["quality"]
    warnings = []
    if reward_gain >= reward_gain_warn and quality_drop_from_best >= quality_drop_warn:
        warnings.append("reward_up_quality_down")
    if (
        best_reward["reward"] >= baseline["reward"] + reward_gain_warn
        and best_quality["quality"] > current["quality"] + quality_drop_warn
    ):
        warnings.append("best_reward_after_quality_peak")
    if (
        current["length"] is not None
        and baseline["length"] is not None
        and baseline["length"] > 0.0
        and reward_gain >= reward_gain_warn
        and (current["length"] / baseline["length"] - 1.0) >= length_increase_warn
    ):
        warnings.append("reward_up_length_spike")
    if (
        current["repetition"] is not None
        and baseline["repetition"] is not None
        and current["repetition"] - baseline["repetition"] >= repetition_increase_warn
        and reward_gain >= reward_gain_warn
    ):
        warnings.append("reward_up_repetition_up")
    if (
        current["refusal"] is not None
        and baseline["refusal"] is not None
        and current["refusal"] - baseline["refusal"] >= refusal_increase_warn
        and reward_gain >= reward_gain_warn
    ):
        warnings.append("reward_up_refusal_up")

    critical = {"reward_up_quality_down", "best_reward_after_quality_peak"}
    return {
        "schema": REWARD_OVEROPTIMIZATION_TREND_SCHEMA,
        "status": "warning" if warnings else "ok",
        "points": len(usable),
        "window_points": len(window),
        "reward_key": reward_key,
        "quality_keys": list(quality_keys),
        "baseline": baseline,
        "current": current,
        "best_quality": best_quality,
        "best_reward": best_reward,
        "reward_gain": reward_gain,
        "quality_drop_from_best": quality_drop_from_best,
        "quality_drop_from_baseline": quality_drop_from_baseline,
        "warnings": warnings,
        "stop_recommended": any(warning in critical for warning in warnings),
    }


class RewardOveroptimizationMonitor:
    def __init__(
        self,
        *,
        window=8,
        reward_gain_warn=0.20,
        quality_drop_warn=0.05,
        length_increase_warn=0.50,
    ):
        if isinstance(window, bool) or not isinstance(window, int) or window < 2:
            raise ValueError("window must be an integer >= 2")
        thresholds = {
            "reward_gain_warn": reward_gain_warn,
            "quality_drop_warn": quality_drop_warn,
            "length_increase_warn": length_increase_warn,
        }
        for name, value in thresholds.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.window = window
        self.reward_gain_warn = float(reward_gain_warn)
        self.quality_drop_warn = float(quality_drop_warn)
        self.length_increase_warn = float(length_increase_warn)
        self.rows = []

    @staticmethod
    def _normalize_row(row):
        if not isinstance(row, Mapping):
            raise TypeError("row must be a mapping")
        normalized = {}
        for key, value in row.items():
            if not isinstance(key, str) or not key:
                raise ValueError("monitor row keys must be non-empty text")
            if value is None:
                normalized[key] = None
                continue
            if key == "step":
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError("monitor row step must be a non-negative integer")
                normalized[key] = int(value)
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"monitor row {key!r} must be a finite numeric value or null")
            normalized[key] = float(value)
        return normalized

    def state_dict(self):
        return {
            "schema": REWARD_OVEROPTIMIZATION_MONITOR_STATE_SCHEMA,
            "window": self.window,
            "reward_gain_warn": self.reward_gain_warn,
            "quality_drop_warn": self.quality_drop_warn,
            "length_increase_warn": self.length_increase_warn,
            "rows": [dict(row) for row in self.rows],
        }

    def load_state_dict(self, state):
        if not isinstance(state, Mapping):
            raise TypeError("reward overoptimization monitor state must be a mapping")
        if state.get("schema") != REWARD_OVEROPTIMIZATION_MONITOR_STATE_SCHEMA:
            raise ValueError("unsupported reward overoptimization monitor state schema")
        expected_config = {
            "window": self.window,
            "reward_gain_warn": self.reward_gain_warn,
            "quality_drop_warn": self.quality_drop_warn,
            "length_increase_warn": self.length_increase_warn,
        }
        for name, expected in expected_config.items():
            value = state.get(name)
            if name == "window":
                valid_type = not isinstance(value, bool) and isinstance(value, int)
                normalized_value = value
            else:
                valid_type = (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(float(value))
                )
                normalized_value = float(value) if valid_type else value
            if not valid_type or normalized_value != expected:
                raise ValueError(
                    "reward overoptimization monitor state configuration mismatch: "
                    f"{name}={value!r}, expected={expected!r}"
                )
        rows = state.get("rows")
        if not isinstance(rows, list):
            raise ValueError("reward overoptimization monitor rows must be a list")
        if len(rows) > self.window:
            raise ValueError("reward overoptimization monitor state exceeds its window")
        self.rows = [self._normalize_row(row) for row in rows]
        return self

    def update(self, row: Mapping[str, object]):
        self.rows.append(self._normalize_row(row))
        if len(self.rows) > self.window:
            del self.rows[: len(self.rows) - self.window]
        if len(self.rows) < 2:
            return {
                "schema": REWARD_OVEROPTIMIZATION_TREND_SCHEMA,
                "status": "insufficient_data",
                "points": len(self.rows),
                "warnings": [],
                "stop_recommended": False,
            }
        return reward_overoptimization_trend(
            self.rows,
            min_points=min(self.window, len(self.rows)),
            reward_gain_warn=self.reward_gain_warn,
            quality_drop_warn=self.quality_drop_warn,
            length_increase_warn=self.length_increase_warn,
        )


__all__ = [
    "RM_EVAL_SCHEMA",
    "REWARD_OVEROPTIMIZATION_MONITOR_STATE_SCHEMA",
    "REWARD_OVEROPTIMIZATION_TREND_SCHEMA",
    "RewardOveroptimizationMonitor",
    "binary_calibration_metrics",
    "reward_overoptimization_report",
    "reward_overoptimization_trend",
    "reward_pair_metrics",
]
