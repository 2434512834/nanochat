"""Paired, controlled comparisons for targeted training ablations."""

from __future__ import annotations

import math
import random
import statistics


CONTROL_FIELDS = (
    "data_sha256", "tokenizer_sha256", "budget_tokens", "schedule_sha256",
    "evaluation_protocol_sha256", "stage",
)


def _bootstrap_mean_interval(values: list[float], *, repeats=10000, seed=0):
    if len(values) < 3:
        return None
    generator = random.Random(seed)
    means = sorted(statistics.mean(generator.choices(values, k=len(values)))
                   for _ in range(repeats))
    return [means[int(0.025 * (repeats - 1))], means[int(0.975 * (repeats - 1))]]


def compare_paired_runs(records: list[dict], *, changed_factor: str,
                        metric: str) -> dict:
    """Compare one candidate with a baseline under the same seeds and budget.

    Each record has a condition (baseline/candidate), integer seed, controls,
    effective_config, and metrics. Only ``changed_factor`` may differ inside
    effective_config. The caller supplies observed quality or performance
    metrics; this function never infers a gain from a short screening run.
    """
    if not changed_factor:
        raise ValueError("changed_factor must name the one intended change")
    pairs: dict[int, dict[str, dict]] = {}
    for record in records:
        condition = record.get("condition")
        seed = record.get("seed")
        if condition not in {"baseline", "candidate"} or type(seed) is not int:
            raise ValueError("each run needs baseline/candidate condition and integer seed")
        pair = pairs.setdefault(seed, {})
        if condition in pair:
            raise ValueError(f"duplicate {condition} run for seed {seed}")
        pair[condition] = record
    if not pairs or any(set(pair) != {"baseline", "candidate"} for pair in pairs.values()):
        raise ValueError("baseline and candidate must have identical paired seed sets")
    differences = []
    conditions = []
    reference_controls = None
    reference_configs = None
    for seed, pair in sorted(pairs.items()):
        baseline, candidate = pair["baseline"], pair["candidate"]
        base_controls, candidate_controls = baseline.get("controls", {}), candidate.get("controls", {})
        for name in CONTROL_FIELDS:
            if name not in base_controls or base_controls[name] != candidate_controls.get(name):
                raise ValueError(f"seed {seed}: controlled field {name} differs or is missing")
        if type(base_controls["budget_tokens"]) is not int or base_controls["budget_tokens"] <= 0:
            raise ValueError(f"seed {seed}: budget_tokens must be a positive integer")
        base_config = baseline.get("effective_config", {})
        candidate_config = candidate.get("effective_config", {})
        if reference_controls is None:
            reference_controls = base_controls
            reference_configs = (base_config, candidate_config)
        elif base_controls != reference_controls or (base_config, candidate_config) != reference_configs:
            raise ValueError(f"seed {seed}: conditions differ across paired repetitions")
        changed = {name for name in set(base_config) | set(candidate_config)
                   if base_config.get(name) != candidate_config.get(name)}
        if changed != {changed_factor}:
            raise ValueError(
                f"seed {seed}: expected only {changed_factor} to change; observed {sorted(changed)}"
            )
        base_value = baseline.get("metrics", {}).get(metric)
        candidate_value = candidate.get("metrics", {}).get(metric)
        if not all(type(value) in (int, float) and math.isfinite(value)
                   for value in (base_value, candidate_value)):
            raise ValueError(f"seed {seed}: metric {metric} must be finite in both runs")
        differences.append(float(candidate_value - base_value))
        conditions.append({"seed": seed, "baseline": base_value,
                           "candidate": candidate_value,
                           "difference": differences[-1],
                           "budget_tokens": base_controls["budget_tokens"],
                           "stage": base_controls["stage"]})
    return {
        "metric": metric, "changed_factor": changed_factor,
        "controlled_conditions": reference_controls,
        "baseline_effective_config": reference_configs[0],
        "candidate_effective_config": reference_configs[1],
        "pairs": len(differences), "paired_results": conditions,
        "mean_difference": statistics.mean(differences),
        "stdev_difference": statistics.stdev(differences) if len(differences) > 1 else 0.0,
        "bootstrap_95pct_mean_interval": _bootstrap_mean_interval(differences),
        "interpretation": "screening only" if len(differences) < 3 else "paired repeat estimate",
    }


def promotion_decision(records, *, changed_factor, metric, seeds, direction, min_gain, max_candidate_seconds):
    """Decide promotion against a predeclared seed set, quality threshold and cost ceiling."""
    planned = set(seeds)
    if (len(planned) < 3 or len(planned) != len(seeds)
            or any(type(seed) is not int for seed in planned)):
        raise ValueError("Promotion needs at least three distinct predeclared integer seeds")
    if direction not in ("higher", "lower"):
        raise ValueError("direction must be higher or lower")
    if (type(min_gain) not in (int, float) or not 0 <= min_gain < math.inf
            or type(max_candidate_seconds) not in (int, float) or not 0 < max_candidate_seconds < math.inf):
        raise ValueError("Promotion needs a finite nonnegative gain and a finite positive cost ceiling")
    expected = {(seed, condition) for seed in planned for condition in ("baseline", "candidate")}
    seen = set()
    costs = []
    for record in records:
        key = (record.get("seed"), record.get("condition"))
        if type(key[0]) is not int or key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate paired run: {key}")
        seen.add(key)
        if key[1] == "candidate":
            cost = record.get("metrics", {}).get("device_seconds")
            if type(cost) not in (int, float) or not 0 < cost < math.inf:
                raise ValueError(f"seed {key[0]}: candidate device_seconds must be finite and positive")
            costs.append(cost)
    cost = math.fsum(costs)
    missing = sorted(expected - seen)
    result = dict(candidate_device_seconds=cost, max_candidate_device_seconds=max_candidate_seconds,
                  direction=direction, min_gain=min_gain,
                  missing_runs=[dict(seed=seed, condition=condition) for seed, condition in missing])
    if missing:
        return {**result, "promote": False, "reason": "missing_runs"}
    comparison = compare_paired_runs(records, changed_factor=changed_factor, metric=metric)
    low, high = comparison["bootstrap_95pct_mean_interval"]
    lower_gain = low if direction == "higher" else -high
    reason = ("cost_ceiling_exceeded" if cost > max_candidate_seconds
              else "quality_threshold_not_met" if lower_gain <= min_gain else "passed")
    return {**result, "comparison": comparison, "lower_gain": lower_gain,
            "promote": reason == "passed", "reason": reason}
