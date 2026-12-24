"""Plan a next-run data mixture from measured supervised Token counts.

This module only reports candidate sampling multipliers. Actual Token yield,
repetition, and validation quality must be measured after any new run.
"""

from __future__ import annotations

import math
import hashlib
import json
import random
import unicodedata
from collections import Counter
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


def sampling_recipe(result: CalibrationResult, *, field: str, source_fingerprint: str,
                    seed: int = 42, max_exposures: int = 4) -> dict:
    """Freeze a capped next-run recipe against one measured data identity."""
    if field not in ("task", "domain", "source_id") or not source_fingerprint:
        raise ValueError("recipe needs a grouping field and source fingerprint")
    if type(seed) is not int or type(max_exposures) is not int or max_exposures < 1:
        raise ValueError("recipe seed and max_exposures must be valid integers")
    missing = [name for name, fraction in result.requested_fractions.items()
               if fraction > 0 and result.proposed_multipliers[name] is None]
    if missing:
        raise ValueError(f"cannot sample labels with no measured support: {missing}")
    recipe = {
        "schema_version": 1, "field": field, "source_fingerprint": source_fingerprint,
        "seed": seed, "max_exposures": max_exposures,
        "weights": {name: weight or 0.0 for name, weight in sorted(result.proposed_multipliers.items())},
        "target_fractions": {name: float(value) for name, value in sorted(result.requested_fractions.items())},
        "measured_supervised_tokens": result.total_supervised_tokens,
    }
    recipe["recipe_sha256"] = hashlib.sha256(json.dumps(recipe, sort_keys=True,
                                                       separators=(",", ":")).encode("utf-8")).hexdigest()
    return recipe


def validate_sampling_recipe(recipe: Mapping, *, field: str, source_fingerprint: str) -> None:
    if not isinstance(recipe, Mapping) or recipe.get("schema_version") != 1:
        raise ValueError("unsupported sampling recipe")
    if recipe.get("field") != field or recipe.get("source_fingerprint") != source_fingerprint:
        raise ValueError("sampling recipe does not match the training data or grouping")
    if (type(recipe.get("seed")) is not int or type(recipe.get("max_exposures")) is not int
            or recipe["max_exposures"] < 1 or not isinstance(recipe.get("weights"), Mapping)):
        raise ValueError("sampling recipe has invalid seed, exposure cap or weights")
    payload = {key: value for key, value in recipe.items() if key != "recipe_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True,
                                       separators=(",", ":")).encode("utf-8")).hexdigest()
    if recipe.get("recipe_sha256") != digest:
        raise ValueError("sampling recipe identity is invalid")


def weighted_index_map(lengths: list[int], labels: list[str], recipe: Mapping,
                       *, source_fingerprint: str,
                       cluster_ids: list[list[str]] | None = None) -> list[tuple[int, int]]:
    """Deterministic task sampling with per-item and optional content-cluster caps."""
    mapping, _ = _weighted_plan(lengths, labels, recipe, source_fingerprint, cluster_ids)
    return mapping


def frozen_task_map(lengths: list[int], labels: list[str], recipe: Mapping, *,
                    source_fingerprint: str, cluster_ids: list[list[str]]) -> tuple[list[tuple[int, int]], str]:
    """Bind the SFT admission cache and resume checks to the same logical examples."""
    mapping, changed = _weighted_plan(lengths, labels, recipe, source_fingerprint, cluster_ids)
    # Legacy runs hashed the clusters alone. Preserve that identity exactly when
    # every draw was legal. A skipped draw changes the order and possibly the RNG
    # stream, so its old packed buffer must never be resumed under the new map.
    identity = {"clusters": cluster_ids, "capped_order": mapping} if changed else cluster_ids
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return mapping, hashlib.sha256(payload).hexdigest()


def _weighted_plan(lengths: list[int], labels: list[str], recipe: Mapping, source_fingerprint: str,
                   cluster_ids: list[list[str]] | None) -> tuple[list[tuple[int, int]], bool]:
    validate_sampling_recipe(recipe, field="task", source_fingerprint=source_fingerprint)
    if len(lengths) != len(labels) or any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("task lengths and labels must align")
    if any(label not in recipe["weights"] for label in labels):
        raise ValueError("recipe has no weight for a task")
    if cluster_ids is not None and (len(cluster_ids) != len(lengths)
                                    or any(len(groups) != length or any(not isinstance(group, str) or not group for group in groups)
                                           for groups, length in zip(cluster_ids, lengths))):
        raise ValueError("cluster_ids must align with every physical task item")
    rng = random.Random(recipe["seed"])
    mapping = []
    cap = recipe["max_exposures"]
    cluster_counts = Counter()
    changed = False
    for task_index, (length, label) in enumerate(zip(lengths, labels)):
        weight = recipe["weights"][label]
        if type(weight) not in (float, int) or not math.isfinite(weight) or weight < 0:
            raise ValueError("recipe weights must be finite and nonnegative")
        desired = math.floor(length * weight + 0.5)
        if desired > length * cap:
            raise ValueError(f"task {label!r} exceeds physical exposure cap")
        if not length:
            continue
        item_counts = [0] * length
        remaining = desired
        while remaining:
            order = [index for index in range(length)
                     if item_counts[index] < cap and (
                         cluster_ids is None or cluster_counts[cluster_ids[task_index][index]] < cap)]
            if not order:
                raise ValueError(f"task {label!r} cannot meet its quota under the content-cluster cap")
            rng.shuffle(order)
            for local_index in order:
                if cluster_ids is not None:
                    # Another physical item in this pass can exhaust this cluster.
                    cluster = cluster_ids[task_index][local_index]
                    if cluster_counts[cluster] >= cap:
                        changed = True
                        continue
                    cluster_counts[cluster] += 1
                item_counts[local_index] += 1
                mapping.append((task_index, local_index))
                remaining -= 1
                if not remaining:
                    break
    if not mapping:
        raise ValueError("recipe yields no training examples")
    rng.shuffle(mapping)
    return mapping, changed


def normalized_content_hash(example: Mapping) -> str:
    """Hash the complete conversation so shared answers do not merge questions."""
    messages = example.get("messages") if isinstance(example, Mapping) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError("example needs a nonempty messages list")
    def normalize(value):
        if isinstance(value, str):
            return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value
    return hashlib.sha256(json.dumps(normalize(messages), sort_keys=True,
                                     ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def summarize_content_exposures(rows: list[Mapping], *, reviewed_clusters: Mapping[str, str] | None = None) -> dict:
    """Aggregate committed SFT exposure records by full-content hash/cluster."""
    counts = Counter()
    tokens = Counter()
    task_exposures = Counter()
    task_tokens = Counter()
    logical = {}
    behavior_counts = Counter()
    raw_hashes = set()
    for row in rows:
        sample_id = row["sample_id"]
        content_hash = row.get("content_hash") or normalized_content_hash(row["example"])
        if not isinstance(content_hash, str) or not content_hash:
            raise ValueError("content_hash must be a nonempty string")
        cluster = (reviewed_clusters or {}).get(content_hash, content_hash)
        count, supervised = row["exposures"], row["supervised_tokens"]
        if type(count) is not int or count < 0 or type(supervised) is not int or supervised < 0:
            raise ValueError("committed exposures and supervised tokens must be nonnegative integers")
        if sample_id in logical and logical[sample_id] != cluster:
            raise ValueError("logical sample ID changed content cluster")
        logical[sample_id] = cluster
        counts[cluster] += count
        tokens[cluster] += supervised
        if row.get("raw_hash"):
            raw_hashes.add(row["raw_hash"])
        label = row.get("expected_behavior")
        behavior_counts[label if label in ("answer", "clarify", "refuse") else "unlabeled"] += count
        task = row.get("task", "unlabeled")
        task_exposures[task] += count
        task_tokens[task] += supervised
    ordered = sorted(counts.values())
    # Include the first occurrence as well. Per-ID totals cannot establish which
    # tokens came first when a cluster contains differently truncated examples.
    repeated_cluster_tokens = sum(tokens[k] for k, n in counts.items() if n > 1)
    total_tokens = sum(tokens.values())
    return {"logical_samples": len(logical), "content_clusters": len(counts),
            "raw_content_variants": len(raw_hashes) if raw_hashes else None,
            "behavior_exposures": dict(behavior_counts),
            "repeated_cluster_supervised_tokens": repeated_cluster_tokens,
            "repeated_cluster_token_fraction": repeated_cluster_tokens / total_tokens if total_tokens else None,
            "committed_exposures": sum(counts.values()), "supervised_tokens": sum(tokens.values()),
            "repeat_exposures": sum(max(0, count - 1) for count in counts.values()),
            "exposure_p50": ordered[len(ordered) // 2] if ordered else 0,
            "exposure_p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))] if ordered else 0,
            "by_task": {task: {"committed_exposures": task_exposures[task],
                                "supervised_tokens": task_tokens[task]}
                        for task in sorted(task_exposures)},
            "top_clusters": [{"content_cluster": name, "exposures": count,
                              "supervised_tokens": tokens[name]} for name, count in counts.most_common(10)]}
