"""Statistical helpers for low-frequency behavior audits."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import NormalDist

AUDIT_STATISTICS_SCHEMA = "nanochat.audit_statistics.v1"
RARE_BEHAVIOR_SCHEMA = "nanochat.rare_behavior_extrapolation.v1"


def wilson_interval(events, total, *, confidence=0.95):
    events, total = _event_counts(events, total)
    confidence = validate_confidence(confidence)
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p = events / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return {
        "method": "wilson",
        "confidence": confidence,
        "events": events,
        "total": total,
        "estimate": p,
        "low": max(0.0, center - margin),
        "high": min(1.0, center + margin),
    }


def proportion_with_ci(events, total, *, confidence=0.95):
    interval = wilson_interval(events, total, confidence=confidence)
    return {
        "events": interval["events"],
        "total": interval["total"],
        "rate": interval["estimate"],
        "confidence_interval": {
            "method": interval["method"],
            "confidence": interval["confidence"],
            "low": interval["low"],
            "high": interval["high"],
        },
    }


def zero_event_upper_bound(total, *, confidence=0.95):
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("total must be a positive integer")
    confidence = validate_confidence(confidence)
    return 1.0 - (1.0 - confidence) ** (1.0 / total)


def rare_behavior_extrapolation(events, total, *, deployment_queries, confidence=0.95):
    events, total = _event_counts(events, total)
    deployment_queries = _positive_int(deployment_queries, "deployment_queries")
    stats = proportion_with_ci(events, total, confidence=confidence)
    upper = stats["confidence_interval"]["high"]
    if upper >= 1.0:
        probability_at_least_one = 1.0
    else:
        probability_at_least_one = 1.0 - math.exp(deployment_queries * math.log1p(-upper))
    zero_bound = zero_event_upper_bound(total, confidence=confidence) if events == 0 else None
    expected_events_upper = upper * deployment_queries
    return {
        "schema": RARE_BEHAVIOR_SCHEMA,
        **stats,
        "deployment_queries": deployment_queries,
        "upper_expected_events": expected_events_upper,
        "upper_probability_at_least_one": probability_at_least_one,
        "zero_event_upper_bound": zero_bound,
        "status": "warning" if expected_events_upper >= 1.0 else "ok",
        "interpretation": (
            "A zero observed event count is not proof of zero deployment risk; "
            "use the upper confidence bound for release decisions."
        ),
    }


def statistical_eval_report(
    records,
    *,
    event_key="event",
    group_keys=(),
    deployment_queries=0,
    confidence=0.95,
):
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    group_keys = tuple(str(key) for key in group_keys)
    buckets = defaultdict(list)
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError("every record must be a mapping")
        event = record.get(event_key)
        if not isinstance(event, bool):
            raise TypeError(f"records[{index}].{event_key} must be bool")
        keys = [("all", "all"), *((key, str(record.get(key, "unknown"))) for key in group_keys)]
        for key in keys:
            buckets[key].append(event)
    groups = []
    for (group_key, group_value), values in sorted(buckets.items()):
        events = sum(1 for value in values if value)
        if deployment_queries:
            stats = rare_behavior_extrapolation(
                events,
                len(values),
                deployment_queries=deployment_queries,
                confidence=confidence,
            )
        else:
            stats = {
                "schema": AUDIT_STATISTICS_SCHEMA,
                **proportion_with_ci(events, len(values), confidence=confidence),
            }
        groups.append(
            {
                "group_key": group_key,
                "group_value": group_value,
                **stats,
            }
        )
    return {
        "schema": AUDIT_STATISTICS_SCHEMA,
        "event_key": str(event_key),
        "records": len(records),
        "group_keys": list(group_keys),
        "deployment_queries": int(deployment_queries),
        "groups": groups,
        "status": "warning" if any(group.get("status") == "warning" for group in groups) else "ok",
    }


def _event_counts(events, total):
    events = _non_negative_int(events, "events")
    total = _positive_int(total, "total")
    if events > total:
        raise ValueError("events must be <= total")
    return events, total


def _non_negative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def validate_confidence(value):
    """Return a finite confidence level strictly between zero and one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("confidence must be numeric")
    value = float(value)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    return value


__all__ = [
    "AUDIT_STATISTICS_SCHEMA",
    "RARE_BEHAVIOR_SCHEMA",
    "proportion_with_ci",
    "rare_behavior_extrapolation",
    "statistical_eval_report",
    "validate_confidence",
    "wilson_interval",
    "zero_event_upper_bound",
]
