"""Compare synchronized inference trials collected by infer_bench."""

import math
from statistics import mean, median, stdev


MATCH_FIELDS = (
    "timing_version", "checkpoint_id", "model_config", "gpu", "versions",
    "cuda_capability", "total_vram_bytes", "compute_dtype", "kv_dtype",
    "attention_backend", "inference_weights", "param_dtypes", "compiled",
    "runtime_context_len", "prompt_sha256", "temperature", "decode_tokens",
    "seed", "warmup", "runtime_options",
)


def distribution(samples):
    if not samples:
        return None
    ordered = sorted(samples)
    average = mean(ordered)
    deviation = stdev(ordered) if len(ordered) > 1 else None
    result = {
        "count": len(ordered), "mean": average, "median": median(ordered),
        "stdev": deviation, "cv": deviation / abs(average) if deviation is not None and average else None,
    }
    for percentile in (50, 95, 99):
        index = (len(ordered) - 1) * percentile / 100
        low, high = math.floor(index), math.ceil(index)
        result[f"p{percentile}"] = ordered[low] + (ordered[high] - ordered[low]) * (index - low)
    result["tail_sample_adequate"] = {"p95": len(ordered) >= 20, "p99": len(ordered) >= 100}
    return result


def workload_samples(row):
    trials = row["raw_requests"]
    return {
        "ttft_sec": [r["ttft"] for r in trials],
        "request_sec": [r["request_time"] for r in trials],
        "decode_step_sec": [median(r["step_times"]) for r in trials if r["step_times"]],
        "request_tpot_sec": [median(values) for r in trials
                             if (values := [item["tpot_sec"] for item in r["rows"]
                                            if item["tpot_sec"] is not None])],
        "requests_per_sec": [row["batch_size"] / r["request_time"] for r in trials],
        "output_tokens_per_sec": [r["valid_output_tokens"] / r["request_time"] for r in trials],
        "decode_tokens_per_sec": [r["decode_valid_tokens"] / sum(r["step_times"])
                                  for r in trials if r["step_times"]],
        "peak_allocated_bytes": [r["peak_vram_allocated"] for r in trials],
        "peak_reserved_bytes": [r["peak_vram_reserved"] for r in trials],
    }


def _compare_metric(name, before, after, settings):
    old, new = distribution(before), distribution(after)
    result = {"metric": name, "baseline": old, "current": new, "status": "INCONCLUSIVE"}
    if old is None or new is None or not old["median"] or not new["median"]:
        return result
    a, b = old["median"], new["median"]
    rate = name.endswith("_per_sec")
    change = 100 * (b / a - 1)
    improvement = change if rate else 100 * (a / b - 1)
    degradation = 100 * (a / b - 1) if rate else change
    limit = settings["memory_percent"] if name.endswith("_bytes") else settings["regression_percent"]
    # Compare whole-run observations. Frame/row samples within a trial are correlated.
    evidence = min(len(before), len(after)) >= 5
    floor = settings["min_throughput"] if name == "output_tokens_per_sec" else 0
    target = settings["min_improvement_percent"]
    regression = degradation > limit
    below_floor = floor > 0 and b < floor
    missed_target = target > 0 and improvement < target
    violation = regression or below_floor or missed_target
    least_degradation = (100 * (min(before) / max(after) - 1) if rate
                         else 100 * (min(after) / max(before) - 1))
    supported = (regression and least_degradation > limit) or (below_floor and max(after) < floor)
    if missed_target:
        best_improvement = (100 * (max(after) / min(before) - 1) if rate
                            else 100 * (max(before) / min(after) - 1))
        supported = supported or best_improvement < target
    status = "FAIL" if violation and evidence and supported else "WARNING" if violation else "PASS"
    return {**result, "delta": b - a, "change_percent": change, "improvement_percent": improvement,
            "degradation_percent": max(0., degradation), "status": status}


def compare_reports(previous, current, **settings):
    mismatches = [key for key in MATCH_FIELDS
                  if key not in previous or key not in current or previous[key] != current[key]]
    if not previous.get("checkpoint_id") or not current.get("checkpoint_id"):
        mismatches.append("verified checkpoint identity")
    baseline = {(row["mode"], row["batch_size"]): row for row in previous["sweep"]}
    workloads = {(row["mode"], row["batch_size"]): row for row in current["sweep"]}
    if baseline.keys() != workloads.keys() or (len(baseline), len(workloads)) != (
            len(previous["sweep"]), len(current["sweep"])):
        mismatches.append("workloads")
    result = {"status": "INCONCLUSIVE", "mismatches": mismatches, "thresholds": settings, "metrics": []}
    if mismatches:
        return result
    pairs = [("prefill", "prefill_sec", previous["prefill"]["gpu_forward_samples_sec"],
              current["prefill"]["gpu_forward_samples_sec"])]
    for key, row in workloads.items():
        before, after = workload_samples(baseline[key]), workload_samples(row)
        pairs.extend((f"{key[0]} batch {key[1]}", name, before[name], values)
                     for name, values in after.items())
    result["metrics"] = [{"workload": scope, **_compare_metric(name, before, after, settings)}
                         for scope, name, before, after in pairs]
    statuses = {metric["status"] for metric in result["metrics"]}
    result["status"] = next(s for s in ("FAIL", "WARNING", "PASS", "INCONCLUSIVE") if s in statuses)
    return result


def markdown_report(result):
    lines = [f"# Inference regression · {result['status']}", ""]
    if result["mismatches"]:
        return "\n".join(lines + ["Incompatible fields", "", *[f"- {key}" for key in result["mismatches"]]]) + "\n"
    lines += ["| Workload | Metric | Baseline median | Current median | Change | Status |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    for row in result["metrics"]:
        old = "N/A" if row["baseline"] is None else f"{row['baseline']['median']:.6g}"
        new = "N/A" if row["current"] is None else f"{row['current']['median']:.6g}"
        change = "N/A" if "change_percent" not in row else f"{row['change_percent']:+.2f}%"
        lines.append(f"| {row['workload']} | {row['metric']} | {old} | {new} | {change} | {row['status']} |")
    lines += ["", "Change is current / baseline − 1. Positive changes favor throughput and "
              "negative changes favor latency and memory.",
              "An observed threshold violation needs at least five trials in each run. "
              "For relative regressions, even the closest trial bounds must exceed the threshold."]
    return "\n".join(lines) + "\n"
