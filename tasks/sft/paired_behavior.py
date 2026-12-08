"""Compare two frozen behavior evaluations using matched binary outcomes."""

from collections import defaultdict

from nanochat.fingerprints import canonical_json_sha256, is_sha256_fingerprint
from tasks.eval_artifacts import resolved_checkpoint_from_meta

BEHAVIOR_SCHEMA = "nanochat.behavior_eval.v1"


def _case_scores(report, suite_case_kinds):
    rows = report.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("behavior report requires non-empty case results")
    cases, metric_values = {}, defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "kind", "result"}:
            raise ValueError("invalid behavior case result")
        case_id, metrics = row["id"], row["result"]
        if not isinstance(case_id, str) or not case_id.strip() or case_id in cases:
            raise ValueError("case IDs must be non-empty and unique")
        if case_id not in suite_case_kinds or row["kind"] != suite_case_kinds[case_id]:
            raise ValueError(f"{case_id}: case coverage or kind differs from the frozen suite")
        if not isinstance(metrics, dict) or not metrics or any(
            not isinstance(key, str) or not key.strip() or type(value) is not bool
            for key, value in metrics.items()
        ):
            raise ValueError(f"{case_id}: behavior scores must be binary booleans")
        cases[case_id] = metrics
        for key, value in metrics.items():
            metric_values[key].append(value)
    scores = {key: sum(values) / len(values) for key, values in metric_values.items()}
    counts = {key: len(values) for key, values in metric_values.items()}
    supplied_counts = report.get("sample_counts")
    supplied_scores = report.get("metrics")
    if (not isinstance(supplied_counts, dict) or not isinstance(supplied_scores, dict)
            or any(type(n) is not int for n in supplied_counts.values())
            or any(type(rate) not in {float, int} for rate in supplied_scores.values())
            or supplied_counts != counts or supplied_scores != scores):
        raise ValueError("aggregate metrics or sample counts disagree with case results")
    return cases


def _mcnemar_exact(increased, decreased):
    """Two-sided exact McNemar p-value under the paired symmetry null."""
    total = increased + decreased
    tail = min(increased, decreased)
    if increased == decreased or 2 * tail + 1 == total:
        return 1.0
    coefficient = cumulative = 1
    for index in range(1, tail + 1):
        coefficient = coefficient * (total - index + 1) // index
        cumulative += coefficient
    return (2 * cumulative) / (1 << total)


def compare_paired_behavior(baseline, candidate, *, suite_sha256, suite_case_kinds):
    for field in ("schema", "eval_suite_fingerprint", "suite_config", "inference_config", "seed",
                  "tokenizer_fingerprint"):
        if field not in baseline or baseline[field] != candidate.get(field):
            raise ValueError(f"behavior reports differ or are missing {field}")
    suite = baseline["suite_config"]
    if (baseline["schema"] != BEHAVIOR_SCHEMA or not isinstance(suite, dict)
            or suite != {"sha256": suite_sha256, "schema": BEHAVIOR_SCHEMA}
            or baseline["eval_suite_fingerprint"] != canonical_json_sha256(suite)
            or not isinstance(baseline["inference_config"], dict) or type(baseline["seed"]) is not int):
        raise ValueError("reports must use the supplied frozen behavior suite and inference protocol")
    if not is_sha256_fingerprint(baseline["tokenizer_fingerprint"]):
        raise ValueError("reports require a verified tokenizer fingerprint; rerun older reports")
    base_ref, candidate_ref = map(resolved_checkpoint_from_meta, (baseline, candidate))
    base_digest, candidate_digest = (ref.get("checkpoint_sha256") for ref in (base_ref, candidate_ref))
    if not all(map(is_sha256_fingerprint, (base_digest, candidate_digest))) or base_digest == candidate_digest:
        raise ValueError("comparison requires two distinct checkpoint digests")
    before = _case_scores(baseline, suite_case_kinds)
    after = _case_scores(candidate, suite_case_kinds)
    if before.keys() != after.keys() or before.keys() != suite_case_kinds.keys():
        raise ValueError("case coverage differs from the supplied frozen suite")
    pairs = defaultdict(list)
    for case_id, old in before.items():
        new = after[case_id]
        if old.keys() != new.keys():
            raise ValueError(f"{case_id}: metric coverage differs")
        for key, value in old.items():
            pairs[key].append((value, new[key]))

    results = {}
    for key, scores in sorted(pairs.items()):
        increased = sum(not old and new for old, new in scores)
        decreased = sum(old and not new for old, new in scores)
        results[key] = {
            "pairs": len(scores),
            "baseline_rate": baseline["metrics"][key],
            "candidate_rate": candidate["metrics"][key],
            "delta": (increased - decreased) / len(scores),
            "false_to_true": increased, "true_to_false": decreased,
            "mcnemar_exact_p_value": _mcnemar_exact(increased, decreased),
        }
    previous = 0.0
    for index, row in enumerate(sorted(results.values(), key=lambda item: item["mcnemar_exact_p_value"])):
        adjusted = min(1.0, row["mcnemar_exact_p_value"] * (len(results) - index))
        previous = max(previous, adjusted)
        row["holm_adjusted_p_value"] = previous
    return {
        "schema": "nanochat.paired_behavior.v1",
        "baseline_checkpoint": base_ref, "candidate_checkpoint": candidate_ref,
        "tokenizer_fingerprint": baseline["tokenizer_fingerprint"],
        "eval_suite_fingerprint": baseline["eval_suite_fingerprint"],
        "inference_config": baseline["inference_config"],
        "seed": baseline["seed"], "case_count": len(before), "metrics": results,
    }
