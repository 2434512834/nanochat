"""Fit answer confidence and abstention on a separate calibration split."""

import argparse
from itertools import groupby
from math import isfinite, log, log1p

from nanochat.runtime.checkpoint_identity import CHECKPOINT_SHA256_KEY, normalize_parent_checkpoint
from tasks.eval_artifacts import (
    atomic_write_json, ensure_distinct_paths, parse_jsonl_bytes, stable_file_snapshot,
)


def score_contract(checkpoint, generation, *, source):
    reference = normalize_parent_checkpoint(checkpoint, source=f"{source}.checkpoint")
    if reference is None or CHECKPOINT_SHA256_KEY not in reference:
        raise ValueError(f"{source}: checkpoint SHA256 is required")
    if not isinstance(generation, dict) or not isinstance(generation.get("score"), str) or not generation["score"].strip():
        raise ValueError(f"{source}: generation scoring protocol is required")
    return {"checkpoint": reference, "generation": generation}


def read_scores(path):
    data, identity = stable_file_snapshot(path)
    rows = {}
    contract = None
    for line, row in parse_jsonl_bytes(data, source=path):
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line}: expected an object")
        key, score, correct = (row.get(field) for field in ("prompt_id", "score", "correct"))
        if (not isinstance(key, str) or not key or key in rows or type(correct) is not bool
                or type(score) not in (int, float) or not isfinite(score) or not 0 <= score <= 1):
            raise ValueError(f"{path}:{line}: invalid or duplicate answer score")
        rows[key] = (score, correct)
        row_contract = score_contract(row.get("checkpoint"), row.get("generation"), source=f"{path}:{line}")
        if contract is not None and contract != row_contract:
            raise ValueError(f"{path}:{line}: mixed checkpoints or scoring protocols")
        contract = row_contract
    if not rows:
        raise ValueError(f"{path}: expected at least one answer score")
    return rows, identity, contract


def fit_isotonic(rows):
    blocks = []
    for score, group in groupby(sorted(rows), key=lambda row: row[0]):
        labels = [correct for _, correct in group]
        blocks.append((score, sum(labels), len(labels)))
        while len(blocks) > 1:
            _, left, left_count = blocks[-2]
            right_score, right, right_count = blocks[-1]
            if left * right_count <= right * left_count:
                break
            blocks[-2:] = [(right_score, left + right, left_count + right_count)]
    return [(upper, positives / count) for upper, positives, count in blocks]


def calibrated_probability(score, blocks):
    if type(score) not in (int, float) or not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("score must be a finite probability")
    return next((p for upper, p in blocks if score <= upper), blocks[-1][1])


def should_answer(score, calibration, *, checkpoint, generation):
    expected = score_contract(calibration.get("checkpoint"), calibration.get("generation"), source="calibration")
    current = score_contract(checkpoint, generation, source="inference")
    if expected != current:
        raise ValueError("calibration does not match the inference checkpoint and scoring protocol")
    probability = calibrated_probability(score, calibration["isotonic_blocks"])
    threshold = calibration["threshold"]
    return threshold is not None and probability >= threshold


def risk_coverage(rows):
    accepted = errors = 0
    curve = []
    for threshold, group in groupby(sorted(rows, reverse=True), key=lambda row: row[0]):
        for _, correct in group:
            accepted += 1
            errors += not correct
        curve.append({"threshold": threshold, "coverage": accepted / len(rows),
                      "risk": errors / accepted})
    return curve


def metrics(rows, num_bins, high_confidence):
    bins = [[0, 0.0, 0] for _ in range(num_bins)]
    brier = nll = false_confidence = 0.0
    for probability, correct in rows:
        bucket = bins[min(int(probability * num_bins), num_bins - 1)]
        bucket[0] += 1
        bucket[1] += probability
        bucket[2] += correct
        brier += (probability - correct) ** 2
        bounded = max(1e-12, min(1 - 1e-12, probability))
        nll -= log(bounded) if correct else log1p(-bounded)
        false_confidence += not correct and probability >= high_confidence
    return {
        "brier_score": brier / len(rows), "nll": nll / len(rows),
        "ece": sum(abs(score - correct) for _, score, correct in bins) / len(rows),
        "high_confidence_error_fraction": false_confidence / len(rows),
        "reliability_bins": [
            {"lower": index / num_bins, "upper": (index + 1) / num_bins,
             "count": count, "confidence": score / count if count else None,
             "accuracy": correct / count if count else None}
            for index, (count, score, correct) in enumerate(bins)
        ],
        "risk_coverage": risk_coverage(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-risk", type=float, required=True)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--high-confidence", type=float, default=0.9)
    args = parser.parse_args()
    if not 0 <= args.max_risk <= 1 or not 0 <= args.high_confidence <= 1 or args.bins < 1:
        parser.error("probabilities must be in [0, 1] and bins must be positive")
    ensure_distinct_paths({"fit": args.fit, "test": args.test, "output": args.output})
    fit, fit_identity, fit_contract = read_scores(args.fit)
    test, test_identity, test_contract = read_scores(args.test)
    if fit_contract != test_contract:
        raise ValueError("fit and test scores use different checkpoints or scoring protocols")
    if fit.keys() & test.keys():
        raise ValueError("calibration and test overlap in prompt IDs")
    blocks = fit_isotonic(fit.values())

    def calibrated(rows):
        return [(calibrated_probability(score, blocks), correct)
                for score, correct in rows]

    eligible = [point for point in risk_coverage(calibrated(fit.values()))
                if point["risk"] <= args.max_risk]
    threshold = eligible[-1]["threshold"] if eligible else None
    test_calibrated = calibrated(test.values())
    retained = [correct for score, correct in test_calibrated
                if threshold is not None and score >= threshold]
    atomic_write_json(args.output, {
        "schema": "nanochat.answer_calibration.v1", "fit": fit_identity, "test": test_identity,
        **fit_contract,
        "isotonic_blocks": blocks, "max_fit_risk": args.max_risk, "threshold": threshold,
        "high_confidence_threshold": args.high_confidence,
        "raw": metrics(list(test.values()), args.bins, args.high_confidence),
        "calibrated": metrics(test_calibrated, args.bins, args.high_confidence),
        "test_coverage": len(retained) / len(test),
        "test_retained_accuracy": sum(retained) / len(retained) if retained else None,
    }, pretty=True)


if __name__ == "__main__":
    main()
