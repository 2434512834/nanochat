"""Compare two held-out SFT reports at the same nominal training-token budget."""

import argparse
from pathlib import Path

from nanochat.fingerprints import stable_file_snapshot, strict_json_loads
from nanochat.report_artifacts import atomic_write_json, ensure_distinct_paths


def compare_mixtures(baseline, candidate):
    for report in (baseline, candidate):
        if report.get("schema") != "nanochat.sft_final_comparison.v1":
            raise ValueError("each input must be an sft_compare report")
    for field in ("base_checkpoint", "tokenizer_fingerprint", "test_plan_fingerprint", "generation", "device_type"):
        if not baseline.get(field) or baseline.get(field) != candidate.get(field):
            raise ValueError(f"comparison requires matching {field}")
    budget = baseline.get("sft_training_budget")
    if not budget or budget != candidate.get("sft_training_budget"):
        raise ValueError("comparison requires identical optimizer-step, model and training budgets")
    for field in ("optimizer_steps", "nominal_training_tokens"):
        if type(budget.get(field)) is not int or budget[field] <= 0:
            raise ValueError(f"comparison requires a positive {field}")
    if baseline["sft_data_contract"] == candidate["sft_data_contract"]:
        raise ValueError("comparison requires two distinct SFT data contracts")

    def index(rows):
        indexed = {(row["group"], row["history"], row["scoring"], row["turn"]): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError("duplicate score buckets in SFT comparison report")
        return indexed

    baseline_rows, candidate_rows = index(baseline["summary"]), index(candidate["summary"])
    if baseline_rows.keys() != candidate_rows.keys():
        raise ValueError("comparison score buckets differ")
    results = []
    for key, first in baseline_rows.items():
        second = candidate_rows[key]
        if first["turns"] != second["turns"]:
            raise ValueError("planned turn count differs between SFT runs")
        group, history, scoring, turn = key
        if scoring == "review":
            continue
        metric = "sft_exact_match" if scoring == "exact" else "sft_verifier_accuracy"
        results.append({
            "group": group,
            "history": history,
            "scoring": scoring,
            "turn": turn,
            "turns": first["turns"],
            "baseline_generated": first["sft_generated"],
            "candidate_generated": second["sft_generated"],
            "baseline": first[metric],
            "candidate": second[metric],
            "delta": second[metric] - first[metric],
        })
    if not results:
        raise ValueError("comparison requires at least one scored held-out bucket")
    return {
        "schema": "nanochat.sft_mixture_comparison.v1",
        "base_checkpoint": baseline["base_checkpoint"],
        "baseline_checkpoint": baseline["sft_checkpoint"],
        "candidate_checkpoint": candidate["sft_checkpoint"],
        "test_plan_fingerprint": baseline["test_plan_fingerprint"],
        "optimizer_steps": budget["optimizer_steps"],
        "nominal_training_tokens": budget["nominal_training_tokens"],
        "baseline_supervised_training_tokens": baseline.get("sft_supervised_training_tokens"),
        "candidate_supervised_training_tokens": candidate.get("sft_supervised_training_tokens"),
        "summary": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    ensure_distinct_paths(vars(args))
    inputs = {}
    identities = {}
    for role in ("baseline", "candidate"):
        path = getattr(args, role)
        raw, identities[role] = stable_file_snapshot(path)
        inputs[role] = strict_json_loads(raw, source=path)
    report = compare_mixtures(**inputs)
    atomic_write_json(args.output, {**report, "inputs": identities}, pretty=True)


if __name__ == "__main__":
    main()
