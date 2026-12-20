"""Compare two local/external reasoning reports on identical development questions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data.reasoning_corpus import load_split
from nanochat.reasoning.verifier import VERIFIER_VERSION, score_completion


def paired_stats(pairs, groups=None):
    """Resample whole groups, retaining the sample-weighted difference of means."""
    values = np.asarray(pairs, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite paired observations")
    ids = np.arange(len(values)) if groups is None else np.unique(groups, return_inverse=True)[1]
    if len(ids) != len(values):
        raise ValueError("One group per observation required")
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=values[:, 1] - values[:, 0])
    interval = None
    if len(counts) > 1:
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(100):
            idx = rng.integers(len(counts), size=(50, len(counts)))
            draws.extend(sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
        interval = np.quantile(draws, [.025, .975]).tolist()
    a, b = values.mean(axis=0).tolist()
    return dict(n=len(values), groups=len(counts), baseline=a, candidate=b,
                delta=b-a, bootstrap_ci95=interval)


def compare(cases, baseline, candidate):
    ids = {case["sample_id"] for case in cases}
    predictions = []
    for report in (baseline, candidate):
        rows = report["items"]
        lookup = {row["sample_id"]: row for row in rows}
        if not ids or len(rows) != len(ids) or lookup.keys() != ids:
            raise ValueError("Missing, duplicate or unmatched sample IDs")
        predictions.append(lookup)
    metrics = {}
    for case in cases:
        scores = []
        for lookup in predictions:
            item = lookup[case["sample_id"]]
            content = item.get("visible_completion", "" if item["finish_reason"] != "eos" else None)
            if not isinstance(content, str):
                raise ValueError("Expected visible completion text")
            grade = score_completion(case, content)
            finished = item["finish_reason"] == "eos" and grade["format_valid"]
            row = dict(answer=finished and grade["final_answer_correct"])
            if case["output_mode"] == "steps":
                row["process"] = (finished and grade["process_status"] == "correct"
                                  and grade["dependency_status"] == "correct"
                                  and grade["verification_status"] in ("correct", "not_applicable"))
                row["answer_and_process"] = row["answer"] and row["process"]
            scores.append(row)
        for key in scores[0]:
            pairs, groups = metrics.setdefault(key, ([], []))
            pairs.append([score[key] for score in scores])
            groups.append(case.get("episode_id") or case["group_id"])
    return {key: paired_stats(*args) for key, args in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest = hashlib.sha256((args.corpus / "manifest.json").read_bytes()).hexdigest()
    cases = load_split(args.corpus, "dev", expected_manifest_sha256=manifest, check_teacher=False)
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in (args.baseline, args.candidate)]
    result = dict(dev_manifest=manifest, verifier=VERIFIER_VERSION,
                  models=[r["model"] for r in reports], protocols=[r["protocol"] for r in reports],
                  metrics=compare(cases, *reports))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
