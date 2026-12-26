"""Offline audit of saved data and model traces. No model imports."""

import json
import argparse
from collections import Counter
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(terms):
    return tuple(sorted(map(int, terms)))


def audit(run, previous_train=()):
    seen = {key(r["terms"]) for r in read(run / "train.jsonl")}
    for path in previous_train:
        for row in read(path):
            seen.add(key(row["terms"] if "terms" in row else row["prompt"].rstrip("=").split("+")))
    val = read(run / "val.jsonl")
    results = json.loads((run / "results.json").read_text())
    counts, correct = Counter(), Counter()
    failed = skipped = 0
    steps = subtotal_ok = trace_ok = carries = 0
    keys = set()
    for r, pred in zip(val, results, strict=True):
        terms = r["terms"]
        expression = key(terms)
        if terms != pred["terms"] or expression in keys or expression in seen:
            raise ValueError("Mismatched, duplicate or overlapping validation terms")
        keys.add(expression)
        n = len(terms)
        counts[n] += 1
        total = int(terms[0])
        trace = pred["trace"]
        if not trace or len(trace) > n - 1 or any(t["subtotal"] is None for t in trace[:-1]):
            raise ValueError("Invalid prediction trace length or continuation after failure")
        if pred["output"] != trace[-1]["subtotal"] or (len(trace) < n - 1 and pred["output"] is not None):
            raise ValueError("Prediction output and trace disagree")
        failed += pred["output"] is None
        skipped += n - 1 - len(trace)
        for j, b in enumerate(map(int, terms[1:])):
            if key([total, b]) in seen:
                raise ValueError("Validation step overlaps training data")
            following = total + b
            expected = ""
            for i, tag in enumerate("ABCDEFGHIJKL"):
                unit = 10**i
                carry = int(total % (unit * 10) + b % (unit * 10) >= unit * 10)
                carries += carry
                expected += f"{tag}{following // unit % 10}:{carry}"
            if j < len(trace):
                event = trace[j]
                steps += 1
                subtotal_ok += event["subtotal"] == str(following)
                trace_ok += event["raw"] == expected
            total = following
        if not (str(total) == r["answer"] == pred["answer"]):
            raise ValueError("Incorrect reference sum or mismatched prediction record")
        correct[n] += pred["output"] == str(total)
    report = {
        "expressions": len(keys),
        "correct": sum(correct.values()),
        "by_length": dict(correct),
        "totals": dict(counts),
        "steps": steps,
        "failed_predictions": failed,
        "skipped_steps": skipped,
        "previous_train": [str(path) for path in previous_train],
        "subtotal_ok": subtotal_ok,
        "trace_ok": trace_ok,
        "carries": carries,
        "unique_training_pairs": len(seen),
    }
    print(report)
    (run / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous-train", action="append", type=Path, default=[])
    args = parser.parse_args()
    audit(args.run, args.previous_train)
