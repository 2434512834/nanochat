"""Classification metrics and offline validation for dialogue language ID."""

import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from data.base.dialogue_profile_quality import language_detector
from nanochat.fingerprints import sha256_file, strict_json_loads
from nanochat.report_artifacts import atomic_write_json


def classification_metrics(pairs):
    matrix = {}
    total = 0
    for expected, predicted in pairs:
        matrix.setdefault(expected, Counter())[predicted] += 1
        total += 1
    labels = sorted(set(matrix).union(*(row.keys() for row in matrix.values()))) if matrix else []
    per_label = {}
    correct = 0
    for label in labels:
        tp = matrix.get(label, {}).get(label, 0)
        actual = sum(matrix.get(label, {}).values())
        predicted = sum(row.get(label, 0) for row in matrix.values())
        correct += tp
        per_label[label] = {"support": actual, "predicted": predicted,
                            "precision": tp / predicted if predicted else None,
                            "recall": tp / actual if actual else None,
                            "f1": 2 * tp / (actual + predicted)}
    return {"examples": total, "accuracy": correct / total if total else None,
            "macro_f1": sum(item["f1"] for item in per_label.values()) / len(labels) if labels else None,
            "per_label": per_label, "confusion_matrix": matrix}


def language_evaluation(path, confidence, letters, detector=None):
    detect = detector or language_detector(confidence, letters)
    unknown = 0
    identity = sha256_file(path)

    def predictions():
        nonlocal unknown
        with path.open("rb") as handle:
            for number, line in enumerate(handle, 1):
                row = strict_json_loads(line, source=f"{path}:{number}")
                if (not isinstance(row, dict) or not isinstance(row.get("text"), str)
                        or not isinstance(row.get("language"), str) or not row["language"].strip()):
                    raise ValueError(f"{path}:{number}: expected text and gold language strings")
                label, _ = detect(row["text"])
                unknown += label == "unknown"
                yield row["language"], label

    report = classification_metrics(predictions())
    if not report["examples"] or sha256_file(path) != identity:
        raise ValueError("gold labels must be nonempty and unchanged during evaluation")
    return {**report, "schema": "nanochat.dialogue_language_evaluation.v1",
            "gold_sha256": "sha256:" + identity, "detector": "langdetect", "detector_version": version("langdetect"),
            "threshold": confidence, "minimum_letters": letters,
            "unknown_ratio": unknown / report["examples"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.8)
    parser.add_argument("--min-letters", type=int, default=8)
    args = parser.parse_args(argv)
    if not 0 < args.confidence <= 1 or args.min_letters < 1:
        parser.error("confidence must be in (0, 1] and minimum letters must be positive")
    atomic_write_json(args.output, language_evaluation(args.gold, args.confidence, args.min_letters), pretty=True)


if __name__ == "__main__":
    main()
