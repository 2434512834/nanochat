"""Validate dense process-reward audits against the exact training inputs."""

import argparse
import json
from pathlib import Path

from nanochat.data_quality.multidomain import load_records_snapshot, require_held_out_split
from nanochat.fingerprints import (
    canonical_json_sha256,
    require_sha256_fingerprint,
    stable_file_snapshot,
    strict_json_loads,
    validate_report_fingerprint,
)

VERIFIER_ACCEPTANCE_SCHEMA = "nanochat.verifier_acceptance.v2"
VERIFIER_ID = "nanochat.multidomain.process_checks.v1"
ACCEPTANCE_CRITERIA = {
    "step_precision": {"operator": ">=", "threshold": 0.95},
    "false_positive_rate": {"operator": "<=", "threshold": 0.05},
}
_VERIFIER_SOURCES = (
    "nanochat/data_quality/multidomain.py",
    "nanochat/post_training/reasoning.py",
    "tasks/p0_cases.py",
    "tasks/verifiers.py",
)


def _coverage(rows, split):
    checks = [len(row["process_checks"]) for row in rows]
    covered = sum(count > 0 for count in checks)
    if not covered:
        raise ValueError(f"dense process reward requires process_checks in the {split} data")
    return {"records": len(rows), "records_with_process_checks": covered, "process_checks": sum(checks)}


def verifier_acceptance_binding(train_rows, validation_rows, *, train_sha256, validation_sha256):
    require_held_out_split(train_rows, validation_rows)
    root = Path(__file__).resolve().parents[2]
    sources = {name: (root / name).read_text(encoding="utf-8") for name in _VERIFIER_SOURCES}
    return {
        "verifier_id": VERIFIER_ID,
        "verifier_fingerprint": canonical_json_sha256(sources),
        "train_dataset_sha256": require_sha256_fingerprint(train_sha256, "train_dataset_sha256"),
        "validation_dataset_sha256": require_sha256_fingerprint(
            validation_sha256, "validation_dataset_sha256"
        ),
        "process_check_coverage": {
            "train": _coverage(train_rows, "training"),
            "validation": _coverage(validation_rows, "validation"),
        },
    }


def load_verifier_acceptance(path, binding):
    report_path = Path(path)
    try:
        raw, snapshot = stable_file_snapshot(report_path)
    except FileNotFoundError as exc:
        raise ValueError(f"verifier acceptance report must be a regular non-symlink file: {path}") from exc
    payload = strict_json_loads(raw, source=report_path)
    if not isinstance(payload, dict) or payload.get("schema") != VERIFIER_ACCEPTANCE_SCHEMA:
        raise ValueError(f"verifier acceptance report must use schema {VERIFIER_ACCEPTANCE_SCHEMA}")
    validate_report_fingerprint(payload)
    for key, expected in binding.items():
        if canonical_json_sha256(payload.get(key)) != canonical_json_sha256(expected):
            raise ValueError(f"verifier acceptance report {key} does not match this run")
    if payload.get("status") != "passed":
        raise ValueError("dense process reward requires verifier acceptance status='passed'")
    evaluated = payload.get("evaluated_examples")
    covered = binding["process_check_coverage"]["validation"]["records_with_process_checks"]
    if type(evaluated) is not int or evaluated < covered:
        raise ValueError("verifier acceptance evaluated_examples must cover validation process-check rows")
    if payload.get("acceptance_criteria") != ACCEPTANCE_CRITERIA:
        raise ValueError("verifier acceptance thresholds must match the repository policy")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("verifier acceptance report requires metrics")
    for name, criterion in ACCEPTANCE_CRITERIA.items():
        value = metrics.get(name)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"verifier acceptance metric {name!r} must be a rate between 0 and 1")
        operator, threshold = criterion["operator"], criterion["threshold"]
        if not (value >= threshold if operator == ">=" else value <= threshold):
            raise ValueError(f"verifier acceptance criterion failed: {name}={value} {operator} {threshold}")
    return {**payload, "path": snapshot["path"], "sha256": snapshot["sha256"].removeprefix("sha256:")}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print binding fields for an independent verifier audit.")
    parser.add_argument("--task-train", required=True)
    parser.add_argument("--task-val", required=True)
    args = parser.parse_args(argv)
    train, train_identity = load_records_snapshot(args.task_train)
    val, val_identity = load_records_snapshot(args.task_val)
    binding = verifier_acceptance_binding(
        train, val, train_sha256=train_identity["sha256"], validation_sha256=val_identity["sha256"],
    )
    print(json.dumps({
        "schema": VERIFIER_ACCEPTANCE_SCHEMA,
        **binding,
        "acceptance_criteria": ACCEPTANCE_CRITERIA,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
