"""Validation for auditable dense process-reward verifier acceptance reports."""

import hashlib
import json
import math
from pathlib import Path

VERIFIER_ACCEPTANCE_SCHEMA = "nanochat.verifier_acceptance.v1"
SUPPORTED_OPERATORS = {">=", "<="}


def load_verifier_acceptance(path):
    report_path = Path(path)
    if report_path.is_symlink() or not report_path.is_file():
        raise ValueError(
            f"verifier acceptance report must be a regular non-symlink file: {report_path}"
        )
    raw = report_path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid verifier acceptance report {report_path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != VERIFIER_ACCEPTANCE_SCHEMA:
        raise ValueError(f"verifier acceptance report must use schema {VERIFIER_ACCEPTANCE_SCHEMA}")
    if not isinstance(payload.get("verifier_id"), str) or not payload["verifier_id"].strip():
        raise ValueError("verifier acceptance report requires a non-empty verifier_id")
    if payload.get("status") != "passed":
        raise ValueError("dense process reward requires verifier acceptance status='passed'")
    evaluated_examples = payload.get("evaluated_examples")
    if (
        isinstance(evaluated_examples, bool)
        or not isinstance(evaluated_examples, int)
        or evaluated_examples < 1
    ):
        raise ValueError("verifier acceptance report requires positive evaluated_examples")
    metrics = payload.get("metrics")
    criteria = payload.get("acceptance_criteria")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("verifier acceptance report requires non-empty metrics")
    if not isinstance(criteria, dict) or not criteria:
        raise ValueError("verifier acceptance report requires non-empty acceptance_criteria")
    for name, criterion in criteria.items():
        if name not in metrics:
            raise ValueError(f"acceptance criterion {name!r} has no matching metric")
        if not isinstance(criterion, dict) or set(criterion) != {"operator", "threshold"}:
            raise ValueError(f"acceptance criterion {name!r} must contain operator and threshold")
        operator = criterion["operator"]
        threshold = criterion["threshold"]
        value = metrics[name]
        if operator not in SUPPORTED_OPERATORS:
            raise ValueError(f"acceptance criterion {name!r} has unsupported operator {operator!r}")
        if any(
            isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
            for item in (value, threshold)
        ):
            raise ValueError(f"acceptance metric and threshold {name!r} must be finite numbers")
        passed = value >= threshold if operator == ">=" else value <= threshold
        if not passed:
            raise ValueError(
                f"verifier acceptance criterion failed: {name}={value} {operator} {threshold}"
            )
    return {
        "schema": VERIFIER_ACCEPTANCE_SCHEMA,
        "path": str(report_path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "verifier_id": payload["verifier_id"].strip(),
        "evaluated_examples": evaluated_examples,
        "metrics": metrics,
        "acceptance_criteria": criteria,
    }
