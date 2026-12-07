"""Compare fixed evaluation suites and retain immutable experiment results."""

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from nanochat.fingerprints import canonical_json_sha256, is_sha256_fingerprint
from nanochat.runtime.checkpoint_identity import normalize_parent_checkpoint


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def compare_reports(baseline, candidate, gates):
    if not isinstance(gates, dict) or not gates:
        raise ValueError("at least one regression gate is required")
    suite = baseline.get("eval_suite_fingerprint")
    if not isinstance(suite, str) or not is_sha256_fingerprint(suite):
        raise ValueError("baseline requires a valid evaluation suite fingerprint")
    for key in ("eval_suite_fingerprint", "suite_config", "seed", "inference_config"):
        if key not in baseline or baseline[key] != candidate.get(key):
            raise ValueError(f"evaluation reports differ in {key}")
    references = [normalize_parent_checkpoint(report.get("resolved_checkpoint"))
                  for report in (baseline, candidate)]
    if any(not reference or "checkpoint_sha256" not in reference for reference in references):
        raise ValueError("both reports must identify a checkpoint by SHA256")
    if references[0]["checkpoint_sha256"] == references[1]["checkpoint_sha256"]:
        raise ValueError("baseline and candidate must have distinct checkpoint contents")
    if any(not isinstance(report.get("metrics"), dict) for report in (baseline, candidate)):
        raise ValueError("both evaluations must contain a metrics object")

    decisions = {}
    for name, gate in gates.items():
        required = {"direction", "minimum_delta"}
        if not isinstance(gate, dict) or not required <= set(gate) <= required | {"minimum_samples"}:
            raise ValueError(f"invalid gate for {name}")
        direction = gate["direction"]
        if direction not in {"higher", "lower"}:
            raise ValueError(f"invalid direction for {name}")
        threshold = _number(gate["minimum_delta"], f"{name} minimum delta")
        minimum_samples = gate.get("minimum_samples", 0)
        if type(minimum_samples) is not int or minimum_samples < 0:
            raise ValueError(f"{name} minimum_samples must be a non-negative integer")
        before = baseline["metrics"].get(name)
        after = candidate["metrics"].get(name)
        if before is None or after is None:
            decisions[name] = {"status": "unavailable", "baseline": before, "candidate": after}
            continue
        if minimum_samples:
            counts = [report.get("sample_counts", {}).get(name) for report in (baseline, candidate)]
            if any(type(count) is not int or count < minimum_samples for count in counts):
                decisions[name] = {"status": "insufficient_data", "sample_counts": counts}
                continue
        delta = _number(_number(after, name) - _number(before, name), f"{name} delta")
        gain = delta if direction == "higher" else -delta
        decisions[name] = {"status": "pass" if gain >= threshold else "fail",
                           "baseline": before, "candidate": after, "gain": gain}
    return {
        "passed": all(item["status"] == "pass" for item in decisions.values()),
        "eval_suite_fingerprint": suite,
        "baseline_checkpoint": references[0],
        "candidate_checkpoint": references[1],
        "metrics": decisions,
    }


def record_experiment(database, record):
    """Append a content-addressed result. Retrying the same result is idempotent."""
    experiment_id = canonical_json_sha256(record, ensure_ascii=False)
    body = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path = Path(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS experiments (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        connection.execute("INSERT INTO experiments VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                           (experiment_id, body))
    return experiment_id


def read_experiment(database, experiment_id):
    path = Path(database).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        row = connection.execute("SELECT body FROM experiments WHERE id = ?",
                                 (experiment_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown experiment {experiment_id}")
    record = json.loads(row[0])
    if canonical_json_sha256(record, ensure_ascii=False) != experiment_id:
        raise ValueError("experiment record fingerprint mismatch")
    return record
