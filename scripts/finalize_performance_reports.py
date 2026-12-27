"""Render a read-only inventory of performance measurements."""

import argparse
import math
from pathlib import Path

from experiments.performance.report import read_evidence
from nanochat.run_identity import _write_json_atomic


FILES = ("precision_performance_report.json", "attention_performance_report.json",
         "runtime_compile_report.json")


def inspect(path):
    try:
        report, digest = read_evidence(path)
        rows = report["rows"]
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("expected a list of measurement rows")
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {"status": "INCOMPLETE", "reason": str(error), "source": str(path), "summary": None}
    seen = set()
    states = []
    for row in rows:
        identity = (row.get("name"), row.get("case"), row.get("mode"),
                    row.get("optimized"), row.get("backend"), row.get("requested_dense_backend"))
        timing = row.get("tokens_s")
        flags = [row.get(key) for key in ("loss_finite", "gradients_finite", "parameters_finite")]
        if identity in seen or row.get("status") == "FAIL" or any(flag is False for flag in flags):
            states.append("FAIL")
        elif (row.get("status") in ("BLOCKED", "UNSUPPORTED") or any(flag is not True for flag in flags)
              or type(timing) not in (int, float) or not math.isfinite(timing) or timing <= 0):
            states.append("INCOMPLETE")
        else:
            states.append("MEASURED")
        seen.add(identity)
    status = ("FAIL" if "FAIL" in states else
              "MEASURED" if states and all(state == "MEASURED" for state in states) else "INCOMPLETE")
    return {"status": status, "source": str(path), "source_sha256": digest, "row_statuses": states,
            "environment": report.get("measurement_environment", report.get("environment")),
            "protocol": {key: report.get(key) for key in ("warmup", "steps", "batch", "sequence")},
            "rows": rows, "paired_gains_pct": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or args.source / "performance-evidence"
    if output.resolve() == args.source.resolve():
        parser.error("Choose an output directory separate from the raw measurements")
    records = {name: inspect(args.source / name) for name in FILES}
    output.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output / "results.json", records)
    for name, record in records.items():
        print(name, record["status"])
    return int(any(record["status"] == "FAIL" for record in records.values()))


if __name__ == "__main__":
    raise SystemExit(main())
