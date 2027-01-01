"""Run from the repository root with python tests/regression/run.py."""
import csv
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def catalog():
    rows = {}
    for path in sorted(HERE.glob("*.tsv")):
        with path.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                key = row["id"]
                if key in rows or not key.startswith(f"4.{path.name.split('_')[0]}."):
                    raise ValueError(key)
                rows[key] = row
    if not rows:
        raise ValueError("Empty regression catalog")
    return rows


def summarize(rows, xml):
    outcomes = {}
    for case in xml.iter("testcase"):
        name = case.get("name", "").split("[")[0]
        module = next((p for p in case.get("classname", "").split(".")
                       if p.startswith("test_")), "")
        status = next((s for s in ("error", "failure", "skipped")
                       if case.find(s) is not None), "passed")
        outcomes.setdefault(module[5:] + "." + name, []).append(status)
    result = {}
    for key, row in rows.items():
        refs = row["related_tests"]
        tests = {} if refs == "-" else {
            ref: outcomes.get(ref, ["missing"]) for ref in refs.split()
        }
        states = {s for values in tests.values() for s in values}
        if states & {"error", "failure"}:
            status, verdict = "investigate", "FAIL"
        elif not tests:
            status, verdict = "unmapped", "NOT_RUN"
        elif "missing" in states:
            status, verdict = "incomplete", "NOT_RUN"
        elif "skipped" in states:
            status, verdict = "incomplete", "SKIP"
        else:
            status, verdict = "related_tests_passed", "PASS"
        result[key] = dict(risk=row["risk"], status=status, verdict=verdict, tests=tests,
                           review_top_k=key in ("4.2.8", "4.4.3"))
    return result


def main():
    rows = catalog()
    folder = ROOT / ".pytest_cache" / "regression"
    folder.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=folder))
    print(run, flush=True)
    xml = run / "results.xml"
    command = [sys.executable, "-m", "pytest", "tests", "--junitxml", str(xml)]
    try:
        pytest_code = subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        pytest_code = 130
    junit_error = None
    try:
        report = ET.parse(xml).getroot()
        if report.tag not in {"testsuite", "testsuites"}:
            raise ValueError(f"Unexpected JUnit XML root: {report.tag}")
    except (OSError, ET.ParseError, ValueError) as error:
        report = ET.Element("missing")
        junit_error = str(error)
    risks = summarize(rows, report)
    verdict_counts = Counter(row["verdict"] for row in risks.values())
    exit_code = 128 - pytest_code if pytest_code < 0 else pytest_code
    if not exit_code and (junit_error is not None or verdict_counts["PASS"] != len(risks)):
        exit_code = 2
    (run / "risks.json").write_text(json.dumps(
        dict(exit_code=exit_code, pytest_exit_code=pytest_code, junit_error=junit_error,
             verdict_counts=verdict_counts, risks=risks), ensure_ascii=False, indent=2
    ), encoding="utf8")
    print(verdict_counts)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
