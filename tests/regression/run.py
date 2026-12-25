"""Run from the repository root with python tests/regression/run.py."""
import csv
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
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
            status = "investigate"
        elif not tests:
            status = "unmapped"
        elif states != {"passed"}:
            status = "incomplete"
        else:
            status = "related_tests_passed"
        result[key] = dict(risk=row["risk"], status=status, tests=tests,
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
    code = subprocess.call(command, cwd=ROOT)
    try:
        report = ET.parse(xml).getroot()
    except (OSError, ET.ParseError):
        report = ET.Element("missing")
        code = code or 2
    risks = summarize(rows, report)
    (run / "risks.json").write_text(json.dumps(
        dict(exit_code=code, risks=risks), ensure_ascii=False, indent=2
    ), encoding="utf8")
    from collections import Counter
    print(Counter(row["status"] for row in risks.values()))
    return code or (2 if any(row["status"] in ("incomplete", "investigate")
                             for row in risks.values()) else 0)


if __name__ == "__main__":
    sys.exit(main())
