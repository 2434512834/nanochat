import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("regression_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_catalog_preserves_historical_risk_ids():
    highest_id = (10, 22, 22, 12, 12, 14, 15, 10, 12)
    expected = {f"4.{section}.{number}" for section, last in enumerate(highest_id, 1)
                for number in range(1, last + 1)} - {"4.2.15", "4.3.17"}
    rows = runner.catalog()
    assert rows.keys() == expected
    assert all(row["risk"].strip() and row["related_tests"].strip() for row in rows.values())


def test_record_outcomes():
    rows = runner.catalog()
    rows["4.4.4"]["related_tests"] = "-"
    for tag, status, verdict in [("", "related_tests_passed", "PASS"), ("<failure/>", "investigate", "FAIL"),
                                 ("<error/>", "investigate", "FAIL"), ("<skipped/>", "incomplete", "SKIP")]:
        xml = ET.fromstring(f"""<testsuite>
          <testcase classname="tests.test_engine" name="test_top_k_keeps_all_cutoff_ties[a]"/>
          <testcase classname="tests.test_engine" name="test_top_k_keeps_all_cutoff_ties[b]">{tag}</testcase>
        </testsuite>""")
        report = runner.summarize(rows, xml)
        assert report["4.4.3"]["status"] == status
        assert report["4.4.3"]["verdict"] == verdict
        assert report["4.4.3"]["review_top_k"]
        assert report["4.4.5"]["status"] == "incomplete"
        assert report["4.4.5"]["verdict"] == "NOT_RUN"
        assert report["4.4.4"]["status"] == "unmapped"
        assert report["4.4.4"]["verdict"] == "NOT_RUN"


@pytest.mark.parametrize("reference,child_code,xml_case,expected,verdict,junit_error", [
    ("example.test_run", 0, "<testcase classname='test_example' name='test_run'/>", 0, "PASS", False),
    ("-", 0, "<testcase classname='test_example' name='test_run'/>", 2, "NOT_RUN", False),
    ("example.test_missing", 0, "", 2, "NOT_RUN", False),
    ("example.test_run", 0, "<testcase classname='test_example' name='test_run'><skipped/></testcase>", 2, "SKIP", False),
    ("example.test_run", 1, "<testcase classname='test_example' name='test_run'><failure/></testcase>", 1, "FAIL", False),
    ("example.test_run", 0, None, 2, "NOT_RUN", True),
    ("example.test_run", 0, "<broken/>", 2, "NOT_RUN", True),
    ("example.test_run", -15, None, 143, "NOT_RUN", True),
])
def test_final_exit_code_is_shared_with_report(tmp_path, monkeypatch, reference, child_code, xml_case,
                                               expected, verdict, junit_error):
    def run_pytest(command, *, cwd):
        if xml_case is not None:
            text = xml_case if xml_case == "<broken/>" else f"<testsuites><testsuite>{xml_case}</testsuite></testsuites>"
            Path(command[-1]).write_text(text, encoding="utf8")
        return child_code

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "catalog", lambda: {"4.1.1": {"risk": "example", "related_tests": reference}})
    monkeypatch.setattr(runner.subprocess, "call", run_pytest)
    assert runner.main() == expected

    path, = (tmp_path / ".pytest_cache/regression").glob("*/risks.json")
    report = json.loads(path.read_bytes())
    assert report["exit_code"] == expected
    assert report["pytest_exit_code"] == child_code
    assert bool(report["junit_error"]) == junit_error
    assert report["verdict_counts"] == {verdict: 1}
    assert report["risks"]["4.1.1"]["verdict"] == verdict
