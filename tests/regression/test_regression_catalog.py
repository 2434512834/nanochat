import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path

spec = importlib.util.spec_from_file_location("regression_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_policy_inventory():
    policy = (runner.ROOT / "docs/regression-audit-policy.md").read_text(encoding="utf8")
    expected = {}
    for section, block in enumerate(re.split(r"^## 4\.\d+ ", policy, flags=re.M)[1:], 1):
        for number, risk in re.findall(r"^(\d+)\. (.*)$", block.split("审计要求")[0], re.M):
            expected[f"4.{section}.{number}"] = risk
    assert {k: v["risk"] for k, v in runner.catalog().items()} == expected


def test_record_outcomes():
    rows = runner.catalog()
    rows["4.4.4"]["related_tests"] = "-"
    for tag, expected in [("", "related_tests_passed"), ("<failure/>", "investigate"),
                          ("<error/>", "investigate"), ("<skipped/>", "incomplete")]:
        xml = ET.fromstring(f"""<testsuite>
          <testcase classname="tests.test_engine" name="test_top_k_keeps_all_cutoff_ties[a]"/>
          <testcase classname="tests.test_engine" name="test_top_k_keeps_all_cutoff_ties[b]">{tag}</testcase>
        </testsuite>""")
        report = runner.summarize(rows, xml)
        assert report["4.4.3"]["status"] == expected
        assert report["4.4.3"]["review_top_k"]
        assert report["4.4.5"]["status"] == "incomplete"
        assert report["4.4.4"]["status"] == "unmapped"
