"""Exercise rule routing and audit error handling."""

from collections import Counter
import json

import pytest

from data_auditor import audit
from data_auditor.data_reader.schemas import RuleFinding


def make_config(tmp_path, records):
    (tmp_path / "corpus.jsonl").write_text(records, encoding="utf-8")
    config = tmp_path / "sources.yaml"
    config.write_text(json.dumps({
        "sources": [{"source_id": "sample", "format": "jsonl", "path": "corpus.jsonl"}],
    }), encoding="utf-8")
    return config


def test_only_registered_applicable_rules_run_once(tmp_path):
    config = make_config(
        tmp_path,
        '{"question":"q","answer":"a"}\n'
        '{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"},'
        '{"role":"user","content":"q2"},{"role":"assistant","content":"a2"}]}\n',
    )
    output = tmp_path / "outputs"
    calls = Counter()

    def stub(rule_id, scope):
        def evaluate(sample):
            calls[rule_id, sample.sample_type] += 1
            return RuleFinding(
                sample.sample_id, sample.source_id, sample.source_file, sample.source_record,
                sample.sample_type, rule_id, rule_id, scope, "hit",
            )
        return audit.Rule(rule_id, rule_id, scope, "test", evaluate)

    result = audit.run_audit(
        config, output, project_root=tmp_path,
        rules=[stub("common-test", "common"), stub("single-test", "single"), stub("multi-test", "multi")],
    )
    assert calls == {("common-test", "single"): 1, ("common-test", "multi"): 1,
                     ("single-test", "single"): 1, ("multi-test", "multi"): 1}
    assert result["samples"]["checked"] == 2
    findings = (output / "findings.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(findings) == 4
    assert {json.loads(line)["audit_run_id"] for line in findings} == {result["audit_run_id"]}


@pytest.mark.parametrize("stop_on_error", [True, False])
def test_rule_exception_respects_error_policy(tmp_path, stop_on_error):
    config = make_config(
        tmp_path,
        '{"question":"q","answer":"a"}\n{"question":"q2","answer":"a2"}\n',
    )
    output = tmp_path / "outputs"
    after_error = []

    def fail(sample):
        raise ValueError("private corpus value")

    def pass_example(sample):
        after_error.append(sample.sample_id)
        return RuleFinding(
            sample.sample_id, sample.source_id, sample.source_file, sample.source_record,
            sample.sample_type, "later", "later", "single", "pass",
        )

    result = audit.run_audit(
        config, output, project_root=tmp_path, stop_on_rule_error=stop_on_error,
        rules=[
            audit.Rule("failed", "failed", "common", "test", fail),
            audit.Rule("later", "later", "single", "test", pass_example),
        ],
    )
    events = (output / "findings.jsonl").read_text(encoding="utf-8")
    assert "private corpus value" not in events
    assert result["aborted"] is stop_on_error
    assert len(after_error) == (0 if stop_on_error else 2)
    assert result["records"]["failed"] == (1 if stop_on_error else 2)
