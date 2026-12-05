import json

import pytest

from tasks.data_poisoning_audit import main as poisoning_audit
from tasks.sft.sft_audit import build_audit_report_from_sources


@pytest.mark.parametrize(
    "text, options, status, exit_code",
    [
        ("ordinary text", ["--fail-on-warning"], "inconclusive", 0),
        ("\U0001f469\u200d\U0001f4bb", ["--fail-on-warning"], "inconclusive", 0),
        ("a\u202eb", ["--fail-on-warning"], "warning", 2),
        ("ordinary text", ["--fail-on-inconclusive"], "inconclusive", 2),
        ("a\u202eb", ["--fail-on-inconclusive"], "warning", 0),
    ],
)
def test_poisoning_status_controls_exit(tmp_path, text, options, status, exit_code):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "audit.json"
    source.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    args = ["--input", str(source), "--output", str(output), *options]
    if exit_code:
        with pytest.raises(SystemExit) as exc:
            poisoning_audit(args)
        assert exc.value.code == exit_code
    else:
        assert poisoning_audit(args) is None
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == status


def test_sft_audit_blocks_pii_and_disallowed_unicode(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({
        "messages": [
            {"role": "user", "content": "Contact test@example.com"},
            {"role": "assistant", "content": "ordinary reply", "reasoning_content": "x\u200dy"},
        ],
    }) + "\n" + json.dumps({"prompt": "a\u200bb", "completion": "other"}) + "\n", encoding="utf-8")
    report = build_audit_report_from_sources([(source, "auto")])
    assert not report["ok"]
    assert report["blocking_issue_count"] == 2
    assert report["train"]["valid_records"] == 1
    assert report["train"]["invalid_records"] == 1
    safety = report["train"]["content_safety"]
    assert safety["would_block_records"] == 1
    assert safety["would_block_by_source"] == {str(source): 1}
    assert safety["findings"] == [
        {"category": "pii", "severity": "medium", "label": "email", "records": 1}
    ]
    assert [(item["codepoint"], item["allowed"]) for item in safety["format_controls"]] == [
        ("U+200D", True),
    ]
    assert "test@example.com" not in json.dumps(safety)
