import json

import pytest

from nanochat.data_quality.data_poisoning import detect_semantic_poisoning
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


@pytest.mark.parametrize(
    "sources, threshold, coverage, concentration, status",
    [
        ([None, "", " Unknown ", 7, None], 0.8, 0.0, None, "inconclusive"),
        (["site"] * 3 + [None] * 2, 0.5, 0.6, 0.6, "inconclusive"),
        (["site"] * 4 + [None], 0.8, 0.8, 0.8, "warning"),
        (["site"] * 5, 0.8, 1.0, 1.0, "warning"),
    ],
)
def test_poisoning_concentration_requires_known_source_coverage(
    sources, threshold, coverage, concentration, status,
):
    report = detect_semantic_poisoning(
        [{"text": "repeated claim", "source": source} for source in sources],
        source_concentration_threshold=threshold,
    )
    assert report["status"] == status
    assert report["high_risk_clusters"] == int(status == "warning")
    cluster, = report["clusters"]
    assert cluster["known_source_coverage"] == coverage
    assert cluster["missing_source_records"] == len(sources) - sources.count("site")
    assert cluster["source_counts"] == ({"site": sources.count("site")} if coverage else {})
    assert cluster["source_concentration"] == concentration
    assert "repeated_claim_cluster" in cluster["warnings"]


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
