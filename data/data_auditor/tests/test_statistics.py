"""Verify event aggregation and exports with a hand-counted dataset."""

import json

import pytest
from openpyxl import load_workbook

from data_auditor.auditor.audit_results import FindingWriter
from data_auditor.auditor.statistics import AuditStatistics, write_report, write_statistics
from data_auditor.data_reader.schemas import Message, NormalizedSample, RuleFinding, SourceRecord


def _sample(row, sample_type, *, text="你好", metadata=None, source_id="demo"):
    record = SourceRecord(source_id, "corpus.jsonl", row)
    return NormalizedSample(
        sample_id=record.sample_id,
        source_id=record.source_id,
        source_file=record.source_file,
        source_record=record.source_record,
        sample_type=sample_type,
        messages=(Message("unknown", text),),
        metadata=metadata or {},
    )


def _finding(sample, rule_id, status, *, severity=None, metrics=None, reason=None, evidence=None):
    return RuleFinding(
        sample_id=sample.sample_id,
        source_id=sample.source_id,
        source_file=sample.source_file,
        source_record=sample.source_record,
        sample_type=sample.sample_type,
        rule_id=rule_id,
        rule_name="Synthetic outcome",
        rule_type="common",
        status=status,
        severity=severity,
        metrics=metrics or {},
        rule_version="1.0",
        audit_run_id="test-run",
        reason=reason,
        evidence_summary=evidence,
    )


def test_aggregate_counts_and_denominators():
    stats = AuditStatistics("test-run")
    stats.register_source("empty")
    first = _sample(1, "single", metadata={"language": "en"})
    second = _sample(2, "multi", text="x" * 101, metadata={
        "record_metadata": {"language": "en", "mixed_language": False},
    })
    third = _sample(3, "single", text=None)
    fourth = _sample(4, "unknown", text="x" * 1001, metadata={"source_metadata": {"language": "fr"}})
    fifth = _sample(5, "unknown", text="", metadata={"record_metadata": "zh"})

    samples_and_findings = [
        (first, [
            _finding(first, "A", "hit", severity="high", metrics={"language": "mixed", "anomalous": True}),
            _finding(first, "B", "hit", severity="low", metrics={"duplicate_candidate": True}),
        ]),
        (second, [_finding(second, "A", "pass", metrics={"duplicate_candidate": False, "anomalous": False})]),
        (third, [_finding(third, "A", "error"), _finding(third, "B", "error")]),
        (fourth, [_finding(fourth, "A", "not_applicable"), _finding(fourth, "C", "not_applicable")]),
        (fifth, []),
    ]
    for sample, findings in samples_and_findings:
        stats.record_read(sample.source_id)
        stats.record_sample(sample, iter(findings))
    stats.record_read_error("demo")
    stats.record_read("demo")
    stats.record_normalization_failure("demo")
    stats.record_source_error("empty", source_file="missing.jsonl", error_type="FileNotFoundError")
    stats.add_elapsed("audit", 0.25)
    stats.add_elapsed("audit", 0.5)

    output = stats.to_dict()
    assert output["records"] == {"total": 7, "processed": 4, "failed": 3}
    assert output["samples"] == {
        "total": 5, "checked": 4, "no_rules": 1, "by_type": {"single": 2, "multi": 1, "unknown": 2},
    }
    assert output["sources"]["empty"]["read"] == 0
    assert output["sources"]["empty"]["source_errors"] == 1
    assert output["source_errors"][0]["source_file"] == "missing.jsonl"
    assert output["languages"] == {
        "categories": {"en": 1, "mixed": 1, "unknown": 3},
        "unknown": 3,
        "unknown_rate": 0.6,
        "mixed": {"classified": 2, "count": 1, "rate": 0.5},
    }
    assert output["rules"]["A"] == {
        "applicable": 2, "hit": 1, "pass": 1, "not_applicable": 1, "error": 1, "hit_rate": 0.5,
    }
    assert output["rules"]["C"]["hit_rate"] is None
    assert output["risk"]["by_severity"] == {"high": {"count": 1, "rate": 0.5}, "low": {"count": 1, "rate": 0.5}}
    assert output["overlap"] == {"samples": 1, "combinations": [{"rule_ids": ["A", "B"], "samples": 1}]}
    assert output["data_quality"]["duplicate_candidates"] == {"classified": 2, "count": 1, "rate": 0.5}
    assert output["data_quality"]["anomalies"] == {"classified": 2, "count": 1, "rate": 0.5}
    assert output["data_quality"]["length"]["buckets"] == {"0": 2, "1-100": 1, "101-1000": 1, "1001+": 1}
    assert output["stages"]["audit"] == {"records": 5, "failed": 1, "seconds": 0.75}


def test_write_statistics_and_excel_with_empty_rules(tmp_path):
    stats = AuditStatistics("empty-run")
    stats.register_source("=1+1")
    for _ in range(2):
        stats.record_encoding("=1+1", "corpus.jsonl", encoding="utf-8", confidence=0.95)
    summary = stats.to_dict()
    json_path = tmp_path / "statistics.json"
    xlsx_path = tmp_path / "report.xlsx"
    write_statistics(json_path, summary)
    write_report(xlsx_path, summary)

    assert json.loads(json_path.read_text(encoding="utf-8")) == summary
    assert summary["data_quality"]["length"]["min"] is None
    assert summary["languages"]["unknown_rate"] is None
    assert summary["data_quality"]["duplicate_candidates"]["rate"] is None
    assert len(summary["encodings"]) == 1

    workbook = load_workbook(xlsx_path, read_only=True)
    try:
        assert list(workbook["Rules"].values) == [
            ("rule_id", "applicable", "hit", "pass", "not_applicable", "error", "hit_rate"),
        ]
        source_cell = workbook["Sources"]["A2"]
        assert source_cell.value == "=1+1"
        assert source_cell.data_type == "s"
        assert dict(workbook["Summary"].values)["Samples without rule outcomes"] == 0
    finally:
        workbook.close()


def test_findings_are_redacted_and_append_complete_lines(tmp_path):
    path = tmp_path / "findings.jsonl"
    sample = _sample(1, "single")
    invalid_record = SourceRecord(sample.source_id, sample.source_file, 2)
    with FindingWriter(path, batch_size=1) as writer:
        writer.write(_finding(sample, "A", "hit", reason="private detail", evidence="private evidence"))
    with FindingWriter(path) as writer:
        writer.write_record_error(
            source_id=sample.source_id,
            source_file=sample.source_file,
            source_record=2,
            audit_run_id="test-run",
            stage="read",
            sample_id=invalid_record.sample_id,
        )
    text = path.read_text(encoding="utf-8")
    assert "private" not in text
    assert text.endswith("\n")
    finding, error = map(json.loads, text.splitlines())
    assert finding["sample_id"] == sample.sample_id
    assert finding["source_file"] == sample.source_file
    assert finding["evidence_summary"] == "[REDACTED]"
    assert error["sample_id"] == invalid_record.sample_id
    assert error["reason"] == "malformed_record"

    path.write_bytes(path.read_bytes() + b"{")
    with pytest.raises(ValueError, match="incomplete line"):
        with FindingWriter(path):
            pytest.fail("An incomplete existing line would corrupt the next appended finding")
