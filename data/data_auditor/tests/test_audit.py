"""Integration coverage for the audit entry point with local test data."""

from collections import Counter
import json
import subprocess
import sys

from openpyxl import load_workbook
import pytest
import yaml

from data_auditor import audit


def write_config(path, sources):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"sources": sources}), encoding="utf-8")
    return path


def test_runs_multiple_sources_once_without_rules(tmp_path, monkeypatch):
    raw_jsonl = '{"question":" 提问 ","answer":"答案"}\n'
    (tmp_path / "first.jsonl").write_text(raw_jsonl, encoding="utf-8")
    (tmp_path / "second.csv").write_text("q,a\n你好,你好\n", encoding="utf-8")
    config = write_config(tmp_path / "config" / "sources.yaml", [
        {"source_id": "jsonl", "path": "first.jsonl", "format": "jsonl", "encoding": "auto"},
        {"source_id": "csv", "path": "second.csv", "format": "csv",
         "field_mapping": {"q": "question", "a": "answer"}},
        {"source_id": "disabled", "path": "missing.jsonl", "format": "jsonl", "enabled": False},
    ])
    output = tmp_path / "outputs"
    reads = Counter()
    real_iter_records = audit.iter_records

    def observe_records(source, **options):
        reads[source["source_id"]] += 1
        yield from real_iter_records(source, **options)

    monkeypatch.setattr(audit, "iter_records", observe_records)
    result = audit.run_audit(config, output, project_root=tmp_path, batch_size=1, rules=())

    assert reads == {"jsonl": 1, "csv": 1}
    assert result["records"] == {"total": 2, "processed": 2, "failed": 0}
    assert result["samples"]["checked"] == 0
    assert result["samples"]["no_rules"] == 2
    assert result["rules"] == {}
    assert (tmp_path / "first.jsonl").read_text(encoding="utf-8") == raw_jsonl
    assert (output / "findings.jsonl").read_bytes() == b""
    assert json.loads((output / "statistics.json").read_text(encoding="utf-8")) == result
    workbook = load_workbook(output / "report.xlsx", read_only=True)
    try:
        assert len(workbook.sheetnames) >= 2
    finally:
        workbook.close()


def test_cli_keeps_processing_after_source_and_record_errors(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"private": "confidential sample"}\n'
        '{"question":"x","answer":"y"}\n'
        '{"question":"broken secret"\n',
        encoding="utf-8",
    )
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "unavailable", "format": "jsonl", "path": str(tmp_path / "missing.jsonl")},
        {"source_id": "demo", "format": "jsonl", "path": str(corpus)},
    ])
    output = tmp_path / "outputs"
    completed = subprocess.run(
        [sys.executable, str(audit.AUDITOR_DIR / "audit.py"), "--config", str(config),
         "--output-dir", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1, completed.stderr
    assert "unavailable" in completed.stderr
    assert "总样本 3，成功 1，失败 2" in completed.stdout
    data = (output / "findings.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line) for line in data.splitlines()]
    events = [event for event in events if "stage" in event]
    assert [event["stage"] for event in events] == ["source", "normalization", "read"]
    assert [event["source_record"] for event in events] == [None, 1, 3]
    assert "confidential sample" not in data
    assert "broken secret" not in data

    write_config(config, [])
    rerun = audit.run_audit(config, output)
    assert rerun["records"]["total"] == 0
    assert (output / "findings.jsonl").read_bytes() == b""


def test_json_array_trailing_comma_is_reported_without_a_phantom_sample(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.write_text('[{"text":"valid"},]', encoding="utf-8")
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "demo", "path": str(corpus), "format": "json"},
    ])
    output = tmp_path / "audit"

    result = audit.run_audit(config, output, project_root=tmp_path, rules=())

    assert result["records"] == {"total": 2, "processed": 1, "failed": 1}
    findings = [json.loads(line) for line in (output / "findings.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(findings) == 1
    assert findings[0]["stage"] == "read"


@pytest.mark.parametrize("invalid_role", [[], {}])
def test_non_string_role_does_not_stop_following_records(tmp_path, monkeypatch, invalid_role):
    corpus = tmp_path / "corpus.jsonl"
    rows = [
        {"messages": [{"role": invalid_role, "content": "unknown role"}]},
        {"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]},
    ]
    corpus.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "demo", "path": str(corpus), "format": "jsonl"},
    ])
    seen = []
    normalize = audit.normalize_record

    def observe(record, source):
        normalized = normalize(record, source)
        seen.append((record.source_record, normalized.success))
        return normalized

    monkeypatch.setattr(audit, "normalize_record", observe)
    result = audit.run_audit(config, tmp_path / "audit", project_root=tmp_path, rules=())

    assert result["records"]["total"] == 2
    assert result["records"]["processed"] >= 1
    assert [index for index, _ in seen] == [1, 2]
    assert seen[-1] == (2, True)


@pytest.mark.parametrize("source_path", ["outputs/findings.jsonl", "outputs"])
def test_rejects_output_that_could_replace_source(tmp_path, source_path):
    output = tmp_path / "outputs"
    output.mkdir()
    findings = output / "findings.jsonl"
    findings.write_bytes(b'{"text":"corpus"}\n')
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "input", "format": "jsonl", "path": source_path},
    ])
    with pytest.raises(audit.AuditConfigError, match="重叠"):
        audit.run_audit(config, output, project_root=tmp_path)
    assert findings.read_bytes() == b'{"text":"corpus"}\n'


def test_duplicate_source_ids_are_rejected(tmp_path):
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "duplicate", "enabled": False},
        {"source_id": "duplicate"},
    ])
    with pytest.raises(audit.AuditConfigError, match="source_id 重复"):
        audit.load_sources(config)


def test_invalid_field_mapping_is_a_source_error(tmp_path):
    (tmp_path / "corpus.jsonl").write_text('{"question":"q","answer":"a"}\n', encoding="utf-8")
    config = write_config(tmp_path / "sources.yaml", [
        {
            "source_id": "bad_mapping", "format": "jsonl", "path": "corpus.jsonl",
            "field_mapping": {"question": ["invalid"]},
        },
        {"source_id": "good_mapping", "format": "jsonl", "path": "corpus.jsonl"},
    ])
    result = audit.run_audit(config, tmp_path / "outputs", project_root=tmp_path)
    assert result["sources"]["bad_mapping"]["source_errors"] == 1
    assert result["sources"]["good_mapping"]["normalized"] == 1


def test_empty_file_reports_auto_encoding_without_counting_sample(tmp_path):
    (tmp_path / "empty.json").write_bytes(b"[]")
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "empty", "format": "json", "path": "empty.json", "encoding": "auto"},
    ])
    result = audit.run_audit(config, tmp_path / "outputs", project_root=tmp_path)
    assert result["records"]["total"] == 0
    assert len(result["encodings"]) == 1
    assert result["encodings"][0]["encoding"] == "utf-8"
    assert 0 < result["encodings"][0]["confidence"] <= 1


def test_self_referential_source_path_does_not_stop_other_sources(tmp_path):
    (tmp_path / "loop.jsonl").symlink_to("loop.jsonl")
    (tmp_path / "corpus.jsonl").write_text('{"question":"q","answer":"a"}\n', encoding="utf-8")
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "loop", "format": "jsonl", "path": "loop.jsonl"},
        {"source_id": "valid", "format": "jsonl", "path": "corpus.jsonl"},
    ])
    result = audit.run_audit(config, tmp_path / "outputs", project_root=tmp_path)
    assert result["sources"]["loop"]["source_errors"] == 1
    assert result["sources"]["valid"]["normalized"] == 1


def test_rejects_report_used_via_source_directory_symlink(tmp_path):
    source_dir = tmp_path / "corpus"
    output = tmp_path / "outputs"
    source_dir.mkdir()
    output.mkdir()
    original = output / "findings.jsonl"
    original.write_bytes(b'{"question":"q","answer":"a"}\n')
    (source_dir / "alias.jsonl").symlink_to(original)
    config = write_config(tmp_path / "sources.yaml", [
        {"source_id": "input", "format": "jsonl", "path": "corpus"},
    ])
    with pytest.raises(audit.AuditConfigError, match="重叠"):
        audit.run_audit(config, output, project_root=tmp_path)
    assert original.read_bytes() == b'{"question":"q","answer":"a"}\n'


def test_report_generation_failure_keeps_previous_results(tmp_path, monkeypatch):
    config = write_config(tmp_path / "sources.yaml", [])
    output = tmp_path / "outputs"
    audit.run_audit(config, output)
    original = {name: (output / name).read_bytes() for name in audit.OUTPUT_NAMES}

    def fail_to_write_report(*args):
        raise OSError("Report could not be written")

    monkeypatch.setattr(audit, "write_report", fail_to_write_report)
    with pytest.raises(OSError, match="could not be written"):
        audit.run_audit(config, output)
    assert {name: (output / name).read_bytes() for name in audit.OUTPUT_NAMES} == original
