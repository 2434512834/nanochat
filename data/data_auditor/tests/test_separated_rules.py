from collections import Counter
import json
import subprocess
import sys

from data_auditor import audit
from data_auditor.data_reader.loader import iter_records


def test_code_parse_is_shared_and_dataset_checks_are_independent(tmp_path, monkeypatch):
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    code = '# comment\r\ndef f():\r\n\treturn "中文と日本語 != π"\r\nraise RuntimeError()\r\n'
    (code_dir / "valid.py").write_bytes(code.encode("utf-8"))
    (code_dir / "invalid.py").write_text("def bad(:\n", encoding="utf-8")
    (code_dir / "example.js").write_text("const x = 1;\n", encoding="utf-8")
    (code_dir / "empty.py").touch()
    (tmp_path / "samples.jsonl").write_text(
        '{"snippet":"return (", "split_label":0}\n{"snippet":"print(1)"}\n',
        encoding="utf-8",
    )
    paths = {"format": "code", "path": "code", "extensions": [".py", ".js"]}
    config = tmp_path / "sources.yaml"
    config.write_text(json.dumps({"sources": [
        {"source_id": "raw", **paths},
        {"source_id": "python", **paths, "audit_rules": ["python_syntax"]},
        {"source_id": "dataset", "format": "jsonl", "path": "samples.jsonl",
         "field_mapping": {"snippet": "text"}, "required_fields": ["split_label"]},
    ]}), encoding="utf-8")

    records = list(iter_records({"source_id": "source", **paths}, base_dir=tmp_path))
    assert len(records) == 4
    assert next(row.raw for row in records if row.source_file.endswith("valid.py")
                and not row.source_file.endswith("invalid.py")) == code
    assert next(row.raw for row in records if row.source_file.endswith("empty.py")) == ""

    results = {}
    evaluate = audit._evaluate

    def capture(rule, sample, run_id):
        original = evaluate(rule, sample, run_id)
        results.setdefault(sample.source_id, Counter())[(rule.rule_id, original.status)] += 1
        return original

    monkeypatch.setattr(audit, "_evaluate", capture)
    output = tmp_path / "reports"
    stats = audit.run_audit(config, output, project_root=tmp_path, write_reports=False)
    assert stats["samples"]["checked"] == 10
    assert not output.exists()
    assert results["raw"] == Counter({("empty_text", "hit"): 1, ("empty_text", "pass"): 3,
                                      ("unicode_integrity", "pass"): 4})
    assert results["python"][("python_syntax", "hit")] == 1
    assert results["python"][("python_syntax", "pass")] == 1
    assert results["python"][("python_syntax", "not_applicable")] == 2
    assert results["dataset"][("required_fields", "hit")] == 1
    assert results["dataset"][("required_fields", "pass")] == 1
    assert not any(rule_id == "python_syntax" for rule_id, _ in results["dataset"])
    assert (code_dir / "valid.py").read_bytes() == code.encode("utf-8")


def test_default_text_rules_and_no_reports_cli(tmp_path):
    source = tmp_path / "text.jsonl"
    source.write_text('{"text":"\\ufffd\\u0001"}\n{"text":"π = 3.14 と English"}\n',
                      encoding="utf-8")
    config = tmp_path / "sources.yaml"
    config.write_text(json.dumps({"sources": [
        {"source_id": "text", "path": str(source), "format": "jsonl"},
    ]}), encoding="utf-8")
    output = tmp_path / "reports"
    stats = audit.run_audit(config, output, project_root=tmp_path, write_reports=False)
    assert stats["rules"]["unicode_integrity"]["hit"] == 1
    assert stats["rules"]["unicode_integrity"]["pass"] == 1
    assert stats["rules"]["empty_text"]["pass"] == 2
    completed = subprocess.run(
        [sys.executable, str(audit.AUDITOR_DIR / "audit.py"), "--config", str(config),
         "--output-dir", str(output), "--no-reports"],
        cwd=tmp_path, capture_output=True, encoding="utf-8", check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""
    assert not output.exists()
