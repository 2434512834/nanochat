"""Regression tests for ambiguous mappings and damaged corpus publications."""

import json

import pyarrow.parquet as pq
import pytest

from data import cli
from data.data_auditor import audit
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import sha256_file, verify_manifest


@pytest.mark.parametrize("entry", [
    "text_field: chosen\n    text_field: rejected",
    "field_mapping: {chosen: answer, chosen: question}",
    "role_mapping: {提问者: user, '提问者': assistant}",
    "source_id: other",
])
def test_audit_rejects_duplicate_settings_before_scan(tmp_path, entry):
    config = tmp_path / "sources.yaml"
    config.write_text(f"sources:\n  - source_id: pref\n    {entry}\n", encoding="utf-8")
    with pytest.raises(audit.AuditConfigError, match="重复"):
        audit.load_sources(config)


@pytest.mark.parametrize("entry", [
    "text_field: chosen\n    text_field: rejected",
    "quality_rules: {min_chars: 32, min_chars: 0}",
    "split_files: {train: train.jsonl, train: test.jsonl}",
    "quality_rules: {max_control_ratio: 0}\n    quality_rules: {}",
])
@pytest.mark.parametrize("command", ["inspect", "validate", "convert"])
def test_dataset_cli_rejects_duplicate_settings(tmp_path, capsys, command, entry):
    config = tmp_path / "datasets.yaml"
    config.write_text(f"datasets:\n  - name: pref\n    path: pref.jsonl\n    {entry}\n", encoding="utf-8")
    (tmp_path / "pref.jsonl").write_text(
        '{"text":"正常文本","chosen":"好答案","rejected":"错误答案"}', encoding="utf-8")
    args = [command, "--config", str(config), "--dataset-path", str(tmp_path)]
    if command == "convert":
        args.extend(["--output-dir", str(tmp_path / "out")])
    assert cli.main(args) == 1
    captured = capsys.readouterr()
    assert "duplicate" in captured.err.lower() and not captured.out
    assert not (tmp_path / "out").exists()


def test_anchors_allow_explicit_overrides_without_changing_defaults(tmp_path):
    config = tmp_path / "shared.yaml"
    config.write_text("""\
defaults: &base
  text_field: text
  quality_rules: &rules {min_chars: 2, max_chars: 100}
sources:
  - {<<: *base, source_id: pref, text_field: chosen}
datasets:
  - <<: *base
    name: preferred
    text_field: chosen
    quality_rules: {<<: *rules, min_chars: 5}
  - {<<: *base, name: original}
""", encoding="utf-8")
    source, = audit.load_sources(config)
    first, second = cli._load_config(config)["datasets"]
    assert source["text_field"] == first["text_field"] == "chosen"
    assert second["text_field"] == "text"
    assert first["quality_rules"] == {"min_chars": 5, "max_chars": 100}
    assert second["quality_rules"] == {"min_chars": 2, "max_chars": 100}


@pytest.mark.parametrize("bad", [
    "!!seq invalid: 1",
    "!!map invalid: 2",
    "nested: !!python/name:builtins.str",
    "defaults: &opts {key: old, key: new}\nmerged: {<<: *opts}",
])
def test_bad_yaml_returns_controlled_errors(tmp_path, capsys, bad):
    config = tmp_path / "input.yaml"
    config.write_text(f"sources: []\ndatasets: []\n{bad}\n", encoding="utf-8")
    with pytest.raises(audit.AuditConfigError):
        audit.load_sources(config)
    assert cli.main(["validate", "--config", str(config)]) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_bare_message_objects_still_accept_per_message_fields(tmp_path):
    path = tmp_path / "turns.jsonl"
    path.write_text(json.dumps([{"speaker": "human", "body": "问题"}, {"speaker": "gpt", "body": "答案"}]),
                    encoding="utf-8")
    config = tmp_path / "sources.yaml"
    config.write_text(json.dumps({"sources": [{
        "source_id": "chat", "path": str(path), "format": "jsonl",
        "field_mapping": {"speaker": "role", "body": "text"},
    }]}), encoding="utf-8")
    summary = audit.run_audit(config, tmp_path / "unused", write_reports=False, collect_structure=True)
    view = summary["sources"]["chat"]
    assert view["by_type"] == {"single": 1}
    assert view["roles"] == {"user": 1, "assistant": 1}
    assert view["issues"] == {}


@pytest.mark.parametrize("mapping", [{"doc.body": "text"}, {"prompt": "question", "chosen": "answer"}])
@pytest.mark.parametrize("fmt", ["json", "jsonl"])
def test_declared_columns_do_not_absorb_bare_json_records(tmp_path, mapping, fmt):
    rows = ["游离文本", ["缺列的问题", "缺列的回答"],
            {"doc": {"body": "正文"}, "prompt": "问题", "chosen": "正例", "rejected": "反例"}]
    path = tmp_path / f"input.{fmt}"
    path.write_text(json.dumps(rows) if fmt == "json" else "\n".join(map(json.dumps, rows)), encoding="utf-8")
    config = tmp_path / "sources.yaml"
    config.write_text(json.dumps({"sources": [{
        "source_id": "mixed", "path": str(path), "format": fmt, "field_mapping": mapping,
    }]}), encoding="utf-8")
    summary = audit.run_audit(config, tmp_path / "unused", write_reports=False, collect_structure=True)
    view = summary["sources"]["mixed"]
    assert view["fields"]["$"] == {"str": 1, "array": 1, "object": 1}
    assert (view["normalized"], view["normalization_failures"]) == (1, 2)
    assert view["issues"]["unmapped_record"] == 2
    assert not (tmp_path / "unused").exists()


@pytest.fixture
def published(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {key: f"{key}.jsonl" for key in ("train", "val", "test")}
    for split, filename in files.items():
        values = [split + "正文", split + "续文", ""] if split == "train" else [split + "独立文本"]
        (raw / filename).write_text("\n".join(json.dumps({"text": s}) for s in values), encoding="utf-8")
    config = {"datasets": [{"name": "corpus", "path": "raw", "split_files": files, "rows_per_shard": 1}]}
    out = tmp_path / "out"
    manifest, = convert_datasets(config, tmp_path, out)
    root = out / "corpus"
    assert verify_manifest(root)["verified_shards"] == 4
    return config, manifest, root


@pytest.mark.parametrize("damage", [
    "split", "bool_count", "read", "skipped", "missing_count", "quality", "shard", "swapped_shards",
])
def test_verify_and_reuse_reject_inconsistent_row_counts(published, tmp_path, damage):
    config, manifest, root = published
    train = manifest["splits"]["train"]
    if damage == "split":
        train["rows"] += 1
    elif damage == "bool_count":
        manifest["splits"]["val"]["rows"] = True
    elif damage == "read":
        manifest["rows_read"] += 1
    elif damage == "skipped":
        manifest["rows_skipped"] = 0
    elif damage == "missing_count":
        del train["rows"]
    elif damage == "quality":
        report = manifest["quality_report"]
        report["by_split"]["train"]["rows_accepted"] += 1
        path = root / "quality_report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        manifest["audit_integrity"][path.name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    elif damage == "shard":
        manifest["shard_integrity"][train["shards"][0]]["rows"] = 2
    else:
        # A valid Parquet file with correctly updated bytes and digest but the wrong number of rows.
        path = root / train["shards"][0]
        table = pq.read_table(path)
        pq.write_table(table.take([0, 0]), path)
        manifest["shard_integrity"][train["shards"][0]] = {
            "sha256": sha256_file(path), "size_bytes": path.stat().st_size,
        }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = {p: sha256_file(p) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="row count"):
        verify_manifest(root)
    with pytest.raises(ValueError, match="row count"):
        convert_datasets(config, tmp_path, root.parent, reuse_existing=True)
    assert before == {p: sha256_file(p) for p in root.rglob("*") if p.is_file()}
