"""Check the projected training text against independent, hand-labelled examples."""

import csv
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.data_auditor import audit
from data.data_auditor.data_reader.loader import iter_records as audit_records
from data.data_auditor.data_reader.normalizer import (
    normalize_record,
    validate_normalizer_config,
)
from data.dataset_reader import iter_records
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import verify_manifest


def write_rows(path, rows):
    if path.suffix == ".parquet":
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)
    elif path.suffix in (".csv", ".tsv"):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t" if path.suffix == ".tsv" else ",")
            writer.writeheader()
            writer.writerows(rows)
    elif path.suffix == ".json":
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8-sig")
    else:
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8-sig")


def source_for(path, **options):
    return {"source_id": "projection", "format": path.suffix[1:], "path": str(path), **options}


@pytest.mark.parametrize("fmt", ["json", "jsonl", "ndjson", "csv", "tsv", "parquet"])
def test_preference_columns_through_export(tmp_path, fmt):
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {split: f"{split}.{fmt}" for split in ("train", "test", "val")}
    options = {"text_columns": ["prompt", "chosen"], "batch_size": 1}
    expected = {}
    for split, filename in files.items():
        rows = [
            {"prompt": split + " 写一段代码", "chosen": "if a:\r\n\treturn '👩‍💻'", "response": "错误候选",
             "rejected": "负例\ufffd", "text": "默认正文"},
            {"prompt": " \u200b", "chosen": split + ' 他说，"好"\u2028再见 ', "response": "干扰",
             "rejected": "反例", "text": "兜底正文"},
            {"prompt": split + "　保留全角空格　", "chosen": None, "response": "不能补答",
             "rejected": "不能补答", "text": "不能补答"},
            {"prompt": "\u200b", "chosen": "\ufeff", "response": "不能补答", "rejected": "反例", "text": "干扰"},
        ]
        path = raw / filename
        write_rows(path, rows)
        wanted = [split + " 写一段代码\nif a:\r\n\treturn '👩‍💻'", split + ' 他说，"好"\u2028再见 ',
                  split + "　保留全角空格　", ""]
        source = source_for(path, **options)
        audited = audit_records(source, base_dir=tmp_path)
        for record, converted, text in zip(audited, iter_records(path, options), wanted, strict=True):
            result = normalize_record(record, source)
            assert result.sample.raw_fields == record.raw
            assert [m.text for m in result.sample.messages] == [text]
            assert record.source_record == converted.position
            assert converted.text == (text or None)
            if text:
                expected[filename, converted.position] = text
    cfg = {"datasets": [{"name": "pref", "path": "raw", "split_files": files, "rows_per_shard": 2,
                         "quality_rules": {"max_replacement_ratio": 0}, **options}]}
    manifest, = convert_datasets(cfg, tmp_path, tmp_path / "out")
    root = tmp_path / "out/pref"
    assert (manifest["rows_read"], manifest["rows_skipped"]) == (12, 3)
    assert verify_manifest(root, reject_cross_split=True, require_split_identities=False)["status"] == "ok"
    for path in root.rglob("*.parquet"):
        for row in pq.read_table(path).to_pylist():
            assert row["text"] == expected.pop((row["source_file"], row["source_position"]))
    assert not expected


@pytest.mark.parametrize("fmt", ["json", "jsonl", "ndjson", "parquet"])
def test_single_selected_column_supplies_dialogue_turns(tmp_path, fmt):
    path = tmp_path / f"chat.{fmt}"
    turns = ["问题\n带换行", "正常回答", "尚未回答"]
    write_rows(path, [{"payload": {"turns": turns}, "messages": ["错误问题", "错误答案"], "text": ["干扰"]}])
    source = source_for(path, text_columns=["payload.turns"], record_type="dialogue_turns")
    record, = audit_records(source, base_dir=tmp_path)
    converted, = iter_records(path, source)
    sample = normalize_record(record, source).sample
    assert [m.text for m in sample.messages] == converted.turns == turns
    assert [m.role for m in sample.messages] == ["user", "assistant", "user"]
    assert sample.issues == ("missing_reply",)


@pytest.mark.parametrize("options", [
    {"text_columns": []}, {"text_columns": "chosen"}, {"text_columns": ["body", "body"]},
    {"text_columns": ["a", " "]}, {"text_columns": ["a", []]}, {"text_columns": None},
    {"text_columns": ["a"], "text_field": "b"},
    {"text_columns": ["a", "b"], "record_type": "dialogue_turns"},
])
def test_invalid_column_configuration_is_rejected_before_reading(tmp_path, options):
    path = tmp_path / "missing.jsonl"
    with pytest.raises(ValueError):
        validate_normalizer_config(source_for(path, **options))
    with pytest.raises(ValueError):
        list(iter_records(path, options))


def test_structure_shows_missing_null_blank_and_invalid_separately(tmp_path, capsys):
    path = tmp_path / "mixed.jsonl"
    rows = [
        {"payload": {"q": "私密问题"}, "chosen": "私密答案", "rejected": "负例\ufffd"},
        {"payload.q": "优先字面键", "payload": {"q": "嵌套干扰"}, "chosen": None},
        {"payload": {"q": "\u200b"}, "chosen": " \t", "text": "禁止回退"},
        {"payload": {"q": "问题"}, "chosen": {"reply": "对象"}, "text": "禁止回退"},
        {"payload": None, "chosen": "只有回答", "prompt": "禁止回退"},
        "裸字符串", ["裸问", "裸答"],
    ]
    write_rows(path, rows)
    source = source_for(path, text_columns=["chosen", "payload.q"])
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({"sources": [source]}), encoding="utf-8")
    output = tmp_path / "unused"
    assert audit.main(["--structure", "--config", str(cfg), "--output-dir", str(output)]) == 1
    terminal = capsys.readouterr().out
    assert not output.exists() and "私密" not in terminal and "负例" not in terminal
    summary = json.loads(terminal)["projection"]
    assert summary["column_states"] == {
        "chosen": {"visible": 2, "null": 1, "blank": 1, "invalid": 1, "missing": 2},
        "payload.q": {"visible": 3, "blank": 1, "missing": 3},
    }
    assert summary["layouts"] == {"text": 3}
    assert summary["normalization_failures"] == 4
    assert summary["fields"]["$.rejected"] == {"str": 1}
    assert summary["rule_hits"] == {"empty_text": 1}
    expected = ["私密答案\n私密问题", "优先字面键", None, None, None, None, None]
    assert [r.text for r in iter_records(path, source)] == expected
    for record, text in zip(audit_records(source, base_dir=tmp_path), expected, strict=True):
        sample = normalize_record(record, source).sample
        if sample is None:
            assert text is None
        else:
            assert (sample.messages[0].text or None) == text


def instruction_data(root):
    raw = root / "raw"
    raw.mkdir()
    files = {s: f"{s}.json" for s in ("train", "val", "test")}
    for split, filename in files.items():
        rows = [{"instruction": split + " 回答问题", "input": "", "reply": {"text": "正常答案"}}]
        if split == "train":
            rows.extend([
                {"instruction": "只有指令", "input": "可选上下文", "reply": {"text": None}},
                {"instruction": "\u200b", "input": None, "reply": {"text": "孤立答案"}},
                {"instruction": "问题私密", "input": "", "reply": {"text": "\ufeff\t "}},
                {"instruction": " ", "input": "中", "reply": {"text": ""}},
                {"instruction": "带连接符", "input": None, "reply": {"text": "👩‍💻"}},
                {"instruction": "无回答", "input": "上下文", "reply": {}},
                {"instruction": "类型错误", "input": "", "reply": {"text": False}},
                {"instruction": "键名优先", "input": "", "reply.text": "", "reply": {"text": "禁止补答"}},
            ])
        # A JSON suffix is common on multi-turn dumps containing one document per line.
        (raw / filename).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return {"name": "chat", "path": "raw", "split_files": files, "json_layout": "lines",
            "text_columns": ["instruction", "input", "reply.text"], "rows_per_shard": 2}


def test_required_columns_filter_only_incomplete_records_and_invalidate_reuse(tmp_path):
    dataset = instruction_data(tmp_path)
    default = {"datasets": [dataset]}
    baseline, = convert_datasets(default, tmp_path, tmp_path / "default")
    assert baseline["rows_skipped"] == 2
    rules = {"required_text_columns": ["instruction", "reply.text"], "min_chars": 2}
    strict = {"datasets": [{**dataset, "quality_rules": rules}]}
    with pytest.raises(ValueError, match="settings changed"):
        convert_datasets(strict, tmp_path, tmp_path / "default", reuse_existing=True)
    out = tmp_path / "strict"
    manifest, = convert_datasets(strict, tmp_path, out)
    assert manifest["source_fingerprint"] == baseline["source_fingerprint"]
    assert manifest["cleaning_fingerprint"] != baseline["cleaning_fingerprint"]
    assert manifest["rows_read"] == 11 and manifest["rows_skipped"] == 7
    assert manifest["quality_report"]["rejection_counts"] == {
        "required_text_columns": 5, "min_chars": 1, "reader_error": 2,
    }
    folder = out / "chat"
    assert verify_manifest(folder)["status"] == "ok"
    rows = [row for path in (folder / "train").glob("*.parquet") for row in pq.read_table(path).to_pylist()]
    assert {row["source_position"]: row["text"] for row in rows} == {
        1: "train 回答问题\n正常答案", 6: "带连接符\n👩‍💻",
    }
    log = (folder / "rejections.jsonl").read_text(encoding="utf-8")
    assert "问题私密" not in log and "禁止补答" not in log
    rejected = {r["source_position"]: r for r in map(json.loads, log.splitlines())}
    for position, names in {2: ["reply.text"], 3: ["instruction"], 4: ["reply.text"],
                            5: ["instruction", "reply.text"], 9: ["reply.text"]}.items():
        matched, = [r for r in rejected[position]["reasons"] if r["rule_id"] == "required_text_columns"]
        assert matched["empty_columns"] == names
    assert set(rejected[5]["reason_codes"]) == {"required_text_columns", "min_chars"}
    for position in (7, 8):
        assert rejected[position]["reason_codes"] == ["reader_error"]
    reused, = convert_datasets(strict, tmp_path, out, reuse_existing=True)
    assert reused["conversion_fingerprint"] == manifest["conversion_fingerprint"]


@pytest.mark.parametrize("required", [
    None, [], "reply.text", [""], [["reply.text"]], ["instruction", "instruction"], ["not_selected"],
])
def test_required_columns_reject_bad_configuration_before_publication(tmp_path, required):
    dataset = instruction_data(tmp_path)
    dataset["quality_rules"] = {"required_text_columns": required}
    with pytest.raises(ValueError, match="required_text_columns"):
        convert_datasets({"datasets": [dataset]}, tmp_path, tmp_path / "out")
    assert not (tmp_path / "out/chat").exists()


@pytest.mark.parametrize("layout", ["plain_text", "single_field", "dialogue_turns"])
def test_required_columns_need_named_text_projection(tmp_path, layout):
    dataset = instruction_data(tmp_path)
    if layout == "single_field":
        del dataset["text_columns"]
        dataset["text_field"] = "instruction"
    elif layout == "dialogue_turns":
        dataset.update(record_type=layout, text_columns=["instruction"])
    else:
        for split in dataset["split_files"]:
            path = tmp_path / "raw" / f"{split}.txt"
            path.write_text("普通文本\n", encoding="utf-8")
            dataset["split_files"][split] = path.name
    dataset["quality_rules"] = {"required_text_columns": ["instruction"]}
    with pytest.raises(ValueError, match="required_text_columns"):
        convert_datasets({"datasets": [dataset]}, tmp_path, tmp_path / "out")
    assert not (tmp_path / "out/chat").exists()
