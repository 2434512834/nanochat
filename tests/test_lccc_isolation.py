"""Opt-in production conversion and pinned D32 archive paths, using tiny local sources."""

import json
from zipfile import ZipFile

import pyarrow.parquet as pq
import pytest

from data.cli import main as data_cli
from data.parquet import convert_to_parquet as conversion
from data.parquet.quality import normalized_hash, sha256_file, verify_manifest
from data.session_identity import SESSION_VERSION, session_hash
from scripts import d32_lccc


SUFFIX = {"val": "valid", "test": "test", "train": "train"}


def _rows():
    return {
        "val": [["ＦＯＯ　甲", "答Ａ"], ["甲乙", "丙"], ["一", "二", "尾"], ["保留", "样本"]],
        "test": [["foo甲", "答a"], ["原例", "测试"]],
        "train": [
            ["ＦＯＯ　甲", "答Ａ"], ["甲", "乙 丙"], ["一", " 二", "另一尾"], ["原例", "测 试"],
            ["x", "yz"], ["xy", "z"], [" X ", "yZ", "新尾"], ["同问", "答案一"], ["同问", "答案二"],
        ],
    }


def _source(root, rows):
    raw = root / "LCCC-base-split"
    raw.mkdir()
    files = {split: f"LCCC-base_{suffix}.json" for split, suffix in SUFFIX.items()}
    for split, name in files.items():
        (raw / name).write_text(json.dumps(rows[split]), encoding="utf-8")
    return dict(name="lccc_base", path=raw.name, split_files=files, record_type="dialogue_turns",
                duplicate_policy="drop", rows_per_shard=2, row_group_size=1, session_isolation=True)


def _read(directory, split):
    return [row for path in sorted((directory / split).glob("*.parquet"))
            for row in pq.ParquetFile(path).read().to_pylist()]


def _check_isolated(directory):
    verify_manifest(directory, reject_cross_split=True, require_split_identities=False)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    quality = manifest["quality_report"]
    exact = quality["exact_duplicates"]
    assert exact["session_isolation"]["version"] == SESSION_VERSION
    assert exact["session_isolation"]["priority"] == ["val", "test", "train"]
    assert (exact["dropped"], exact["cross_split"], exact["within_split"]) == (6, 5, 1)
    assert exact["by_split"] == {"val": 0, "test": 1, "train": 5}
    assert exact["by_match"] == quality["rejection_counts"] == {
        "normalized_exact_duplicate": 1, "complete_session_duplicate": 4, "compact_text_overlap": 1,
    }
    assert quality["rows_read"] == 15
    assert quality["rows_accepted"] == 9
    assert quality["rows_rejected"] == 6
    for stats in quality["by_source"].values():
        assert stats["rows_read"] == stats["rows_accepted"] + stats["rows_rejected"]
    val, test, train = (_read(directory, split) for split in SUFFIX)
    assert [row["turns"] for row in val] == _rows()["val"]
    assert [row["turns"] for row in test] == [["原例", "测试"]]
    assert [row["turns"] for row in train] == [["x", "yz"], ["xy", "z"], ["同问", "答案一"], ["同问", "答案二"]]
    assert val[0]["text"] == "ＦＯＯ　甲\n答Ａ"
    assert val[2]["group_id"] == session_hash(["一", "二"])
    assert train[0]["group_id"] != train[1]["group_id"]
    all_ids = {row["sample_id"] for row in val + test + train}
    for row in val + test + train:
        assert row["group_id"] and row["normalized_sha256"] == normalized_hash(row["text"])
        assert row["text"] == "\n".join(row["turns"])
    dropped = [json.loads(line) for line in (directory / "exact_duplicates.jsonl").read_bytes().splitlines()]
    assert len(dropped) == 6
    assert {r["first_sample_id"] for r in dropped} <= all_ids
    assert all("text" not in r and "turns" not in r for r in dropped)
    assert all(len(r["compact_sha256"]) == len(r["complete_pairs_sha256"]) == 64 for r in dropped)
    return manifest


def test_cli_retains_original_turns_and_isolates_heldout(tmp_path):
    _source(tmp_path, _rows())
    args = ["convert", "--dataset-path", str(tmp_path / "LCCC-base-split"),
            "--output-dir", str(tmp_path / "out"), "--preserve-turns", "--session-isolation"]
    assert data_cli(args) == 0
    directory = tmp_path / "out/lccc_base"
    _check_isolated(directory)
    assert data_cli([*args, "--reuse-existing"]) == 0
    assert data_cli([*args[:-1], "--reuse-existing"]) == 1
    shard = next((directory / "train").glob("*.parquet"))
    with shard.open("ab") as stream:
        stream.write(b"changed")
    assert data_cli([*args, "--reuse-existing"]) == 1


def test_no_downgrade_or_accidental_legacy_reuse(tmp_path):
    entry = _source(tmp_path, _rows())
    output = tmp_path / "out"

    def convert(settings, **kwargs):
        return conversion.convert_datasets({"datasets": [settings]}, tmp_path, output, **kwargs)

    with pytest.raises(ValueError, match="preserve-turns"):
        convert(entry)
    with pytest.raises(ValueError, match="duplicate_policy"):
        convert(dict(entry, duplicate_policy="error_cross_split"), preserve_turns=True)
    with pytest.raises(ValueError, match="must be a boolean"):
        convert(dict(entry, session_isolation="false"), preserve_turns=True)
    [old] = convert(dict(entry, session_isolation=False), preserve_turns=True)
    assert old["quality_report"]["exact_duplicates"]["dropped"] == 1
    with pytest.raises(ValueError, match="source or settings changed"):
        convert(entry, preserve_turns=True, reuse_existing=True)
    [new] = conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "new", preserve_turns=True)
    assert new["source_fingerprint"] == old["source_fingerprint"]
    assert new["cleaning_fingerprint"] != old["cleaning_fingerprint"]
    assert new["conversion_fingerprint"] != old["conversion_fingerprint"]
    _check_isolated(tmp_path / "new/lccc_base")


@pytest.mark.parametrize("field", ["group_id", "session_id", "source_thread"])
def test_source_groups_survive_and_are_exclusive_across_splits(tmp_path, field):
    def record(group, question):
        return {field: group, "text": [question, "答"]}

    entry = _source(tmp_path, {
        "val": [record("A", "问题甲")],
        "test": [record("B", "问题乙")],
        "train": [record("A", "不同文本"), record("C", "问题丙"), record("C", "问题丁")],
    })
    if field == "source_thread":
        entry["group_field"] = field
    [manifest] = conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    assert manifest["quality_report"]["rejection_counts"] == {"source_group_overlap": 1}
    assert [r["group_id"] for r in _read(tmp_path / "out/lccc_base", "train")] == [normalized_hash("C")] * 2


def test_multiline_boundaries_survive_and_duplicates_reference_the_right_session(tmp_path):
    def record(group, *turns):
        return {"group_id": group, "text": list(turns)}

    rows = {
        "val": [record("v1", "甲\n乙", "丙丁"), record("v2", "甲", "乙\n丙丁")],
        "test": [record("test", "测试", "回答")],
        "train": [
            record("t1", "一\n二", "三"), record("t2", "一", "二\n三"),
            record("t3", "一", "二\n三"), record("v2", "另一问题", "另一个回答"),
            record("t4", "甲", "乙 丙丁", "未答"), record("t5", "甲乙丙", "丁"),
            record("t6", "甲", "乙\n丙丁"),
        ],
    }
    entry = _source(tmp_path, rows)
    [manifest] = conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    directory = tmp_path / "out/lccc_base"
    verify_manifest(directory, reject_cross_split=True, require_split_identities=False)
    val, train = _read(directory, "val"), _read(directory, "train")
    assert [r["turns"] for r in val] == [r["text"] for r in rows["val"]]
    assert [r["turns"] for r in train] == [r["text"] for r in rows["train"][:2]]
    assert train[0]["text"] == train[1]["text"] == "一\n二\n三"
    dropped = [json.loads(line) for line in (directory / "exact_duplicates.jsonl").read_bytes().splitlines()]
    assert [(r["source_position"], r["match"], r["first_sample_id"]) for r in dropped] == [
        (3, "normalized_exact_duplicate", train[1]["sample_id"]),
        (4, "source_group_overlap", val[1]["sample_id"]),
        (5, "complete_session_duplicate", val[1]["sample_id"]),
        (6, "compact_text_overlap", val[0]["sample_id"]),
        (7, "normalized_exact_duplicate", val[1]["sample_id"]),
    ]
    assert manifest["quality_report"]["exact_duplicates"]["session_isolation"]["within_split"] == ["complete_pairs"]


def test_dropped_test_row_cannot_become_a_representative(tmp_path):
    entry = _source(tmp_path, {
        "val": [["甲", "乙"]],
        "test": [["甲", "乙", "丙"], ["测", "试"]],
        "train": [["甲乙", "丙"]],
    })
    conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    root = tmp_path / "out/lccc_base"
    assert [row["turns"] for row in _read(root, "test")] == [["测", "试"]]
    assert [row["turns"] for row in _read(root, "train")] == [["甲乙", "丙"]]


def test_heldout_group_takes_priority_over_a_within_split_session_match(tmp_path):
    entry = _source(tmp_path, {
        "val": [{"group_id": "held", "text": ["留出", "答案"]}],
        "test": [["测", "试"]],
        "train": [{"group_id": group, "text": ["问题", "回答"]} for group in ("train", "held")],
    })
    [manifest] = conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    exact = manifest["quality_report"]["exact_duplicates"]
    assert exact["by_match"] == {"source_group_overlap": 1}
    assert (exact["cross_split"], exact["within_split"]) == (1, 0)


@pytest.mark.parametrize("bad", [["单轮"], ["问", " "], ["问", "答", ""], ["问", 42],
                                 ["问", "\u200b"], {"text": ["问", "答"], "group_id": "\ufeff"},
                                 ["问", "\ud800"], {"text": ["问", "答"], "group_id": None}])
def test_unusable_session_blocks_publication(tmp_path, bad):
    rows = _rows()
    rows["train"].append(bad)
    entry = _source(tmp_path, rows)
    with pytest.raises(ValueError):
        conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    assert not (tmp_path / "out/lccc_base").exists()


def test_empty_after_session_filtering_is_not_published(tmp_path):
    rows = _rows()
    rows["train"] = [["一", "二"]]
    entry = _source(tmp_path, rows)
    with pytest.raises(ValueError, match="no usable records in train"):
        conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    assert not (tmp_path / "out/lccc_base").exists()


def test_ambiguous_group_fields_require_configuration(tmp_path):
    rows = _rows()
    rows["train"].append({"text": ["问", "答"], "session_id": "1", "group_id": "2"})
    entry = _source(tmp_path, rows)
    with pytest.raises(ValueError, match="specify group_field"):
        conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    assert not (tmp_path / "out/lccc_base").exists()


def test_source_changed_after_duplicate_filtering_is_not_published(tmp_path, monkeypatch):
    entry = _source(tmp_path, _rows())
    finalize = conversion._finalize_dataset

    def changed(*args, **kwargs):
        result = finalize(*args, **kwargs)
        (tmp_path / entry["path"] / entry["split_files"]["val"]).write_text("[]", encoding="utf-8")
        return result

    monkeypatch.setattr(conversion, "_finalize_dataset", changed)
    with pytest.raises(ValueError, match="Source file changed"):
        conversion.convert_datasets({"datasets": [entry]}, tmp_path, tmp_path / "out", preserve_turns=True)
    assert not (tmp_path / "out/lccc_base").exists()


def _archive(root, monkeypatch):
    path = root / "snapshot.zip"
    rows = _rows()
    with ZipFile(path, "w") as archive:
        for split, suffix in SUFFIX.items():
            archive.writestr(f"LCCC-base_{suffix}.json", json.dumps(rows[split]))
    monkeypatch.setattr(d32_lccc, "ARCHIVE", sha256_file(path))
    monkeypatch.setattr(d32_lccc, "SPLITS", tuple((s, n, len(rows[s])) for s, n in SUFFIX.items()))
    return path


def test_d32_pinned_archive_uses_standard_verifiable_manifest(tmp_path, monkeypatch):
    source = _archive(tmp_path, monkeypatch)
    out = tmp_path / "d32"
    d32_lccc.main([str(source), str(out), "--session-isolation"])
    manifest = _check_isolated(out)
    report = json.loads((out / "preflight.json").read_bytes())
    assert report["archive_sha256"] == manifest["archive_sha256"] == sha256_file(source)
    assert report["manifest_sha256"] == sha256_file(out / "manifest.json")
    for split, info in report["splits"].items():
        assert info["kept"] == manifest["splits"][split]["rows"]
        assert info["files"] == {p.name: sha256_file(p) for p in (out / split).glob("*.parquet")}
    with pytest.raises(FileExistsError):
        d32_lccc.prepare(source, out, session_isolation=True)
    d32_lccc.prepare(source, tmp_path / "legacy")
    assert len(_read(tmp_path / "legacy", "train")) == 8


def test_d32_rechecks_archive_before_publishing(tmp_path, monkeypatch):
    source = _archive(tmp_path, monkeypatch)
    isolated = d32_lccc._isolated

    def changed(*args, **kwargs):
        result = isolated(*args, **kwargs)
        with source.open("ab") as stream:
            stream.write(b"changed")
        return result

    monkeypatch.setattr(d32_lccc, "_isolated", changed)
    with pytest.raises(ValueError, match="archive changed"):
        d32_lccc.prepare(source, tmp_path / "d32", session_isolation=True)
    assert not (tmp_path / "d32").exists()
