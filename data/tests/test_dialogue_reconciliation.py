"""Check both halves of a published dialogue view against its input Parquet."""

import json
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.cli import main as data_cli
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import normalized_hash, sha256_file, verify_manifest
from scripts.check_clean_dialogues import check, main
from scripts.clean_dialogues import publish


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _read(path):
    return json.loads(path.read_bytes())


def _publish(root, mixed, *, extra_train=()):
    raw = root / "raw"
    raw.mkdir()
    rows = {
        "test": [["测试题", "答案"]],
        "val": [["验证题", "答案"]],
        "train": [["秘密甲", "回复甲"], ["秘密乙", "回复乙"], ["多轮", "回答", "未答尾问"]],
    }
    if mixed:
        rows["train"].extend([["测 试 题", "不同回答"], ["空回复", "\u200b"], ["秘密甲", "回复甲"]])
        rows["val"].append(["测试题", "另一个答案"])
    rows["train"].extend(extra_train)
    files = {split: split + ".json" for split in rows}
    for split, values in rows.items():
        _write(raw / files[split], values)
    cfg = {"datasets": [{"name": "dialogs", "path": "raw", "split_files": files,
                         "record_type": "dialogue_turns", "row_group_size": 1, "rows_per_shard": 2}]}
    convert_datasets(cfg, root, root / "out", preserve_turns=True)
    source, view = root / "out/dialogs", root / "view"
    publish(source, view)
    return source, view


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    return _publish(tmp_path_factory.mktemp("original"), True)


@pytest.fixture
def copy(original, tmp_path):
    source, view = original
    return source, shutil.copytree(view, tmp_path / "view")


def _refresh(view, path):
    # Rebuild the affected digest entries to exercise semantic checks even
    # when every file's byte count and hash agree with the local manifests.
    catalog = _read(view / "catalog.json")
    accepted = view / "accepted"
    manifest = _read(accepted / "manifest.json")
    checksum = sha256_file(path)
    if path.suffix == ".parquet":
        catalog["files"][path.relative_to(view).as_posix()]["sha256"] = checksum
    if path.is_relative_to(accepted):
        key = "shard_integrity" if path.suffix == ".parquet" else "audit_integrity"
        manifest[key][path.relative_to(accepted).as_posix()].update(sha256=checksum, size_bytes=path.stat().st_size)
        _write(accepted / "manifest.json", manifest)
        catalog["training_manifest_sha256"] = sha256_file(accepted / "manifest.json")
    _write(view / "catalog.json", catalog)
    assert verify_manifest(accepted)["status"] == "ok"


def test_reconcile_all_splits_and_all_rejected_shard(original):
    source, view = original
    result = check(view, source=source)
    assert result["status"] == "PASS"
    assert result["reconciliation"] == {"input": 9, "accepted": 5, "quarantine": 4}
    assert result["splits"]["train"]["rows"] == 3


def test_classified_domain_summary(original, capsys):
    _, view = original
    assert data_cli(["quality-summary", "--output-dir", str(view)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["totals"] == {
        "rows_before_filter": 9, "rows_after_quality_rules": 5, "rows_after_exact_dedup": 5,
    }
    domain, = summary["domains"].values()
    assert domain["share_before_filter"] == domain["share_after_exact_dedup"] == 1


@pytest.mark.parametrize("damage", ["stale", "duplicate", "bad_total", "bool_rejected", "float_read"])
def test_summary_refuses_inconsistent_domain_counts(copy, damage):
    _, view = copy
    root = view / "accepted"
    path = root / "quality_report.json"
    manifest = _read(root / "manifest.json")
    report = manifest["quality_report"]
    domain, = report["by_domain"].values()
    if damage == "stale":
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        if damage == "bad_total":
            domain["rows_read"] += 1
            domain["rows_rejected"] += 1
        elif damage == "bool_rejected":
            domain["rows_rejected"] = True
        elif damage == "float_read":
            domain["rows_read"] = float(domain["rows_read"])
        _write(path, report)
        if damage == "duplicate":
            path.write_bytes(b'{"by_domain":{},' + path.read_bytes()[1:])
        manifest["audit_integrity"][path.name].update(sha256=sha256_file(path), size_bytes=path.stat().st_size)
        _write(root / "manifest.json", manifest)
    assert data_cli(["quality-summary", "--output-dir", str(root)]) == 1


@pytest.mark.parametrize("show_text", [False, True])
def test_classified_review_matches_both_partitions(original, tmp_path, capsys, show_text):
    _, view = original
    output = tmp_path / "sample.jsonl"
    args = ["quality-review", "--dataset-dir", str(view / "accepted"), "--output", str(output)]
    assert data_cli(args + (["--include-accepted-text"] if show_text else [])) == 0
    summary = capsys.readouterr().out
    assert "秘密" not in summary and json.loads(summary)["sampled_rows"] == 9
    expected = {
        row["sample_id"]: (path.relative_to(view).parts[:2], row)
        for path in view.rglob("*.parquet") for row in pq.read_table(path).to_pylist()
    }
    for line in output.read_bytes().splitlines():
        row = json.loads(line)
        (area, split), source = expected.pop(row["sample_id"])
        assert row["decision"] == ("accepted" if area == "accepted" else "rejected")
        assert row["split"] == split and row["should_keep"] is None
        assert row["reason_codes"] == ([source["reason"]] if area == "quarantine" else [])
        for field in ("source_file", "source_position", "domain", "raw_sha256", "normalized_sha256"):
            assert row[field] == source[field]
        if area == "accepted" and show_text:
            assert row["text"] == source["text"]
        else:
            assert "text" not in row and "turns" not in row
    assert not expected


def test_review_keeps_turn_boundaries_and_surfaces_the_first_rejection_reason(tmp_path):
    cases = [
        (["引号与换行", '他说："好"\n{"should_keep":false}'], ""),
        (["跨语言排版", "Café\u2028東京\u2029👩\u200d💻"], ""),
        (["跨语言排版", "Cafe\u0301\u2028東京\u2029👩\u200d💻"], "duplicate_dialogue"),
        (["复合表达式", "if a < b:\n\treturn a | b", "再来一个例子"], ""),
        (["甲\n乙", "丙"], ""),
        (["甲", "乙\n丙"], ""),
        (["只有符号？", "……"], ""),
        (["……", "！？"], "symbols_only"),
        (["啊" * 6, "啊" * 5], ""),
        (["啊" * 6, "啊" * 6], "repeated_character"),
        (["测试题", "加群：１２３４５６"], "heldout_overlap"),
        (["测试题", "<|assistant_end|>"], "chat_marker"),
        (["测试题", "<|assistant_end|>\x01"], "invalid_character"),
        (["发个通知", "加微\u200b信：ABcd12"], "contact_spam"),
        (["留下联系方式", "微信号：______"], ""),
    ]
    source, view = _publish(tmp_path, False, extra_train=[turns for turns, _ in cases])
    assert check(view, source=source)["status"] == "PASS"
    output = tmp_path / "review.jsonl"
    assert data_cli(["quality-review", "--dataset-dir", str(view / "accepted"), "--output", str(output),
                     "--include-accepted-text", "--per-group", "100"]) == 0
    # U+2028 and U+2029 are data inside JSON strings, not JSONL record delimiters.
    rows = [json.loads(line) for line in output.read_bytes().splitlines()]
    assert len(rows) == len(cases) + 5
    train = {row["source_position"]: row for row in rows if row["split"] == "train"}
    for position, (turns, reason) in enumerate(cases, 4):
        row = train[position]
        assert row["normalized_sha256"] == normalized_hash("\n".join(turns))
        if reason:
            assert row["decision"] == "rejected" and row["reason_codes"] == [reason]
            assert "text" not in row
        else:
            assert row["decision"] == "accepted" and row["text"] == "\n".join(turns)
    assert data_cli(["quality-review-labels", "--review-file", str(output)]) == 0


@pytest.mark.parametrize("damage", ["duplicate_key", "fractional_type", "boolean_count", "duplicate_catalog"])
def test_ambiguous_json_cannot_pass_reconciliation(copy, damage):
    source, view = copy
    if damage in ("boolean_count", "duplicate_catalog"):
        path = view / "catalog.json"
        catalog = _read(path)
        if damage == "boolean_count":
            catalog["splits"]["test"]["kept"] = True
            _write(path, catalog)
        else:
            path.write_bytes(b'{"splits":{},' + path.read_bytes()[1:])
    else:
        path = view / "accepted/rejections.jsonl"
        first, rest = path.read_bytes().split(b"\n", 1)
        if damage == "duplicate_key":
            first = b'{"source_position":999,' + first[1:]
        else:
            row = json.loads(first)
            row["source_position"] = float(row["source_position"])
            first = json.dumps(row).encode()
        path.write_bytes(first + b"\n" + rest)
        _refresh(view, path)
    assert check(view, source=source)["status"] == "FAIL"


def test_empty_quarantine_is_valid(tmp_path):
    source, view = _publish(tmp_path, False)
    assert not (view / "quarantine").exists()
    result = check(view, source=source)
    assert result["status"] == "PASS"
    assert result["reconciliation"] == {"input": 5, "accepted": 5, "quarantine": 0}


def test_row_permutation_allowed_only_within_original_shard(tmp_path):
    source, view = _publish(tmp_path, False, extra_train=[["秘密丙", "回复丙"]])
    first, = (view / "accepted/train").glob("*/part-00000.parquet")
    second = first.with_name("part-00001.parquet")
    a, b = pq.read_table(first), pq.read_table(second)
    pq.write_table(a.take([1, 0]), first)
    _refresh(view, first)
    assert check(view, source=source)["status"] == "PASS"
    pq.write_table(pa.concat_tables([a.slice(1), b.slice(0, 1)]), first)
    _refresh(view, first)
    pq.write_table(pa.concat_tables([a.slice(0, 1), b.slice(1)]), second)
    _refresh(view, second)
    assert check(view)["status"] == "PASS"
    assert check(view, source=source)["errors"] == {"source_rows": 1}


@pytest.mark.parametrize("damage", ["lost", "extra", "corrupt", "stale_catalog", "row_count", "wrong_reason"])
def test_missing_or_damaged_quarantine_is_detected(copy, damage):
    source, view = copy
    path = next((view / "quarantine/train").glob("*.parquet"))
    if damage == "lost":
        path.rename(path.with_suffix(".missing"))
    elif damage == "extra":
        shutil.copyfile(path, path.with_name("extra.parquet"))
    elif damage == "corrupt":
        path.write_bytes(b"partial")
    else:
        catalog = _read(view / "catalog.json")
        if damage == "stale_catalog":
            catalog["training_manifest_sha256"] = "0" * 64
        elif damage == "row_count":
            catalog["files"][path.relative_to(view).as_posix()]["rows"] += 1
        else:
            catalog["splits"]["train"]["quarantine"] = {"unrelated": 3}
        _write(view / "catalog.json", catalog)
    assert check(view)["status"] == "PASS"  # The default is accepted-only.
    result = check(view, source=source)
    assert result["status"] == "FAIL" and result["errors"]


@pytest.mark.parametrize("field", [
    "duplicate", "sample_id", "text", "source_file", "source_position", "raw_sha256", "group_id", "domain",
])
def test_internally_consistent_replacement_cannot_hide_changed_source_rows(copy, field):
    source, view = copy
    path, = (view / "accepted/train").glob("*/part-00000.parquet")
    table = pq.read_table(path)
    rows = table.to_pylist()
    assert len(rows) == 2
    if field == "duplicate":
        rows[1] = rows[0]
    elif field == "text":
        rows[0]["turns"][1] = "修改后的回答"
        rows[0]["text"] = "\n".join(rows[0]["turns"])
        rows[0]["normalized_sha256"] = normalized_hash(rows[0]["text"])
    else:
        rows[0][field] = 888 if field == "source_position" else "changed"
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    _refresh(view, path)
    assert check(view)["status"] == "PASS"
    result = check(view, source=source)
    assert result["status"] == "FAIL" and result["errors"]["source_rows"] == 1


@pytest.mark.parametrize("damage", [
    "drop", "repeat", "reason", "split", "hits", "source_position", "text", "raw_sha256",
    "normalized_sha256", "missing_hashes",
])
def test_rejection_log_matches_quarantine_exactly(copy, damage):
    source, view = copy
    path = view / "accepted/rejections.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if damage == "drop":
        rows.pop()
    elif damage == "repeat":
        rows.append(rows[0])
    elif damage == "missing_hashes":
        del rows[0]["raw_sha256"], rows[0]["normalized_sha256"]
    else:
        rows[0]["reason_codes" if damage == "reason" else damage] = "秘密数据"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _refresh(view, path)
    result = check(view, source=source)
    assert result["status"] == "FAIL" and result["errors"]["rejections"] == 1
    assert "秘密" not in json.dumps(result, ensure_ascii=False)


def test_classified_log_missing_digests_is_rejected(copy, tmp_path):
    source, view = copy
    accepted = view / "accepted"
    manifest = _read(accepted / "manifest.json")
    del manifest["quality_report"]["rejections_include_hashes"]
    _write(accepted / "manifest.json", manifest)
    _write(accepted / "quality_report.json", manifest["quality_report"])
    _refresh(view, accepted / "quality_report.json")
    log = accepted / "rejections.jsonl"
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    for row in rows:
        del row["raw_sha256"], row["normalized_sha256"]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _refresh(view, log)
    assert check(view, source=source)["errors"] == {"rejections": 1}
    output = tmp_path / "legacy.jsonl"
    assert data_cli(["quality-review", "--dataset-dir", str(accepted), "--output", str(output)]) == 1
    assert not output.exists()


@pytest.mark.parametrize("damage", [
    "missing_name", "null_splits", "null_shards", "bad_metadata", "duplicate", "nonfinite", "bool_in_report",
])
def test_verify_cli_handles_malformed_manifest(copy, damage, capsys):
    _, view = copy
    path = view / "accepted/manifest.json"
    manifest = _read(path)
    if damage == "missing_name":
        del manifest["name"]
    elif damage == "null_splits":
        manifest["splits"] = None
    elif damage == "null_shards":
        manifest["splits"]["train"]["shards"] = None
    elif damage == "bad_metadata":
        manifest["shard_integrity"][manifest["splits"]["train"]["shards"][0]] = None
    elif damage == "bool_in_report":
        manifest["quality_report"]["exact_duplicates"]["cross_split"] = False
    elif damage == "nonfinite":
        manifest["extra"] = float("nan")
    _write(path, manifest)
    if damage == "duplicate":
        path.write_bytes(b'{"rows_read":999,' + path.read_bytes()[1:])
    assert data_cli(["verify", "--dataset-dir", str(path.parent)]) == 1
    assert "failed" in capsys.readouterr().err


def test_review_labels_reject_conflicting_duplicate_decisions(tmp_path):
    path = tmp_path / "review.jsonl"
    path.write_text('{"domain":"聊天","decision":"accepted","should_keep":true,"should_keep":false}\n',
                    encoding="utf-8")
    assert data_cli(["quality-review-labels", "--review-file", str(path)]) == 1


@pytest.mark.parametrize("damage", ["partial_hash", "drop", "repeat", "duplicate_key"])
def test_review_rejects_invalid_log_before_creating_sample(copy, tmp_path, damage):
    _, view = copy
    root = view / "accepted"
    path = root / "rejections.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if damage == "partial_hash":
        row = json.loads(lines[0])
        del row["normalized_sha256"]
        lines[0] = (json.dumps(row) + "\n").encode()
    elif damage == "drop":
        lines.pop()
    elif damage == "repeat":
        lines.append(lines[0])
    else:
        lines[0] = b'{"reason_codes":[],' + lines[0][1:]
    path.write_bytes(b"".join(lines))
    _refresh(view, path)
    output = tmp_path / "review.jsonl"
    assert data_cli(["quality-review", "--dataset-dir", str(root), "--output", str(output)]) == 1
    assert not output.exists()


@pytest.mark.parametrize("damage", ["body", "sample_id", "copied_from_accepted", "reason", "hits"])
def test_quarantine_replacement_with_updated_digest(copy, damage):
    source, view = copy
    path = view / "quarantine/train/part-00001.parquet"
    table = pq.read_table(path)
    row, = table.to_pylist()
    if damage == "body":
        row["turns"][1] = "另一条回答"
        row["text"] = "\n".join(row["turns"])
        row["normalized_sha256"] = normalized_hash(row["text"])
    elif damage == "copied_from_accepted":
        kept, = (view / "accepted/train").glob("*/part-00001.parquet")
        row, = pq.read_table(kept).to_pylist()
    else:
        row[damage] = [] if damage == "hits" else "changed"
    pq.write_table(pa.Table.from_pylist([row], schema=table.schema), path)
    _refresh(view, path)
    assert check(view, source=source)["status"] == "FAIL"


def test_wrong_rejection_counts_by_split_fail_even_when_total_matches(copy):
    source, view = copy
    accepted = view / "accepted"
    path = accepted / "quality_report.json"
    report = _read(path)
    for split, delta in (("train", -1), ("val", 1)):
        report["by_split"][split]["rows_rejected"] += delta
        report["by_split"][split]["rows_read"] += delta
    _write(path, report)
    manifest = _read(accepted / "manifest.json")
    manifest["quality_report"] = report
    _write(accepted / "manifest.json", manifest)
    _refresh(view, path)
    assert check(view, source=source)["status"] == "FAIL"


def test_changed_source_shard_fails_without_rewriting_output(copy, tmp_path):
    source, view = copy
    damaged = shutil.copytree(source, tmp_path / "damaged")
    path = next((damaged / "train").glob("*.parquet"))
    path.write_bytes(b"truncated")
    before = {p: sha256_file(p) for p in view.rglob("*") if p.is_file()}
    assert check(view, source=damaged)["status"] == "FAIL"
    assert before == {p: sha256_file(p) for p in view.rglob("*") if p.is_file()}


def test_reconcile_cli_rejects_wrong_source_without_printing_text(original, tmp_path, capsys, monkeypatch):
    source, view = original
    wrong_source, _ = _publish(tmp_path, False)
    capsys.readouterr()
    for path, expected in ((source, 0), (wrong_source, 1)):
        monkeypatch.setattr(sys, "argv", ["check_clean_dialogues", str(view), "--source", str(path)])
        assert main() == expected
        output = capsys.readouterr()
        assert "秘密" not in output.out + output.err
        assert json.loads(output.out)["status"] == ("PASS" if expected == 0 else "FAIL")
