import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.cli import main
from data.parquet.convert_to_parquet import convert_datasets, iter_dataset_sources
from data.parquet.quality import (
    _character_shingles, _shingle_prefix, audit_split_contamination, near_duplicate_full_scan,
    near_duplicate_review, sha256_file, verify_manifest,
)
from data.text_signals import has_visible_text
from nanochat.chat_protocol import render_conversation
from nanochat.training_ops.quality import audit_sources
from scripts.check_clean_dialogues import check
from scripts.clean_dialogues import publish
from tasks.lccc import LCCC


def source(tmp_path, name, rows, *, split="train", reader=None):
    path = tmp_path / f"{name}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return dict(source_id=name, path=path, split=split, reader=reader or {})


@pytest.mark.parametrize("heldout", ["val", "validation"])
def test_incomplete_partition_fails_before_planning(tmp_path, heldout):
    for split in ("train", heldout):
        (tmp_path / split).mkdir()
        (tmp_path / split / "examples.jsonl").write_text('{"text":"sample"}\n')
    with pytest.raises(ValueError, match="split_files"):
        list(iter_dataset_sources({"datasets": [{"path": ".", "name": "probe"}]}, tmp_path))


def test_prefix_keeps_decimal_boundary_candidate():
    text = "".join(chr(0x4E00 + i) for i in range(29))
    left, right = map(_character_shingles, (text, text[-18:]))
    assert len(left & right) / len(left | right) == 0.56
    assert set(_shingle_prefix(left, 0.56)) & set(_shingle_prefix(right, 0.56))


@pytest.mark.parametrize("text", ["\u200b", "\ufeff", "\u200d", "\u2060", "\u200e", "\ufe0f", "\u202a\u202c"])
def test_invisible_answers(text):
    assert not has_visible_text(text)
    assert has_visible_text("好" + text)


def test_lccc_publication_and_loader_keep_visible_code_points(tmp_path):
    invisible = ["\u200b", "\ufeff", "\u200d", "\u2060", "\u200e", "\ufe0f", "\u202a\u202c"]
    visible = ["好", "👩🏽‍💻", "می‌روم", "if True:\n    print(1)"]
    rows = {
        "train": [{"text": [f"训练问题{i}", value]} for i, value in enumerate(invisible + visible)],
        "val": [{"text": ["验证问题", "验证回答"]}],
        "test": [{"text": ["测试问题", "测试回答"]}],
    }
    converted, _ = convert_fixture(tmp_path, rows, "converted", preserve_turns=True, record_type="dialogue_turns")
    output = tmp_path / "classified"
    publish(converted, output)
    result = check(output, source=converted)
    assert result["status"] == "PASS"
    dataset = LCCC(output / "accepted", "train")
    conversations = [dataset.get_example(i)["messages"] for i in range(dataset.num_examples())]
    assert len(conversations) == len(visible)
    assert {m[0]["content"]: m[1]["content"] for m in conversations} == {
        f"训练问题{i}": text for i, text in enumerate(visible, start=len(invisible))
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_rejected_rows_do_not_reserve_training_identity(tmp_path, reverse):
    rows = [{"text": "相同正文", "supervised": n} for n in ([2, 0] if reverse else [0, 2])]
    report = audit_sources([source(tmp_path, "train", rows)], output=tmp_path / "view",
                           options={"policy": "quarantine", "reject": ["duplicate_raw"]})
    accepted, = (tmp_path / "view").glob("*.accepted.jsonl")
    assert [json.loads(line)["supervised"] for line in accepted.read_text(encoding="utf-8").splitlines()] == [2]
    assert report["sources"][0]["rejected"] == 1


def test_rejected_rows_do_not_reserve_near_duplicate_across_files(tmp_path):
    body = "一份供近重复检查保留引用的完整正文"
    bad = source(tmp_path, "a", [{"text": body, "supervised": 0}])
    good = source(tmp_path, "b", [{"text": body, "supervised": 2}])
    result = audit_sources([bad, good], output=tmp_path / "view",
                           options={"policy": "quarantine", "reject": ["duplicate_near"]})
    assert result["duplicates"]["near"] == 1
    assert [row["accepted"] for row in result["sources"]] == [0, 1]


@pytest.mark.parametrize("session_isolation", [False, True])
def test_dialogue_tail_protects_complete_heldout_pair(tmp_path, session_isolation):
    reader = {"record_type": "dialogue_turns"}
    val = source(tmp_path, "val", [["保留问题", "保留答案", "之后再问"]], split="val", reader=reader)
    train = source(tmp_path, "train", [["保留问题", "另一个答案"]], reader=reader)
    report = audit_sources([train, val], output=tmp_path / "view",
                           options={"policy": "quarantine", "session_isolation": session_isolation})
    assert report["sources"][0]["rejected"] == 0
    assert report["leakage"]["prompt"] == 1
    assert report["sources"][1]["rejected"] == 1


def convert_fixture(tmp_path, rows, name, *, workers=1, preserve_turns=False, **options):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    for split, values in rows.items():
        directory = raw / split
        directory.mkdir(exist_ok=True)
        source(directory, "source", values)
    names = {"train", "val", "test"}
    assert set(rows) == names
    result, = convert_datasets({"datasets": [{"name": "probe", "path": "raw", **options}]},
                               tmp_path, tmp_path / name, workers=workers, preserve_turns=preserve_turns)
    return tmp_path / name / "probe", result


def test_full_scan_and_clean_find_boundary(tmp_path):
    text = "".join(chr(0x4E00 + i) for i in range(29))
    rows = {split: [{"text": value, "group": split}] for split, value in
            zip(("train", "val", "test"), (text, text[-18:], "独立测试文档"))}
    root, _ = convert_fixture(tmp_path, rows, "converted", group_field="group")
    report = near_duplicate_full_scan(root, threshold=0.56)
    assert report["candidate_pairs"] == report["review_pairs"] == 1
    assert audit_split_contamination(root)["near_pending_review"] == 1
    assert not audit_split_contamination(root)["passed"]
    path = root / "near_duplicate_report.json"
    path.write_text(json.dumps({**report, "method": "character-5gram-jaccard-prefix-full-scan-v1"}))
    assert not audit_split_contamination(root)["near_scope_complete"]
    sources = [source(tmp_path, split, values, split=split) for split, values in rows.items()]
    clean = audit_sources(sources, output=tmp_path / "view",
                          options={"policy": "quarantine", "near_threshold": 0.56, "block_cross": ["near"]})
    assert clean["leakage"]["near"] == 1
    assert clean["status"] == "BLOCKED"


def test_prefix_matches_brute_force_boundary():
    text = "".join(chr(0x4E00 + i) for i in range(29))
    shingles = [_character_shingles(s) for s in (text, text[-18:], text[:-2] + "中文", "短", "短短短短短短", "🙂")]
    for threshold in (0.559999, 0.56, 0.560001, 0.85, 1.0):
        prefixes = [set(_shingle_prefix(shingle, threshold)) for shingle in shingles]
        for a, left in enumerate(shingles):
            for b, right in enumerate(shingles):
                if len(left & right) / len(left | right) >= threshold:
                    assert prefixes[a] & prefixes[b]


class ByteTokenizer:
    def get_bos_token_id(self):
        return 1000

    def encode_special(self, text):
        return 1000 + len(text)

    def encode(self, text):
        return list(text.encode("utf-8"))


def test_clean_and_renderer_agree_on_tool_calls_and_content(tmp_path):
    def row(question, answer):
        return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}
    inputs = [
        row([{"type": "text", "text": "你好"}], "无法渲染"),
        row("孤立工具结果", [{"type": "python_output", "text": "42"}]),
        row("合法工具", [{"type": "python", "text": "6 * 7"}, {"type": "python_output", "text": "42"}]),
        row("普通问题", "好👩🏽‍💻"),
        row("结构化问题", [{"type": "final", "text": "结果"}]),
    ]
    result = audit_sources([source(tmp_path, "chat", inputs)], output=tmp_path / "view",
                           options={"policy": "quarantine"})
    assert result["sources"][0]["findings"]["invalid_messages"] == 2
    accepted, = (tmp_path / "view").glob("*.accepted.jsonl")
    assert [json.loads(line) for line in accepted.read_text(encoding="utf-8").splitlines()] == inputs[2:]
    for item in inputs[2:]:
        _, mask = render_conversation(ByteTokenizer(), item)
        assert sum(mask) > 1
    for item in inputs[:2]:
        with pytest.raises(ValueError):
            render_conversation(ByteTokenizer(), item)


def test_file_rejection_and_registry(tmp_path):
    rows = [{"text": "相同文件内容"}]
    sources = [source(tmp_path, name, rows) for name in ("one", "two")]
    result = audit_sources(sources, output=tmp_path / "view",
                           options={"policy": "quarantine", "reject": ["duplicate_file"]})
    assert result["duplicates"]["file"] == 1
    assert [stats["accepted"] for stats in result["sources"]] == [1, 0]
    assert [stats["quarantined"] for stats in result["sources"]] == [0, 1]
    with pytest.raises(ValueError, match="Invalid reject"):
        audit_sources(sources, options={"reject": ["duplicate_gold_in_prompt"]})


@pytest.mark.parametrize("first_full", [False, True])
def test_near_reports_cannot_replace_existing_pair(tmp_path, first_full):
    rows = {split: [{"text": f"Independent example in {split}."}] for split in ("train", "val", "test")}
    root, _ = convert_fixture(tmp_path, rows, "converted")
    first, second = ((near_duplicate_full_scan, near_duplicate_review) if first_full
                     else (near_duplicate_review, near_duplicate_full_scan))
    first(root)
    paths = [root / name for name in ("near_duplicate_report.json", "near_duplicate_review.jsonl")]
    before = [sha256_file(path) for path in paths]
    with pytest.raises(FileExistsError):
        second(root)
    assert [sha256_file(path) for path in paths] == before


def test_near_pair_publish_failure_and_concurrent_writers(tmp_path, monkeypatch):
    import os

    rows = {split: [{"text": f"Independent example in {split}."}] for split in ("train", "val", "test")}
    root, _ = convert_fixture(tmp_path, rows, "converted")
    original = os.link

    def link(src, dst):
        if Path(dst).name == "near_duplicate_report.json":
            raise OSError("synthetic commit failure")
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", link)
        with pytest.raises(OSError, match="synthetic commit failure"):
            near_duplicate_review(root)
    assert not list(root.glob("near_duplicate_*"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(scan, root) for scan in (near_duplicate_review, near_duplicate_full_scan)]
    successes = [future.result() for future in futures if future.exception() is None]
    assert len(successes) == 1
    assert sum(isinstance(future.exception(), FileExistsError) for future in futures) == 1
    assert successes[0]["review_candidates_sha256"] == sha256_file(root / "near_duplicate_review.jsonl")


@pytest.mark.parametrize("invalid, field", [({"split": None}, "split"), ({"reader": 11}, "reader"),
                                           ({"reader": {"text_filed": "body"}}, "reader.text_filed"),
                                           ({"text_field": "body"}, "text_field")])
def test_cli_clean_validates_source_field_paths(tmp_path, capsys, invalid, field):
    spec = source(tmp_path, "train", [{"text": "可用内容"}]) | invalid
    config_path = tmp_path / "clean.yaml"
    config_path.write_text(json.dumps({"sources": [spec]}, default=str))
    assert main(["clean", "--config", str(config_path), "--dry-run"]) == 1
    assert "sources[0]." + field in capsys.readouterr().err


@pytest.mark.parametrize("value", [date(2026, 1, 1), b"binary"])
def test_export_type_error_same_for_dry_run_and_publication(tmp_path, capsys, value):
    path = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist([{"text": "合格正文", "metadata": {"value": value}}]), path)
    options = {"sources": [{"source_id": "train", "split": "train", "path": str(path)}],
               "options": {"policy": "quarantine"}}
    config = tmp_path / "clean.json"
    config.write_text(json.dumps(options))
    output = tmp_path / "view"
    for flags in (["--dry-run"], ["--output-dir", str(output)]):
        assert main(["clean", "--config", str(config), *flags]) == 1
        error = capsys.readouterr().err
        assert f"train:1: $.metadata.value: unsupported export type {type(value).__name__}" in error
        assert not output.exists()


@pytest.mark.parametrize("extension", ["json", "jsonl", "parquet"])
def test_embedding_decisions_agree_between_numeric_formats(tmp_path, extension):
    rows = [{"text": text, "embedding": [0.25, 0.75], "embedding_model": "local",
             "metadata": {"labels": ["保留", "原文"]}} for text in ("正文一", "文档二")]
    path = tmp_path / f"train.{extension}"
    if extension == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), path)
    else:
        content = json.dumps(rows) if extension == "json" else "\n".join(map(json.dumps, rows))
        path.write_text(content, encoding="utf-8")
    report = audit_sources([{"source_id": "train", "path": path, "split": "train"}], output=tmp_path / "view",
                           options={"policy": "quarantine", "semantic_model": "local"})
    assert report["semantic"]["confirmed"] == 1
    accepted, = (tmp_path / "view").glob("*.accepted.jsonl")
    assert [json.loads(line) for line in accepted.read_text(encoding="utf-8").splitlines()] == rows


def test_txt_exported_text_also_participates_in_cross_split_checks(tmp_path):
    raw = tmp_path / "train.txt"
    raw.write_bytes("同一段正文\n".encode())
    val = source(tmp_path, "val", [{"text": "同一段正文\n"}], split="val")
    train = {"source_id": "train", "path": raw, "split": "train"}
    result = audit_sources([train, val], output=tmp_path / "view", options={"policy": "quarantine"})
    assert result["leakage"]["raw"] == 1
    assert (tmp_path / "view" / "0001.accepted.jsonl").read_bytes() == b""
    assert raw.read_bytes() == "同一段正文\n".encode()


def test_raw_training_identity_preserves_case_spacing_and_tail_with_workers(tmp_path):
    pairs = [["原样输出", "A"], ["原样输出", "a"], ["请复制", "12 3"], ["请复制", "123"],
             ["一问", "一答", "尾问甲"], ["一问", "一答", "尾问乙"]]
    held = ["留出提问", "留出回答"]
    rows = {"train": [{"text": t} for t in [*pairs, pairs[0], held]],
            "val": [{"text": held}], "test": [{"text": ["测试提问", "测试回答"]}]}
    outputs = []
    source_hashes = None
    for workers in (1, 2):
        root, manifest = convert_fixture(
            tmp_path, rows, f"converted{workers}", workers=workers, preserve_turns=True,
            record_type="dialogue_turns", duplicate_policy="drop", session_isolation=True, same_split_identity="raw",
        )
        verify_manifest(root, reject_cross_split=True, identity_exemptions=("source_document_id",))
        assert manifest["splits"]["train"]["rows"] == 6
        assert manifest["quality_report"]["exact_duplicates"]["by_match"]["raw_exact_duplicate"] == 1
        actual = [row for shard in manifest["splits"]["train"]["shards"] for row in pq.read_table(root / shard).to_pylist()]
        assert [row["turns"] for row in actual] == pairs
        outputs.append((actual, (root / "rejections.jsonl").read_bytes()))
        current = {str(path): sha256_file(path) for path in (tmp_path / "raw").rglob("*.jsonl")}
        if source_hashes is not None:
            assert current == source_hashes
        source_hashes = current
    assert outputs[0] == outputs[1]
