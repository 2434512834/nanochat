"""Fault injections for independent LCCC partition verification."""
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.parquet.quality import normalized_hash
from scripts.check_clean_dialogues import check, main


def _write(root, split, turns, *, part=0, category="zh_dialogue", **overrides):
    folder = root / "accepted" / split / category
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"part-{part:03}.parquet"
    text = "\n".join(turns)
    row = dict(text=text, turns=turns, normalized_sha256=normalized_hash(text),
               form="multi_turn" if len(turns) >= 4 else "single_turn",
               category=category, pairs=len(turns) // 2, sample_id=f"{split}-{part}")
    pq.write_table(pa.Table.from_pylist([row | overrides]), path)
    return path


@pytest.fixture
def corpus(tmp_path):
    _write(tmp_path, "test", ["测试", "答案"])
    _write(tmp_path, "val", ["ABC", "前文", "提问", "回答"])
    _write(tmp_path, "train", ["abc", "前文", "提问", "回答"])
    _write(tmp_path, "train", ["你好", "您好", "测试"], part=1)
    return tmp_path


def test_independent_scan_preserves_case_history_and_ignores_unanswered_prompt(corpus):
    serial = check(corpus)
    assert serial == check(corpus, workers=2)
    assert serial["status"] == "PASS"
    assert serial["splits"]["train"] == {"rows": 2, "shards": 2}


@pytest.mark.parametrize("field,bad", [
    ("sample_id", ""), ("pairs", 1), ("form", "single_turn"), ("category", "wrong"),
    ("normalized_sha256", "stale"), ("text", "changed"), ("turns", ["valid", " "]),
])
def test_independent_scan_detects_broken_record(corpus, field, bad):
    path = _write(corpus, "train", ["四", "五", "六", "七"])
    row = pq.read_table(path).to_pylist()[0]
    pq.write_table(pa.Table.from_pylist([row | {field: bad}]), path)
    report = check(corpus)
    assert report["status"] == "FAIL"
    assert report["errors"][f"train/{field}"] == 1


@pytest.mark.parametrize("value,reason", [
    ("\x00", "invalid_character"), ("\x85", "invalid_character"), ("\ufffd", "invalid_character"),
    ("<|assistant_end|>", "chat_marker"), ("<|system_start|>", "chat_marker"),
    ("<|python_start|>", "chat_marker"), ("<|output_end|>", "chat_marker"),
])
def test_scan_rejects_unsafe_text_even_with_correct_digest(corpus, value, reason):
    _write(corpus, "train", ["提个问题", "回复", f"尾句{value}内容"])
    report = check(corpus)
    assert report["status"] == "FAIL"
    assert report["errors"] == {f"train/{reason}": 1}


def test_scan_accepts_code_whitespace_and_ordinary_punctuation(corpus):
    _write(corpus, "train", ["举例，怎样判断？", "if a < b:\r\n\treturn a | b\n# <|custom|>"])
    assert check(corpus)["status"] == "PASS"


@pytest.mark.parametrize("field,bad", [
    ("reason", "contact_spam"), ("hits", ["prompt_vs_test"]), ("odd_tail", True),
    ("odd_tail", 0), ("language", "en"), ("topic", "code"), ("labels", ["zh", "multi_turn"]),
])
def test_scan_checks_published_classification_when_present(corpus, field, bad):
    path = _write(corpus, "train", ["提示\u200b词", "👩\u200d💻"], reason="", hits=[], odd_tail=False,
                  language="zh", topic="dialogue", labels=["zh", "single_turn"], category="zh_single_turn")
    assert check(corpus)["status"] == "PASS"
    row, = pq.read_table(path).to_pylist()
    pq.write_table(pa.Table.from_pylist([row | {field: bad}]), path)
    assert check(corpus)["errors"][f"train/{field}"] == 1


@pytest.mark.parametrize("turns", [
    ["\u200b", "回答"], ["问题", " \ufeff"], ["一问", "一答", "\u200c\u200d"],
])
def test_scan_rejects_invisible_turns(corpus, turns):
    _write(corpus, "train", turns)
    assert check(corpus)["errors"] == {"train/turns": 1}


def test_heldout_collisions_are_separated_by_kind_and_split(corpus):
    _write(corpus, "train", ["Ａ B C", "前文", "提 问", "回答", "尾句"])
    _write(corpus, "train", ["测", "试答案"], part=1)
    _write(corpus, "val", ["测\u3000试", "另一种回答"], part=1)
    report = check(corpus)
    assert report["errors"] == {"train/sft_vs_val": 1, "train/prompt_vs_val": 1,
                                "train/flat_vs_test": 1, "val/prompt_vs_test": 1}


def test_cli_fails_closed_without_echoing_text(corpus, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_clean_dialogues", str(corpus)])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
    path = _write(corpus, "train", ["测试", "私密内容"])
    assert main() == 1
    output = capsys.readouterr().out
    assert "私密内容" not in output
    assert json.loads(output)["errors"] == {"train/prompt_vs_test": 1}
    path.write_bytes(b"partial parquet")
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"


def test_empty_directory_and_unknown_partition_fail(tmp_path):
    assert check(tmp_path)["errors"]["train/empty_split"] == 1
    _write(tmp_path, "unknown", ["好", "行"])
    assert check(tmp_path)["errors"]["unexpected_path"] == 1
    with pytest.raises(ValueError):
        check(tmp_path, workers=0)
