"""Regression checks for the isolated LCCC classification and quarantine view."""
import json

import pyarrow.parquet as pq
import pytest

from data.corpus_tags import classify
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import normalized_hash, verify_manifest
from nanochat.tokenizer import SPECIAL_TOKEN_IDS_V1
from scripts.check_clean_dialogues import check
from scripts.clean_dialogues import _assess, publish
from scripts.pretraining_audit import reconcile
from tasks.lccc import LCCC


@pytest.mark.parametrize("parts,domain,language,topic", [
    (["明天见", "再见"], "", "zh", "general"),
    (["编写一个函数", "def f(x):\n    return x + 1"], "", "mixed", "code"),
    (["Python 中空字典怎么写？", "{}"], "", "zh", "code"),
    (["３ ＋ ４ ＝ ？", "七"], "", "zh", "math"),
    (["求 解 方 程 x + 2 = 5", "x = 3"], "", "zh", "math"),
    (["9×8 等于几？", "72"], "", "zh", "math"),
    (["Please translate into Chinese", "谢谢"], "", "mixed", "translation"),
    (["Are you there?", "Sure."], "", "en", "general"),
    (["我读数学系，今天上课了吗", "下午3点，教室204"], "", "zh", "general"),
    (["我喜欢代码和诗歌", "好巧我也是"], "", "zh", "general"),
    (["预测质量", "42"], "science", "zh", "science"),
    (["12+3", "15"], "mathematics", "other", "math"),
    (["在哪上班", "在软件公司做 Java 程序员"], "", "zh", "general"),
    (["考 Java 编程么", "不是"], "", "zh", "general"),
    (["Python 表达式 len([1, 2]) 的值是多少", "2"], "", "mixed", "code"),
])
def test_dimensions(parts, domain, language, topic):
    tags = classify(parts, domain=domain, pairs=1)
    assert (tags["language"], tags["topic"], tags["form"]) == (language, topic, "single_turn")
    assert topic in tags["labels"] and language in tags["labels"]


def test_overlapping_topics_do_not_duplicate_a_row():
    tags = classify(["计算3+4等于几", "print(3+4)", "结果是什么", "7"], domain="code", pairs=2)
    assert tags["form"] == "multi_turn" and tags["category"] == "code"
    assert {"math", "code", "zh"} <= set(tags["labels"])


def test_chat_with_a_formula_is_not_published_as_a_specialist():
    turns = ["今天聊什么", "1+1=2", "没错"]
    text = "\n".join(turns)
    row = _assess(text, turns, "general", normalized_hash(text), {}, {})
    assert row["category"] == "zh_single_turn" and row["odd_tail"]
    assert row["topic"] == "dialogue" and "candidate_math" in row["labels"]


def test_dialogue_boundaries_case_and_indentation_survive_dedup():
    def key(parts):
        return _assess("\n".join(parts), parts, "general", normalized_hash("\n".join(parts)), {}, {})["dedup"]
    assert key(["甲\n乙", "丙"]) != key(["甲", "乙\n丙"])
    assert key(["A", "B"]) != key(["a", "B"])
    assert key(["代码", "def f():\n    return 3"]) != key(["代码", "def f():\n  return 3"])
    assert key(["中 文", "谢谢"]) == key(["中文", "谢谢"])
    assert key(["甲", "乙", "丙"]) != key(["甲", "乙", "丁"])


@pytest.mark.parametrize("parts,reason", [
    (["问题"], "no_complete_pair"),
    (["x", " "], "empty_message"),
    (["x", "y", None], "invalid_tail"),
    (["\u200b", "回答"], "empty_message"),
    (["问题", "\ufeff"], "empty_message"),
    (["问题", "回答", "第二问", "\u200c\t\u200d"], "empty_message"),
    (["问题", "回答", "\u200b \ufeff"], "invalid_tail"),
    (["问题", "<|assistant_end|>"], "chat_marker"),
    (["问题", "答\ufffd"], "invalid_character"),
    (["问题", "答\x00"], "invalid_character"),
])
def test_invalid_rows_are_isolated(parts, reason):
    text = "\n".join(p for p in parts if p is not None)
    assert _assess(text, parts, "", normalized_hash(text), {}, {})["reason"] == reason


@pytest.mark.parametrize("turns,reason", [
    (["把下面的词翻译为英文：加群", "join_a_group"], ""),
    (["请联系微信：ａｂｃ１２３４５６", "广告"], "contact_spam"),
    (["你好", "加 ＱＱ ：１２３ ４５６"], "contact_spam"),
    (["你好", "微信群号只有五位，加群:12345"], ""),
    (["表情\u200b符号", "👩\u200d💻"], ""),
])
def test_training_filters_respect_turn_boundaries_and_visible_text(turns, reason):
    held = {split: {"flat": {}, "turns": {}, "sft": {}, "prompt": {}} for split in ("test", "val")}
    text = "\n".join(turns)
    assert _assess(text, turns, "", normalized_hash(text), held, {})["reason"] == reason
    # Contact heuristics must not select easier validation examples.
    assert _assess(text, turns, "", normalized_hash(text), {}, {})["reason"] == ""


@pytest.mark.parametrize("marker", [*SPECIAL_TOKEN_IDS_V1, "<|system_start|>", "<|system_end|>"])
def test_reserved_markers_inside_replies_are_isolated(marker):
    parts = ["问题", f"答复{marker}结尾"]
    text = "\n".join(parts)
    assert _assess(text, parts, "", normalized_hash(text), {}, {})["reason"] == "chat_marker"


def corpus(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    dialogues = {
        "train": [["新 问 题", "新答案", "未回答"], ["新问题", "新答案", "未回答"],
                  ["同一问题", "答案一"], ["同一问题", "答案二"],
                  ["问一", "答一", "问二", "答二"], ["测 试", "准确"], ["验 证", "另一个回答"],
                  ["问题A", "答案"], ["问题a", "答案"], ["!!!", "..."], ["请联系微信:abc123456", "广告"]],
        "val": [["验证", "标准答案"], ["测试", "等价问题不等价回答"]],
        "test": [["测试", "准确"]],
    }
    files = {s: s + ".json" for s in dialogues}
    for split, rows in dialogues.items():
        (raw / files[split]).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    cfg = dict(datasets=[dict(name="lccc", path="raw", record_type="dialogue_turns", rows_per_shard=4,
                              row_group_size=2, split_files=files)])
    convert_datasets(cfg, tmp_path, tmp_path / "input", preserve_turns=True)
    return tmp_path / "input/lccc"


def _check_published_rows(raw, out):
    rejected = {
        ("train", 2): "duplicate_dialogue",
        ("train", 6): "heldout_overlap",
        ("train", 7): "heldout_overlap",
        ("train", 10): "symbols_only",
        ("train", 11): "contact_spam",
        ("val", 2): "heldout_overlap",
    }
    expected = {
        (path.stem, position): turns
        for path in raw.glob("*.json")
        for position, turns in enumerate(json.loads(path.read_bytes()), 1)
    }
    for path in out.rglob("*.parquet"):
        partition, split, *_ = path.relative_to(out).parts
        for row in pq.read_table(path).to_pylist():
            key = split, row["source_position"]
            turns = expected.pop(key)
            assert row["source_file"] == f"{split}.json"
            assert row["turns"] == turns
            assert row["text"] == "\n".join(turns)
            assert row["reason"] == rejected.get(key, "")
            assert partition == ("quarantine" if key in rejected else "accepted")
    assert not expected


def test_full_pipeline_conservation_and_real_loader(tmp_path):
    source = corpus(tmp_path)
    out = tmp_path / "result"
    stats = publish(source, out, 2)
    summary = stats["splits"]["train"]
    assert summary["quarantine"] == dict(duplicate_dialogue=1, heldout_overlap=2, symbols_only=1, contact_spam=1)
    assert summary["kept"] == 6 and summary["form"] == {"single_turn": 5, "multi_turn": 1}
    assert summary["odd_tail"][True] == 1
    assert stats["splits"]["val"]["isolated"] == 1
    _check_published_rows(tmp_path / "raw", out)
    assert check(out)["status"] == "PASS"
    assert verify_manifest(out / "accepted", reject_cross_split=True, require_split_identities=False)["status"] == "ok"
    report = json.loads((out / "accepted/manifest.json").read_text())
    assert reconcile(report) == dict(raw=14, filtered=6, duplicates_dropped=0, accepted=8)
    loader = LCCC(out / "accepted", "train")
    assert len(loader) == 6
    items = [loader[i]["messages"] for i in range(len(loader))]
    assert sorted(len(x) for x in items) == [2, 2, 2, 2, 2, 4]
    assert len([x for x in items if x[0]["content"] == "同一问题"]) == 2
    assert any(x[0]["content"] == "新 问 题" for x in items)
    assert verify_manifest(source)["status"] == "ok"
    rerun = publish(source, tmp_path / "again")
    assert rerun["files"] == stats["files"]
    with pytest.raises(FileExistsError):
        publish(source, out)
    with pytest.raises(ValueError):
        publish(source, source / "unsafe")


def test_source_mutation_never_publishes_a_view(tmp_path):
    source = corpus(tmp_path)
    path = next((source / "train").glob("*.parquet"))
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(ValueError, match="integrity"):
        publish(source, tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_check_detects_unlisted_well_formed_shard(tmp_path):
    out = tmp_path / "result"
    publish(corpus(tmp_path), out)
    path = next((out / "accepted/train").rglob("*.parquet"))
    path.with_name("unlisted.parquet").write_bytes(path.read_bytes())
    assert check(out)["errors"]["manifest"] == 1
