"""Check split isolation against an exhaustive comparison of short transcripts."""

import json
import unicodedata
from collections import Counter, defaultdict
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import normalized_hash
from scripts.check_clean_dialogues import _scan, check
from scripts.clean_dialogues import _assess, _index, publish
from tasks.lccc import LCCC


def _shard(root, split, conversations):
    directory = root / split / "zh_dialogue"
    directory.mkdir(parents=True)
    path = directory / "part.parquet"
    rows = []
    for index, turns in enumerate(conversations):
        text = "\n".join(turns)
        rows.append({
            "sample_id": f"{split}-{index}", "turns": turns, "text": text,
            "pairs": len(turns) // 2, "normalized_sha256": normalized_hash(text),
            "form": "multi_turn" if len(turns) >= 4 else "single_turn", "category": directory.name,
        })
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=7)
    return path


def _assess_turns(turns, held):
    text = "\n".join(turns)
    matched = defaultdict(set)
    result = _assess(text, turns, "", normalized_hash(text), held, matched)
    return result, dict(matched)


@pytest.mark.parametrize("reference,candidate,hits", [
    (["电影几点？", "八点"], ["电影几点？", "九点"], {"prompt"}),
    (["咖啡", "好", "加糖吗"], ["咖啡", "好", "加奶吗"], {"sft", "prompt"}),
    (["咖啡", "好", "加糖吗"], ["加糖吗", "不用"], set()),
    (["先问", "好", "相同后问", "是"], ["另问", "好", "相同后问", "是"], set()),
    (["甲\n乙", "丙"], ["甲", "乙\n丙"], {"flat"}),
    (["编写函数", "def f():\n    return 1"], ["编写函数", "def f():\n  return 1"],
     {"flat", "turns", "sft", "prompt"}),
    (["变量A", "a"], ["变量a", "a"], set()),
    (["1+1", "2"], ["1-1", "0"], set()),
    (["你好?", "是"], ["你好!", "是"], set()),
    (["ＡＢＣ　１２", "答"], ["ABC 12", "答"], {"flat", "turns", "sft", "prompt"}),
    (["Cafe\u0301", "答"], ["Café", "答"], {"flat", "turns", "sft", "prompt"}),
    (["开发者👩\u200d💻", "答"], ["开发者👩💻", "答"], set()),
])
def test_split_collision_kind_and_checker_agree(tmp_path, reference, candidate, hits):
    test = _shard(tmp_path, "test", [reference])
    train = _shard(tmp_path, "train", [candidate])
    result, matched = _assess_turns(candidate, {"test": _index([test])})
    assert result["reason"] == ("heldout_overlap" if hits else "")
    assert result["hits"] == sorted(f"{kind}_vs_test" for kind in hits)
    assert matched == {f"{kind}_vs_test": {"test-0"} for kind in hits}
    saved = (set(), set(), set())
    assert _scan(test, {}, saved) == (1, {})
    assert _scan(train, {"test": saved}) == (1, {f"{kind}_vs_test": 1 for kind in hits - {"turns"}})


def _reference_keys(turns):
    # Slow oracle: explicitly compare every prefix that ends before a real reply.
    turns = tuple("".join(c for c in unicodedata.normalize("NFKC", t) if not c.isspace()) for t in turns)
    pairs = turns[:2 * (len(turns) // 2)]
    return {"flat": {"".join(turns)}, "turns": {turns}, "sft": {pairs},
            "prompt": {pairs[:i] for i in range(1, len(pairs), 2)}}


def test_generated_dialogues_match_exhaustive_prefixes_and_heldout_ids(tmp_path):
    rng = Random(20261225)
    words = ["你好", "你 好", "好", "ABC", "ＡＢＣ", "问题", "回答", "行\n尾", "吗?", "吗!"]
    references, cleaner, scanner = {}, {}, {}
    for split in ("test", "val"):
        rows = [rng.choices(words, k=rng.randint(2, 17)) for _ in range(40)]
        rows += [rows[0], rows[1] + ["尾问", "尾答"]]
        path = _shard(tmp_path, split, rows)
        references[split] = [_reference_keys(t) for t in rows]
        cleaner[split] = _index([path])
        scanner[split] = (set(), set(), set())
        assert _scan(path, {}, scanner[split]) == (len(rows), {})

    candidates = rows + [rng.choices(words + ["新问题"], k=rng.randint(2, 19)) for _ in range(150)]
    errors = Counter()
    for turns in candidates:
        keys = _reference_keys(turns)
        expected = defaultdict(set)
        for split, refs in references.items():
            for index, ref in enumerate(refs):
                for kind in keys:
                    if keys[kind] & ref[kind]:
                        expected[f"{kind}_vs_{split}"].add(f"{split}-{index}")
        result, matched = _assess_turns(turns, cleaner)
        assert matched == expected
        assert result["hits"] == sorted(expected)
        assert result["reason"] == ("heldout_overlap" if expected else "")
        errors.update(key for key in expected if not key.startswith("turns_"))
    assert _scan(_shard(tmp_path, "train", candidates), scanner) == (len(candidates), errors)


def test_long_history_has_bounded_prompt_index(tmp_path):
    turns = [f"第{i}句" for i in range(2048)]
    path = _shard(tmp_path, "test", [turns])
    index = _index([path])
    saved = (set(), set(), set())
    assert _scan(path, {}, saved) == (1, {})
    assert len(index["prompt"]) == len(saved[2]) == 1
    result, matched = _assess_turns(turns[:-1] + ["不同答复"], {"test": index})
    assert result["hits"] == ["prompt_vs_test"]
    assert matched == {"prompt_vs_test": {"test-0"}}


@pytest.mark.parametrize("turns,reason", [
    (["怎么联系？", "加微\u200b信：abc123"], "contact_spam"),
    (["咨询方式", "加群：１２３\ufeff４５６"], "contact_spam"),
    (["请留下微信号：______", "暂时不填"], ""),
    (["把下面的词翻译为英文：加群", "join_a_group"], ""),
    (["展示连接符", "👩\u200d💻 和 می\u200cروم"], ""),
])
def test_training_contact_rule_keeps_boundaries_and_form_placeholders(turns, reason):
    empty = {key: {} for key in ("flat", "turns", "sft", "prompt")}
    train, _ = _assess_turns(turns, {"val": empty, "test": empty})
    heldout, _ = _assess_turns(turns, {})
    assert train["reason"] == reason
    assert heldout["reason"] == ""


def test_classified_text_and_rejection_reasons_after_publication(tmp_path):
    # Keep control examples adjacent to the cases that should be quarantined.
    train = [
        (["填空练习", "微信号：______"], ""),
        (["咨询方式", "加群：１２３\ufeff４５６"], "contact_spam"),
        (["群号有几位？", "加群：１２３\u200b４５"], ""),
        (["联系方式", "加微\u200b信：__ab12"], "contact_spam"),
        (["告诉我怎么写", "if x:\n    y()", "未答尾问"], ""),
        (["告诉我怎么写", "if x:\n  y()", "未答尾问"], ""),
        (["标题", "可以"], "heldout_overlap"),
        (["还有空位吗？", "明天还有。"], ""),
    ]
    rows = {
        "train": [turns for turns, _ in train],
        "val": [["标 题", "请填写"], ["报名方式", "加群：１２３\ufeff４５６"]],
        "test": [["什么时候开放？", "下午。", "还有空位吗？"]],
    }
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {split: f"{split}.jsonl" for split in rows}
    for split, conversations in rows.items():
        (raw / files[split]).write_text("\n".join(map(json.dumps, conversations)), encoding="utf-8")
    cfg = {"datasets": [{"name": "chat", "path": "raw", "record_type": "dialogue_turns",
                         "split_files": files, "rows_per_shard": 2}]}
    convert_datasets(cfg, tmp_path, tmp_path / "out", preserve_turns=True)
    view = tmp_path / "view"
    catalog = publish(tmp_path / "out/chat", view)
    assert check(view)["status"] == "PASS"
    assert catalog["splits"]["train"]["quarantine"] == {"contact_spam": 2, "heldout_overlap": 1}
    expected = {(s, i): turns for s, group in rows.items() for i, turns in enumerate(group, 1)}
    for path in view.rglob("*.parquet"):
        area, split, *_ = path.relative_to(view).parts
        for row in pq.read_table(path).to_pylist():
            pos = row["source_position"]
            turns = expected.pop((split, pos))
            reason = train[pos - 1][1] if split == "train" else ""
            assert row["turns"] == turns and row["text"] == "\n".join(turns)
            assert row["reason"] == reason
            assert area == ("quarantine" if reason else "accepted")
            print(split, pos, reason or "kept", *row["hits"], repr(row["text"]))
    assert not expected
    loader = LCCC(view / "accepted", "train")
    actual = [tuple(m["content"] for m in item["messages"]) for item in loader]
    assert sorted(actual) == sorted(tuple(t[:2]) for t, reason in train if not reason)
