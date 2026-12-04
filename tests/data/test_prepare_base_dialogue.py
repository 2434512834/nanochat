import json

from opencc import OpenCC
import pytest

from data.base.prepare_base_dialogue import clean_dialogue, prepare


def dialogue(prompt):
    return {"messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "这是 Python 的列表。"},
        {"role": "assistant", "content": "可以用 append 添加元素。"},
        {"role": "user", "content": "能举例吗？"},
        {"role": "assistant", "content": "例如 list.append(1)。"},
    ]}


def test_dialogue_preserves_split_messages_and_flags_long_messages():
    text, group, turns, longest, flags = clean_dialogue(
        dialogue("什么是 list？"), "auto", simplified=OpenCC("t2s.json"),
        review_message_chars=10,
    )
    assert turns == 2
    assert text.count("助手：\n") == 3
    assert group == "什么是 list"
    assert longest > 10
    assert flags == ["long_message"]


@pytest.mark.parametrize(("prompt", "reason"), [
    ("什麼是 list？", "traditional_or_mixed_chinese"),
    ("介绍ひらがな。", "japanese_kana"),
    ("介绍\ufffd。", "invalid_text"),
])
def test_dialogue_rejects_invalid_language(prompt, reason):
    with pytest.raises(ValueError, match=reason):
        clean_dialogue(dialogue(prompt), "auto", simplified=OpenCC("t2s.json"))


def test_split_groups_punctuation_variants_and_exports_review(tmp_path):
    source = tmp_path / "dialogues.jsonl"
    rows = [dialogue(prompt) for prompt in ("什么是 list？", "什么是 list!", "怎么用？")]
    source.write_text("\n".join(json.dumps(row) for row in [*rows, rows[0]]), encoding="utf-8")
    output = tmp_path / "clean"
    report = prepare(
        [source], output, source_format="auto", val_ratio=0.5, seed=42,
        review_message_chars=10,
    )
    assert report["counts"]["duplicate"] == 1
    review = [
        json.loads(line)
        for line in (output / "review.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(review) == 3
    variants = [row for row in review if "什么是 list" in row["text"]]
    assert len(variants) == 2
    assert len({row["split"] for row in variants}) == 1
