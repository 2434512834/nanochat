import json

from opencc import OpenCC
import pytest

from data.base.prepare_base_dialogue import clean_dialogue, main, prepare
from data.base.dialogue_profile import DialogueProfile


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


def test_base_turn_mode_filters_exports_and_reports_distribution(tmp_path):
    train, val = (tmp_path / name for name in ("train.jsonl", "val.jsonl"))
    for path, prefix in ((train, "训练"), (val, "验证")):
        single = dialogue(f"{prefix}单轮问答")
        single["messages"] = single["messages"][:3]
        rows = [single, dialogue(f"{prefix}多轮问答")]
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text('{"turn_mode":"single_turn"}', encoding="utf-8")
    for mode, expected, override in (("single_turn", 1, []), ("multi_turn", 2, ["--turn-mode", "multi_turn"])):
        out = tmp_path / mode
        main(["--train-input", str(train), "--val-input", str(val), "--output-dir", str(out),
              "--config", str(config), *override])
        report = json.loads((out / "cleaning_report.json").read_text(encoding="utf-8"))
        assert report["turn_mode"] == mode
        assert report["counts"]["turn_mode_mismatch"] == 2
        assert report["retained_turn_distribution"] == {"train": {str(expected): 1}, "val": {str(expected): 1}}
        for name in ("train", "val"):
            assert json.loads((out / f"{name}.jsonl").read_text(encoding="utf-8"))["turns"] == expected


def test_base_turn_mode_cannot_hide_cross_split_first_prompt_overlap(tmp_path):
    train, val = (tmp_path / name for name in ("train.jsonl", "val.jsonl"))
    rows = [dialogue("共享问题"), dialogue("验证独立问题")]
    single = dialogue("共享问题")
    single["messages"] = single["messages"][:3]
    train.write_text("\n".join(map(json.dumps, [single, dialogue("训练独立问题")])), encoding="utf-8")
    val.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="split leakage"):
        prepare([train], out, source_format="auto", val_inputs=[val], turn_mode="multi_turn")
    assert not out.exists()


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
    source.write_text("\n".join(json.dumps(row) for row in [*rows[:2], rows[0]]), encoding="utf-8")
    val = tmp_path / "validation.jsonl"
    output = tmp_path / "clean"
    val.write_text(json.dumps(rows[2]), encoding="utf-8")
    report = prepare(
        [source], output, source_format="auto", val_inputs=[val], seed=42,
        review_message_chars=10,
    )
    assert report["counts"]["duplicate"] == 1
    review = [
        json.loads(line)
        for line in (output / "review.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(review) == 3
    assert all("text" not in row for row in review)
    variants = [row for row in review if row["split"] == "train"]
    assert len(variants) == 2
    assert len({row["split"] for row in variants}) == 1


def test_privacy_and_normalized_duplicates_are_audited(tmp_path):
    source = tmp_path / "dialogues.jsonl"
    email = "sample.reader@example.com"
    rows = [dialogue(prompt) for prompt in ("测试 list", "测试  list", f"邮箱是 {email}")]
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    val = tmp_path / "validation.jsonl"
    output = tmp_path / "clean"
    val.write_text(json.dumps(dialogue("怎么核对记录？")), encoding="utf-8")
    report = prepare([source], output, source_format="auto", val_inputs=[val], seed=42)
    assert report["counts"]["personal_information"] == 1
    assert report["counts"]["normalized_duplicate"] == 1
    rejected = (output / "rejected.jsonl").read_text(encoding="utf-8")
    assert email not in rejected
    assert email not in (output / "train.jsonl").read_text(encoding="utf-8")
    duplicate = next(row for row in map(json.loads, rejected.splitlines())
                     if row["reason"] == "normalized_duplicate")
    assert duplicate["representative_dialogue_id"]
    leak_report = json.loads((output / "split_leakage_report.json").read_text(encoding="utf-8"))
    assert set(leak_report["cross_split_matches"].values()) == {0}


def test_profile_reports_language_evidence_without_estimated_tokens():
    profile = DialogueProfile()
    profile.add(dialogue("測試 list")["messages"])
    report = profile.report()
    assert report["counts"]["messages"] == 5
    assert report["language_messages"]["traditional_evidence"] == 1
    assert report["dialogue_tokens"] is None


def test_traditional_literal_inside_markdown_code_is_preserved():
    text, *_ = clean_dialogue(
        dialogue("请解释 `print('臺灣')`。"), "auto", simplified=OpenCC("t2s.json"),
    )
    assert "`print('臺灣')`" in text


@pytest.mark.parametrize("module_name", [
    "data.base.prepare_base_dialogue",
    "data.sft.prepare_dialogue_sft",
])
@pytest.mark.parametrize("extra_args, expected_error", [
    ([], "--val-input"),
    (["--val-input", "val.jsonl", "--input", "old.jsonl"], "unrecognized arguments: --input"),
])
def test_dialogue_preparation_requires_explicit_split_flags(
    module_name, extra_args, expected_error, tmp_path, capsys,
):
    from importlib import import_module

    out = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        import_module(module_name).main([
            "--train-input", str(tmp_path / "train.jsonl"), "--output-dir", str(out),
            *extra_args,
        ])
    assert error.value.code == 2
    assert expected_error in capsys.readouterr().err
    assert not out.exists()
