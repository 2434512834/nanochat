import json
import hashlib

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


@pytest.mark.parametrize(("prompt", "reason"), [
    ("什麼是 list？", "traditional_or_mixed_chinese"),
    ("介绍ひらがな。", "japanese_kana"),
    ("介绍\ufffd。", "invalid_text"),
])
def test_dialogue_rejects_invalid_language(prompt, reason):
    with pytest.raises(ValueError, match=reason):
        clean_dialogue(dialogue(prompt), "auto", simplified=OpenCC("t2s.json"), language_policy="zh_only")


@pytest.mark.parametrize("messages", [
    ["What is Python?", "A language.", "Can it sort data?", "Yes, use sorted."],
    ["請問如何排序？", "使用排序函式。", "可以降冪嗎？", "可以指定反向排序。"],
    ["これは何ですか？", "これは辞書です。", "使えますか？", "はい、使えます。"],
    ["무엇인가요?", "사전입니다.", "쓸 수 있나요?", "네, 쓸 수 있어요."],
    ["Comment trier ?", "Utilisez une fonction.", "Et en sens inverse ?", "Inversez le résultat."],
])
def test_multilingual_sharegpt_defaults_to_preserving_text(messages):
    raw = {"conversations": [{"from": role, "value": message}
                             for role, message in zip(("human", "gpt", "human", "model"), messages)]}
    text, _, turns, _, _ = clean_dialogue(raw, "auto", simplified=OpenCC("t2s.json"))
    assert turns == 2
    assert all(message in text for message in messages)
    raw["conversations"][-1]["from"] = "tool"
    with pytest.raises(ValueError, match="invalid_source_format"):
        clean_dialogue(raw, "auto", simplified=OpenCC("t2s.json"))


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
def test_dialogue_preparation_requires_validation_path(module_name, tmp_path, capsys):
    from importlib import import_module

    out = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        import_module(module_name).main([
            "--train-input", str(tmp_path / "train.jsonl"), "--output-dir", str(out),
        ])
    assert error.value.code == 2
    assert "--val-input" in capsys.readouterr().err
    assert not out.exists()


def test_default_configured_and_explicit_outputs_keep_original_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    train = tmp_path / "raw-train.jsonl"
    val = tmp_path / "raw-val.jsonl"
    train.write_text(json.dumps(dialogue("什么是列表？")), encoding="utf-8")
    val.write_text(json.dumps(dialogue("怎么排序？")), encoding="utf-8")
    inputs = [train, val]
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs]
    args = ["--train-input", str(train), "--val-input", str(val)]

    main(args)
    main(args)
    root = tmp_path / "artifacts" / "base_dialogue" / "cleaned"
    runs = sorted(root.iterdir())
    assert len(runs) == 2
    for output in runs:
        assert (output / "train.jsonl").is_file()
        assert (output / "val.jsonl").is_file()
        report = json.loads((output / "cleaning_report.json").read_bytes())
        assert report["output_dir"] == str(output)
        assert report["input_sha256"] == [f"sha256:{digest}" for digest in before]
    assert str(runs[0]) in capsys.readouterr().err

    config = tmp_path / "clean.json"
    config.write_text(json.dumps({"output_root": "configured", "seed": 11}), encoding="utf-8")
    main([*args, "--config", str(config)])
    assert len(list((tmp_path / "configured").glob("*/train.jsonl"))) == 1

    config.write_text(json.dumps({"output_dir": "configured-run"}), encoding="utf-8")
    main([*args, "--config", str(config)])
    assert (tmp_path / "configured-run" / "train.jsonl").is_file()
    main([*args, "--config", str(config), "--output-dir", "explicit-run"])
    with pytest.raises(FileExistsError):
        main([*args, "--output-dir", "explicit-run"])
    with pytest.raises(FileExistsError):
        main([*args, "--output-dir", str(train)])
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs] == before
