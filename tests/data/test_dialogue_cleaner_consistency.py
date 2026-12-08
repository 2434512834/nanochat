import json

import pytest

from data.base import prepare_base_dialogue, profile_base_dialogue
from data.base.dialogue_cleaner import DialogueCleaner
from data.base.prepare_base_dialogue import prepare
from data.sft import prepare_dialogue_sft


def dialogue(prompt, answer="可以，先看说明。", followup="下一步呢？"):
    return {"messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": followup},
        {"role": "assistant", "content": answer},
    ]}


def write_records(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


@pytest.mark.parametrize("module", [prepare_base_dialogue, prepare_dialogue_sft])
def test_dialogue_publication_refuses_directory_created_during_finalization(tmp_path, monkeypatch, module):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_records(train, [dialogue("训练问题")])
    write_records(val, [dialogue("验证问题")])
    output = tmp_path / "published"
    write_json = module.atomic_write_json

    def create_destination(path, data, **kwargs):
        result = write_json(path, data, **kwargs)
        if not output.exists():
            output.mkdir()
        return result

    monkeypatch.setattr(module, "atomic_write_json", create_destination)
    with pytest.raises(FileExistsError):
        module.prepare([train], output, source_format="auto", val_inputs=[val])
    assert output.is_dir() and not list(output.iterdir())


def test_sft_reports_non_string_truncation_as_invalid_row(tmp_path):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    bad = {**dialogue("错误选项"), "sft_options": {"truncation": []}}
    write_records(train, [bad, dialogue("训练问题")])
    write_records(val, [dialogue("验证问题")])
    report = prepare_dialogue_sft.prepare([train], tmp_path / "published", val_inputs=[val])
    assert report["counts"]["invalid_conversation"] == 1
    assert report["counts"]["train"] == 1


def simulate(train, val, output, policy=None):
    args = ["--split-input", f"val={val}", "--split-input", f"train={train}",
            "--output-dir", str(output), "--simulate-cleaning", "--long-message", "64"]
    if policy is not None:
        args.extend(["--simulation-policy", str(policy)])
    profile_base_dialogue.main(args)
    assert not (output / "train.jsonl").exists()
    assert not (output / "val.jsonl").exists()
    return json.loads((output / "profile.json").read_bytes())["cleaning_simulation"]


@pytest.mark.parametrize("simulation_first", [True, False])
def test_formal_and_simulation_share_ordered_results(tmp_path, monkeypatch, simulation_first):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    policy = tmp_path / "policy.json"
    policy.write_text('{"language_policy":"zh_only"}', encoding="utf-8")
    normal = dialogue("如何 检查？")
    incomplete = {"messages": normal["messages"][:-1]}
    bad_role = {"messages": [{"role": "tool", "content": "角色错误"}, *normal["messages"][1:]]}
    consecutive = dialogue("怎样合并消息？")
    consecutive["messages"].insert(2, {"role": "assistant", "content": "再读一条。"})
    ordered = dialogue("繁體中文", answer="邮箱 sample.reader@example.com")
    rows = [
        normal, incomplete, bad_role, dialogue(""), dialogue("无效\ufffd"),
        dialogue("样例 " + "AKIA" + "0" * 16), dialogue("邮箱 sample.reader@example.com"),
        dialogue("繁體中文"), dialogue("测试繁體中文"), dialogue("汉字かな"), dialogue("안녕하세요"),
        normal, dialogue("如何  检查？"), dialogue("重复问题？", followup="重复问题？"),
        dialogue("连续字符" + "哈" * 20), dialogue("较长文本" + "示例" * 40),
        consecutive, ordered, dialogue("汉字와语文"), dialogue("原样复述", answer="原样复述"),
    ]
    write_records(train, rows)
    write_records(val, [dialogue("验证集的问题？")])
    captured = {False: [], True: []}
    original = DialogueCleaner.clean_messages

    def capture(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        captured[self.observe].append(result)
        return result

    monkeypatch.setattr(DialogueCleaner, "clean_messages", capture)

    def formal():
        return prepare([train], tmp_path / "formal", source_format="auto", val_inputs=[val],
                       language_policy="zh_only", review_message_chars=64)["counts"]

    if simulation_first:
        simulation = simulate(train, val, tmp_path / "simulation", policy)
        counts = formal()
    else:
        counts = formal()
        simulation = simulate(train, val, tmp_path / "simulation", policy)

    retained = counts["train"] + counts["val"]
    assert simulation["counts"] == {"input": counts["input"], "retained": retained,
                                    "rejected": counts["input"] - retained}
    first = {reason: row["records"] for reason, row in simulation["first_rejection"].items()}
    assert first == {reason: count for reason, count in counts.items()
                     if reason not in {"input", "train", "val", "review"}}
    assert first["duplicate"] == first["normalized_duplicate"] == 1
    assert first["high_risk_text"] == first["personal_information"] == 1
    assert captured[True][17].reason == "traditional_or_mixed_chinese"
    assert "personal_information" in captured[True][17].observed_rules

    fields = ("accepted", "reason", "messages", "rendered_text", "dialogue_id", "normalized_id",
              "group_prompt", "turns", "after_script", "max_message_chars", "review_flags")
    for actual, simulated in zip(captured[False], captured[True], strict=True):
        assert tuple(getattr(actual, field) for field in fields) == tuple(
            getattr(simulated, field) for field in fields
        )
    flags = {flag for result in captured[True] for flag in result.review_flags}
    assert flags == {"repeated_turn", "echoed_question", "repeated_characters", "contains_hangul", "long_message"}
    assert captured[True][16].turns == 2
    assert captured[True][16].rendered_text.count("助手：\n") == 3


@pytest.mark.parametrize(("validation_prompt", "error", "duplicate_reason"), [
    ("同 一个问题？", "duplicate dialogue across train and validation", "duplicate"),
    ("同  一个问题？", "duplicate dialogue across train and validation", "normalized_duplicate"),
    ("同 一个问题！", "BASE dialogue split leakage", None),
])
def test_simulation_reports_the_conflict_that_blocks_formal_publication(
    tmp_path, validation_prompt, error, duplicate_reason,
):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_records(train, [dialogue("同 一个问题？")])
    write_records(val, [dialogue(validation_prompt)])
    output = tmp_path / "formal"
    error_type = ValueError if duplicate_reason else RuntimeError
    with pytest.raises(error_type, match=error):
        prepare([train], output, source_format="auto", val_inputs=[val])
    assert not output.exists()

    simulation = simulate(train, val, tmp_path / "simulation")
    leakage = simulation["split_leakage"]
    if duplicate_reason:
        assert leakage["duplicate_conflicts"] == 1
        sample, = simulation["first_rejection_examples"]["cross_split_duplicate"]
        assert sample["file"] == str(val)
        assert sample["duplicate_reason"] == duplicate_reason
        assert sample["representative_dialogue_id"].startswith("sha256:")
    else:
        assert leakage["cross_split_matches"]["group_id"] == 1
