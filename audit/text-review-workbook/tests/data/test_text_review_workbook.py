"""Replay the six workbook sample sheets under their original row identifiers."""

import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from opencc import OpenCC

from data.base import profile_base_dialogue
from data.base.corpus_language_audit import classifier
from data.base.dialogue_profile_corpus import marketing_message_risks, web_review_signals
from data.base.dialogue_profile_signals import Signals
from data.base.dialogue_profile_simulation import assess, load_policy
from data.base.prepare_base_dialogue import clean_dialogue, prepare
from nanochat.data_quality.data_safety import scan_text_safety
from tests.data.test_audit_rule_gap_samples import run_batch_rule_samples


FIXTURE = Path(__file__).parent / "fixtures" / "text_review_workbook.jsonl"
CASES = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
EXPECTED_COUNTS = {"classification": 82, "message": 77, "dialogue": 28, "retest": 30, "rule": 30, "batch": 10}
MARKETING = {"应提示疑似营销": "suspicious", "疑似营销": "suspicious", "待营销复核": "review",
             "应进入营销复核": "review", "正常对照": "clean"}
MESSAGE_FLAGS = {
    "附件占位": "attachment_placeholder", "网页错误页": "web_error", "标点不闭合": "unbalanced_punctuation",
    "占位文字": "placeholder", "地址线索": "address_text_signal", "网页样式残片": "web_script_markup",
    "来源与版权模板": "attribution_boilerplate", "键盘噪声": "keyboard_sequence",
    "乱码提示": "mojibake_hint", "转义残留": "literal_escape", "零宽空格": "zero_width_space",
    "私用区字符": "private_use", "疑似截断": "incomplete_ending_hint",
    "IP 地址线索": "ip_address_text_signal", "正文含角色标记": "role_marker_in_body",
}
ROLE_PREFIX = re.compile(r"^(用户|助手|系统)[:：](.*)$")
ROLES = {"用户": "user", "助手": "assistant", "系统": "system"}
OBSERVE = {"待定", "待人工"}
MODULES = {
    "classification": "corpus_language_audit",
    "message": "dialogue_profile_signals + prepare_base_dialogue",
    "dialogue": "profile_base_dialogue + prepare_base_dialogue",
    "retest": "dialogue_profile_corpus + dialogue_profile_simulation + prepare_base_dialogue",
    "batch": "profile_base_dialogue + corpus_language_audit",
}
RULE_MODULES = {"flags": "dialogue_profile_signals", "class": "corpus_language_audit", "safety": "data_safety"}
FIRST_REJECTION_OVERRIDES = {"D013": "traditional_or_mixed_chinese"}


def test_workbook_inventory():
    assert Counter(row["suite"] for row in CASES) == EXPECTED_COUNTS
    assert len({(row["sheet"], row["id"]) for row in CASES}) == len(CASES)
    assert len({(row["sheet"], row["row"]) for row in CASES}) == len(CASES)
    assert sum(row["status"] in OBSERVE for row in CASES) == 31


@pytest.fixture(scope="module")
def detectors():
    return Signals(None, None, 4096, 16384), classifier(), OpenCC("t2s.json")


def dialogue_lines(text):
    messages = []
    fenced = False
    for line in text.split("\n"):
        marker = None if fenced else ROLE_PREFIX.fullmatch(line)
        if marker:
            messages.append({"role": ROLES[marker[1]], "content": marker[2]})
        else:
            messages[-1]["content"] += "\n" + line
        if line.lstrip().startswith("```"):
            fenced = not fenced
    return {"messages": messages}


def pair(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def cleaning_result(dialogue, cc):
    try:
        _, _, _, _, flags = clean_dialogue(dialogue, "auto", simplified=cc)
    except ValueError as exc:
        return str(exc), ()
    return "保留", flags


def marketing_result(dialogue):
    messages = dialogue["messages"]
    hits = {i: names for i, row in enumerate(messages, 1) if (names := web_review_signals(row["content"]))}
    return dict(marketing_message_risks(messages, hits)).get(len(messages), {}).get("marketing_decision", "clean")


def check_message(case, signals, classify, cc, observe):
    text = case["text"] or ""
    dialogue = pair(case["context"] or "", text)
    detected = signals.message_features(text)
    flags, buckets, generic = detected[3], detected[6], detected[10]
    decision = marketing_result(dialogue)
    cleaned, _ = cleaning_result(dialogue, cc)
    result = {"label": classify(text)[0], "marketing": decision, "flags": sorted(flags), "cleaning": cleaned}
    if observe:
        return result
    expected = case["expected"]
    if expected in MARKETING:
        assert decision == MARKETING[expected]
    elif expected in MESSAGE_FLAGS:
        assert MESSAGE_FLAGS[expected] in flags
    elif expected == "通用短回复":
        assert generic
    elif expected == "重复句子":
        expected_bucket = re.search(r"句子重复占比桶 (\d+)%", case["signals"])[1]
        result["repeated_sentences_bucket"] = buckets["repeated_sentences"]
        assert result["repeated_sentences_bucket"] == expected_bucket
    elif expected == "个人信息信号":
        assert any(item.category == "pii" for item in scan_text_safety(text))
    else:
        assert expected in {"替换字符", "空白"}, expected
    assert cleaned == case["workbook_actual"]
    return result


def check_dialogue(case, tmp_path, cc, observe):
    text = case["text"]
    identifier = case["id"]
    if case["entrypoint"] == "单对话清洗":
        if identifier == "D009":
            raw = json.loads(text)
        else:
            content, _, tail = text.partition("\nmetadata = ")
            raw = dialogue_lines(content)
            if tail:
                raw["metadata"] = json.loads(tail)
            if identifier in {"D007", "D008"}:
                cell = raw["messages"][1]
                cell["content"] = "" if identifier == "D007" else int(cell["content"])
        actual, _ = cleaning_result(raw, cc)
        if not observe:
            # The same sample's later R030 review specified the ordered first rejection.
            expected = FIRST_REJECTION_OVERRIDES.get(identifier, case["expected"])
            assert actual == ("保留" if expected == "应保留" else expected)
        return actual

    by_split = defaultdict(list)
    fragments = re.split(r"(?m)^(train|val) #\d+\n", text)
    assert fragments[0] == ""
    for split, body in zip(fragments[1::2], fragments[2::2], strict=True):
        body = body.removesuffix("\n\n")
        by_split[split].append(body if body.startswith("{ malformed") else json.dumps(dialogue_lines(body)))
    paths = {split: tmp_path / f"{split}.jsonl" for split in by_split}
    for split, lines in by_split.items():
        paths[split].write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "profile"
    profile_base_dialogue.main(["--output-dir", str(out), "--simulate-cleaning",
                                *[arg for split, path in paths.items() for arg in ("--split-input", f"{split}={path}")]])
    profile = json.loads((out / "profile.json").read_bytes())
    simulation = profile["cleaning_simulation"]
    reasons = {name: stats["records"] for name, stats in simulation["first_rejection"].items()}
    cross = simulation["cross_split_duplicate_rejections"]["records"]
    templates = simulation["reply_review_flags"].get("suspected_ad_response", 0)
    if not observe:
        expected = case["expected"]
        if expected == "应保留":
            assert simulation["counts"]["retained"] == simulation["counts"]["input"]
        elif expected == "应发现疑似广告模板簇":
            assert templates >= 1
        else:
            assert reasons == {expected: 1}
            assert cross == int(identifier in {"D020", "D022"})
    if "val" not in paths:
        control = tmp_path / "control.jsonl"
        control.write_text(json.dumps(pair("如何准备野餐？", "先挑选合适的地点。")) + "\n", encoding="utf-8")
        paths["val"] = control
    if cross:
        with pytest.raises(ValueError, match="duplicate dialogue across train and validation"):
            prepare([paths["train"]], tmp_path / "clean", val_inputs=[paths["val"]], source_format="auto")
    else:
        formal = prepare([paths["train"]], tmp_path / "clean", val_inputs=[paths["val"]], source_format="auto")
        if not observe:
            assert formal["decision_totals"]["rejected"] == sum(reasons.values())
    return {"counts": simulation["counts"], "rejections": reasons, "cross_split": cross, "template_rows": templates}


def check_retest(case, signals, cc, tmp_path):
    text = case["text"]
    index = int(case["id"][1:])
    if index <= 23:
        actual = marketing_result(dialogue_lines(text))
        assert actual == MARKETING[case["expected"]]
        return actual
    if index == 24:
        actual, _ = cleaning_result(pair("请核对这段中文。", json.loads(f'"{text}"')), cc)
        assert actual == case["expected"]
        return actual
    if index in {25, 26}:
        values = [json.loads(line.split(" ", 1)[1]) for line in text.splitlines()]
        train, val = (tmp_path / f"{split}.jsonl" for split in ("train", "val"))
        train.write_text("".join(json.dumps(pair("请核对正文。", value)) + "\n" for value in values), encoding="utf-8")
        val.write_text(json.dumps(pair("怎么保存照片？", "请备份至其他设备。")) + "\n", encoding="utf-8")
        result = prepare([train], tmp_path / "clean", val_inputs=[val], source_format="auto")["counts"]
        assert result["train"] == result["duplicate"] == 1
        return {"retained": result["train"], "duplicate": result["duplicate"]}
    if index != 30:
        assert len(text) == 4095 + index - 27
        result = ("long_message" in signals.message_features(text)[3],
                  "long_message" in cleaning_result(pair("请核对正文。", text), cc)[1])
        assert result == (index == 29, index == 29)
        return result
    dialogue = pair("请核对正文。", text)
    actual = json.loads(assess(dialogue["messages"], None, signals, [], load_policy(None)))
    assert actual["reason"] == cleaning_result(dialogue, cc)[0] == "traditional_or_mixed_chinese"
    assert {"traditional_or_mixed_chinese", "japanese_kana"} <= set(actual["observed_rules"])
    return {"first": actual["reason"], "observed": actual["observed_rules"]}


def check_rule(case, signals, classify):
    text = case["text"]
    if case["id"] in {"A007", "A008", "A010"}:
        text = json.loads(f'"{text}"')
    kind, name = case["scenario"].split("\n")
    if kind == "flags":
        result = name in signals.message_features(text)[3]
    elif kind == "safety":
        result = any(item.label == name for item in scan_text_safety(text))
    else:
        assert kind == "class"
        result = classify(text)
        assert result == (case["expected"], name)
        return result
    assert result == (case["expected"] == "命中")
    return result


@pytest.fixture(scope="module")
def batch_results(tmp_path_factory):
    return run_batch_rule_samples(tmp_path_factory.mktemp("text-workbook-batch"))


@pytest.mark.parametrize("case", CASES, ids=lambda row: f"{row['sheet']}-{row['id']}")
def test_workbook_case(case, detectors, request, record_property, tmp_path):
    signals, classify, cc = detectors
    observe = case["status"] in OBSERVE
    stage = case["suite"]
    if stage == "classification":
        result = classify(case["text"] or "")
        if not observe:
            assert result[0] == case["expected"].split()[0]
    elif stage == "message":
        result = check_message(case, signals, classify, cc, observe)
    elif stage == "dialogue":
        result = check_dialogue(case, tmp_path, cc, observe)
    elif stage == "retest":
        result = check_retest(case, signals, cc, tmp_path)
    elif stage == "rule":
        result = check_rule(case, signals, classify)
    elif case["id"] in {"A009", "A010"}:
        result = classify(case["text"])
        assert result == ("L07", case["expected"])
    else:
        _, raw, _, result = request.getfixturevalue("batch_results")[int(case["id"][1:]) - 1]
        assert raw == case["text"]
        expected = case["expected"]
        assert result == ({"命中": True, "不命中": False}[expected] if expected in {"命中", "不命中"}
                          else ast.literal_eval(str(expected)))
    for name, value in {
        "source": f"{case['sheet']}!B{case['row']}", "stage": stage,
        "sample_id": case["id"],
        "module": RULE_MODULES[case["scenario"].splitlines()[0]] if stage == "rule" else MODULES[stage],
        "expectation": None if observe else FIRST_REJECTION_OVERRIDES.get(case["id"], case["expected"]),
        "workbook_actual": case["workbook_actual"],
        "replay": result, "human_review": case["human"], "assertion_mode": "observe" if observe else "assert",
    }.items():
        record_property(name, json.dumps(value, ensure_ascii=False))


@pytest.mark.parametrize(("label", "text"), [
    ("private_key", "-----BEGIN PUBLIC KEY-----"),
    ("aws_access_key", "AKIA 文档前缀"),
    ("github_token", "ghp_ 是标记前缀"),
    ("api_key_assignment", "API key 已移除"),
    ("password_assignment", "密码字段已脱敏。"),
    ("email", "case [at] example [dot] invalid"),
    ("phone", "Python 版本 3.11"),
    ("cn_id_number", "身份证号码已隐去"),
    ("curl_pipe_shell", "curl --version"),
    ("destructive_shell", "rm --help"),
])
def test_synthetic_safety_rules_leave_normal_controls_clear(label, text):
    assert label not in {item.label for item in scan_text_safety(text)}
