"""Offline examples for the public Chinese step verifier. No model is required."""

import json
import re

import pytest

from data.zh_skills.curriculum import SPLITS, generate_group
from nanochat.reasoning.zh_steps import check_steps


@pytest.mark.parametrize("split", SPLITS)
def test_generated_steps_need_every_fact_and_a_consistent_conclusion(split):
    for index in range(20):
        for row in generate_group("reasoning", split, index, level=1 + index % 5,
                                  min_value=10**9 - 1, max_value=10**9):
            prompt, reference = (message["content"] for message in row["messages"])
            sources = dict(re.findall(r"^\[([A-Z])\] (.+)$", prompt, re.MULTILINE))
            question = prompt.splitlines()[-2]
            value = json.loads(reference)
            assert check_steps(question, sources, value).status == "passed"
            for invalid in (dict(value, steps=[]), dict(value, steps=["错误", *value["steps"][1:]]),
                            dict(value, answer="错误"), dict(value, evidence=value["evidence"][1:])):
                assert check_steps(question, sources, invalid).status == "failed"
            if len(sources) > len(value["evidence"]):
                invalid = dict(value, evidence=sorted(sources))
                assert check_steps(question, sources, invalid).status == "failed"


_CALC = "求甲的最终值。steps依次填每步完成后的整数值，不含初始值。"
_SOURCES = {"B": "第2步对当前值执行 × 5。", "C": "甲的初始值为3。", "A": "第1步对当前值执行 - 7。"}
_VALUE = dict(steps=["-4", "-20"], evidence=["A", "B", "C"], answer="-20")


def test_correction_binds_first_error_index_even_when_the_last_value_is_right():
    question = (_CALC + "草稿的各步结果为[-4, -18]。请纠错，steps仍填正确结果，"
                "answer改为首个错误步号和正确最终值，中间用英文逗号连接，步号从1开始。")
    assert check_steps(question, _SOURCES, dict(_VALUE, answer="2,-20")).status == "passed"
    for answer in ("-20", "1,-20", "2,-18", "多余内容,2,-20"):
        result = check_steps(question, _SOURCES, dict(_VALUE, answer=answer))
        assert result.status == "failed" and "-20" not in result.issue
    assert check_steps(_CALC, _SOURCES, dict(_VALUE, answer="2,-20")).status == "failed"
    assert check_steps(question.replace("-18", "-20"), _SOURCES, _VALUE).status == "uncertain"


@pytest.mark.parametrize("replacement", [
    {"C": "乙的初始值为3。"}, {"D": "甲的初始值为2。"}, {"B": "第3步对当前值执行 × 5。"},
    {"D": "第2步对当前值执行 × 6。"}, {"A": "第1步对当前值执行 ÷ 0。"},
    {"A": "第1步对当前值执行 ÷ 2。"}, {"C": "甲的初始值为" + "9" * 5000 + "。"},
])
def test_ambiguous_or_unsupported_operations_are_never_verified(replacement):
    assert check_steps(_CALC, {**_SOURCES, **replacement}, _VALUE).status == "uncertain"


@pytest.mark.parametrize(("question", "edge"), [
    ("从甲开始还原到达次序。steps从第二位起依次填姓名。answer填最后到的人名。", "{}比{}早到。"),
    ("从甲起沿推荐关系走2步到谁？steps依次写出每一步到达的人名，answer写终点姓名。", "{}推荐了{}。"),
])
def test_chain_checks_edges_not_just_the_final_name(question, edge):
    sources = {"A": edge.format("乙", "丙"), "B": edge.format("甲", "乙")}
    value = dict(steps=["乙", "丙"], evidence=["A", "B"], answer="丙")
    assert check_steps(question, sources, value).status == "passed"
    assert check_steps(question, sources, dict(value, steps=["丁", "丙"])).status == "failed"
    for a, b in (("甲", "丙"), ("乙", "甲"), ("丁", "丙")):
        assert check_steps(question, dict(sources, A=edge.format(a, b)), value).status == "uncertain"


def test_conditional_checks_weather_even_when_power_is_off():
    tail = "，活动怎样安排？steps依次回答供电正常、无雨是否成立（是或否），answer写开场或延期。"
    sources = {"B": "甲确认现场停电。", "A": "东港剧场电力正常且无雨就开场，否则延期。", "C": "现场晴朗。"}
    value = dict(steps=["否", "否"], evidence=["A", "B", "C"], answer="延期")
    for condition in ("如果只把天气改为雨天", "如果只把现场天气反转（晴天变雨天，雨天变晴天）"):
        assert check_steps(condition + tail, sources, value).status == "passed"
    assert check_steps("依照实际情况" + tail, sources, value).status == "failed"
    assert check_steps("如果有其他变化" + tail, sources, value).status == "uncertain"


def test_linear_rule_needs_same_subject_and_two_distinct_inputs():
    question = "规则为一次函数。steps填斜率、截距，answer写输入3的输出。"
    value = dict(steps=["2", "1"], evidence=["A", "B"], answer="7")
    sources = {"A": "甲对1的输出为3。", "B": "甲对2的输出为5。"}
    assert check_steps(question, sources, value).status == "passed"
    for malformed in ("乙对2的输出为5。", "甲对1的输出为5。"):
        assert check_steps(question, dict(sources, B=malformed), value).status == "uncertain"
    assert check_steps(question, {}, value).status == "uncertain"
