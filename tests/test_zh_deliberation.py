"""Contracts for the procurement, budget-selection and table tasks."""

from copy import deepcopy
import json
import random

import pytest

from data.zh_skills.curriculum import SPLITS, Scenario
from data.zh_skills.deliberation import adaptive, analysis, deep_reasoning, score
from data.zh_skills.prompt_io import dump


def _case(split, index):
    level = 5 if split == "ood" else index % 4 + 1
    return Scenario(split, index, random.Random(index), level, 4, 5, 32, 1, 999)


@pytest.mark.parametrize("make", [deep_reasoning, adaptive, analysis])
def test_distinct_prompts_and_recomputable_supervision(make):
    prompts = set()
    for split in SPLITS:
        for index in range(64):
            group = make(_case(split, index))
            assert group == make(_case(split, index))
            for row in group:
                prompt, response = [message["content"] for message in row["messages"]]
                assert prompt not in prompts
                prompts.add(prompt)
                facts = json.loads(dump(row["rubric"]))
                assert row["scoring"] == "rubric" and "answer" not in facts
                assert score(facts, response)["reward"] == 1
                assert 0 <= score(facts, row["rejected"])["reward"] < 1
                assert score(facts, "")["reward"] == 0


def _facts():
    return dict(kind="quotes", quantity=13, request="T", lookup=None,
                offers=[["U", 7, 16, 3], ["C", 5, 10, 3]])


def _reply(**changes):
    value = dict(mode="deep", steps=[[2, 35], [3, 33]], evidence=["C", "T", "U"], answer="乙,33", stop=True)
    return dump(value | changes)


def test_independent_intermediate_and_citation_credit_with_correct_final():
    facts = _facts()
    assert score(facts, _reply())["reward"] == 1
    cost = score(facts, _reply(steps=[[2, 34], [3, 33]]))
    count = score(facts, _reply(steps=[[1, 35], [3, 33]]))
    assert cost["process"] == .75 and count["process"] == .5
    assert 0 < count["reward"] < cost["reward"] < 1
    for labels in (["C", "T"], ["C", "T", "U", "Z"], ["C", "C", "T", "U"]):
        result = score(facts, _reply(evidence=labels))
        assert result["evidence"] == 0 and result["reward"] < 1
    facts["offers"][0][-1] = 1
    assert score(facts, _reply())["answer"] == 0
    assert score(facts, _reply(steps=[[2, 33], [3, 33]], answer="甲,33"))["reward"] == 1


def test_missing_fee_and_lookup_have_different_budget_and_stop_decisions():
    facts = _facts()
    facts["offers"][0][3] = None
    reply = _reply(steps=[[2, None], [3, 33]], answer="缺甲运费", stop=False)
    assert score(facts, reply)["reward"] == 1
    assert score(facts, reply.replace("false", "true"))["reward"] == 0
    direct = _reply(mode="direct", steps=[], evidence=["U"], answer="7")
    lookup = dict(facts, lookup=0)
    assert score(lookup, direct)["reward"] == 1
    assert score(facts, direct)["reward"] == 0
    assert score(lookup, direct.replace("direct", "deep"))["reward"] == 0
    assert score(lookup, direct.replace("[]", "[[2,null]]"))["efficiency"] == 0


def test_critical_path_uses_parallel_branches_and_breaks_predecessor_ties():
    facts = dict(kind="schedule", jobs=[["D", 3, []], ["B", 5, []], ["A", 2, [1]], ["C", 3, [2, 3]]])
    value = dict(mode="deep", steps=[[0, 3], [0, 5], [3, 5], [5, 8]], evidence=list("ABCD"),
                 answer="2-4,8", stop=True)
    assert score(facts, dump(value))["reward"] == 1
    assert score(facts, dump(dict(value, answer="1-3-4,8")))["answer"] == 0
    facts["jobs"][0][1] = 4
    assert score(facts, dump(value))["process"] < 1
    value.update(steps=[[0, 4], [0, 5], [4, 6], [6, 9]], answer="1-3-4,9")
    assert score(facts, dump(value))["reward"] == 1
    facts["jobs"][2][2] = [4]
    with pytest.raises(ValueError, match="earlier job"):
        score(facts, dump(value))


def test_first_error_and_invalid_json_or_ambiguous_types():
    facts = dict(_facts(), draft=[[2, 35], [3, 34]])
    correct = _reply(error=2)
    assert score(facts, correct)["reward"] == 1
    assert score(facts, _reply(error=1))["reward"] == 0
    for reply in (correct + correct, correct.replace("35", "NaN"), correct.replace("35", "1e999"),
                  correct.replace("true", "1"), correct.replace("true", 'true,"stop":true'),
                  correct.replace("[2,35]", "[2,35,35]"), _reply(error=2, extra="more")):
        assert score(facts, reply)["reward"] == 0


def test_period_summary_uses_prior_total_rounding_and_all_tied_leaders():
    facts = dict(kind="period", rows=[["甲", 31, 10, True], ["乙", 1, 10, True],
                                    ["丙", 99, 100, False], ["丁", 0, 1, True]])
    report = {"采用": ["甲", "乙", "丁"], "上期": 32, "本期": 21, "均值": "7.00",
              "中位数": "10.00", "环比": "-34.38%", "趋势": "下降", "最高": ["甲", "乙"]}
    assert score(facts, dump(report))["reward"] == 1
    assert score(facts, dump(dict(report, 最高=["甲"])))["peak"] == 0
    assert score(facts, dump(dict(report, 环比="-34.37%")))["trend"] == 0
    zero = deepcopy(facts)
    zero["rows"][0][1] = zero["rows"][1][1] = 0
    zero["rows"][1][2] = 11
    zero["rows"][3][3] = False
    report.update(采用=["甲", "乙"], 上期=0, 均值="10.50", 中位数="10.50", 环比="不可比", 趋势="增长", 最高=["乙"])
    assert score(zero, dump(report))["reward"] == 1
