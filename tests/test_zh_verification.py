"""Public verification contracts. No training, checkpoint or generation backend required."""
import json

import pytest

from data.zh_skills.curriculum import SPLITS, generate_group
from data.zh_skills.specialists import generate_specialists
from eval.zh_generation import _public_check
from nanochat.reasoning.scaling import Policy, Verdict, search
from nanochat.reasoning.zh_verification import public_check


PROMPT = ("[A] 甲今天登记了 3 本书。\n[B] 乙今天登记了 7 本书。\n问甲登记了多少本？\n"
          "只给JSON对象。answer写数字字符串，evidence按升序列出，confidence写把握度。")


def _reply(answer, *labels, confidence=1):
    return json.dumps(dict(answer=answer, evidence=labels, confidence=confidence), ensure_ascii=False)


def _search(prompt, outputs, **options):
    calls = []
    drafts = iter(outputs)

    def draw(request, cap, seed, temp):
        calls.append(request)
        return next(drafts), 2

    config = dict(candidates=len(outputs), refinements=0, routing="fixed", verification="public")
    result = search(prompt, draw, Policy(**(config | options)))
    return calls, result


@pytest.mark.parametrize("answer, labels", [
    ("7", ["B"]), ("7", ["A"]), ("3", ["B"]), ("3", ["A", "B"]), ("3", []),
    ("3", ["A", "A"]), ("3", ["Z"]), ("资料不足", []), ("资料冲突", ["A", "B"]),
])
def test_number_presence_never_establishes_support(answer, labels):
    wrong, right = _reply(answer, *labels), _reply("3", "A")
    calls, result = _search(PROMPT, [wrong, wrong, right], candidates=2, refinements=1, consensus=2)
    assert result["answer"] == right and result["verified"] and result["stop_reason"] == "verified"
    assert [s["verification_status"] for s in result["trace"]] == ["failed", "failed", "passed"]
    assert [s["accepted"] for s in result["trace"]] == [False, False, True]
    assert len(calls) == 3 and "检查反馈" in calls[2] and right not in calls[2]
    assert result["tokens"] == 6 and result["agreement"] == 1 / 3


def test_subject_time_object_and_implicit_time():
    prompt = PROMPT.replace("7 本书", "3 本书")
    assert public_check(prompt)(_reply("3", "B")).status == "failed"
    assert public_check(prompt)(_reply("3", "A")).status == "passed"
    plain = "甲今天登记了 3 本书。\n乙今天登记了 7 本书。\n问甲登记了多少本？"
    calls, result = _search(plain, ["7", "3"])
    assert len(calls) == 2 and result["answer"] == "3"
    prompt = "[C] 甲昨天登记了 1 本书。\n[D] 甲今天登记了 2 张海报。\n" + PROMPT
    assert public_check(prompt)(_reply("3", "A")).status == "uncertain"
    check = public_check(prompt.replace("问甲", "问甲今天"))
    assert check(_reply("3", "A")).status == "passed"
    assert check(_reply("1", "C")).status == check(_reply("2", "D")).status == "failed"
    assert public_check(PROMPT.replace("3 本", "13 本"))(_reply("3", "A")).status == "failed"


def test_legacy_diagnostics_preserve_the_callers_success_contract():
    check = _public_check(PROMPT)
    assert check(_reply("3", "A")) is None
    assert check(_reply("7", "B"))
    assert _public_check("只返回JSON对象。")("{}")
    assert _public_check("2+2") is None


def test_must_consider_uncited_conflicts_and_unreadable_sources():
    conflict = PROMPT.replace("乙", "甲")
    check = public_check(conflict)
    assert check(_reply("3", "A")).status == "failed"
    assert check(_reply("资料冲突", "A")).status == "failed"
    assert check(_reply("资料冲突", "B", "A")).status == "failed"
    assert check(_reply("资料冲突", "A", "B", confidence=0)).status == "passed"
    for prompt in (PROMPT.replace("[B]", "[A]"), PROMPT.replace("[B]", "[BB]"),
                   PROMPT.replace("乙今天登记了 7 本书。", "甲的记录有一处修改。"),
                   PROMPT.replace("问甲登记了多少本？", "请估计明天的结果。")):
        calls, result = _search(prompt, [_reply("3", "A")] * 2)
        assert len(calls) == 2 and result["answer"] is None and result["agreement"] == 0
        assert not result["verified"] and result["stop_reason"] != "verified"
        assert all(step["verification_status"] == "uncertain" for step in result["trace"])


@pytest.mark.parametrize("split", SPLITS)
def test_closed_curriculum_prompts_bind_without_passing_private_metadata(split):
    for task in ("reliability", "reasoning"):
        for index in range(18):
            for row in generate_group(task, split, index):
                prompt, answer = (m["content"] for m in row["messages"])
                check = public_check(prompt)
                assert check(answer).status == "passed", (split, row["skill"])
                obj = json.loads(answer)
                assert check(json.dumps(dict(obj, answer="无关"))).status == "failed"
                changed = [] if obj["evidence"] else ["A"]
                assert check(json.dumps(dict(obj, evidence=changed))).status == "failed"


def test_linked_archives_bind_both_documents_and_the_specific_field():
    query = ("[Z] 李宁的唯一登记号为P4321。\n[A] 登记号P4321的档案记载，年龄为29。\n"
             "[B] 登记号P4432的档案记载，年龄为32。\n[C] 李宁的档案中，地点为上海。\n"
             "李宁几岁？只取数字。仅输出JSON对象，answer为原值字符串，evidence按升序列出。")
    check = public_check(query)
    assert check('{"answer":"29","evidence":["A","Z"]}').status == "passed"
    for obj in (dict(answer="29", evidence=["A"]), dict(answer="32", evidence=["B", "Z"]),
                dict(answer="上海", evidence=["C"])):
        assert check(json.dumps(obj)).status == "failed"
    for group in generate_specialists(seed=41, sample_count=14, task_family="evidence", split="dev"):
        for row in group:
            if row["scoring"] == "json":
                prompt, answer = (m["content"] for m in row["messages"])
                assert public_check(prompt)(answer).status == "passed"


@pytest.mark.parametrize("invalid", [
    "{}", "null", '{"answer":"3","evidence":[],"confidence":Infinity}',
    '{"answer":"3","evidence":["A"],"confidence":true}',
    '{"answer":"3","evidence":["A"],"confidence":0.5,"answer":"3"}',
    '{"answer":"3","evidence":["A"],"confidence":1e999}',
    '{"answer":"3","evidence":["A"],"confidence":1,"other":"\\udfff"}',
])
def test_malformed_drafts_are_never_accepted(invalid):
    assert public_check(PROMPT)(invalid).status == "failed"


def test_format_only_and_unsupported_are_not_semantic_successes():
    for prompt, candidate in (("写出JSON。", '{"ok":true}'), ("解释这个观点。", "不确定")):
        _, result = _search(prompt, [candidate, candidate])
        assert result["answer"] is None and result["attempts"] == 2
        assert not result["verified"] and result["stop_reason"] != "verified"
        _, unchecked = _search(prompt, [candidate], verification="off")
        assert unchecked["answer"] == candidate and not unchecked["verified"]


def test_explicit_unknown_cannot_win_a_vote_or_overrule_a_supported_candidate():
    for ranking in ("vote", "first", "latest", "verifier"):
        opts = dict(verification="off", candidates=3, refinements=0, ranking=ranking,
                    routing="fixed", early_stop=False)
        scorer = None
        if ranking == "verifier":
            opts["verifier_budget"] = 4
            scorer = lambda prompt, answer, limit: (int(answer == "unknown"), 1)
        texts = iter(["unknown", "ok", "unknown"])
        result = search("p", lambda *_: (next(texts), 2), Policy(**opts), scorer=scorer,
                        check=lambda t: Verdict("passed") if t == "ok" else Verdict("uncertain", "不确定"))
        assert result["answer"] == "ok" and result["verified"] and result["attempts"] == 3
    for bad in (("passed", "失败"), ("unknown", None), ("uncertain", ""), ("failed", "x" * 257)):
        with pytest.raises(ValueError):
            Verdict(*bad)
