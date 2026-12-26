"""Small contract tests for the private curriculum, independent of model output."""

import json
import operator
import random
import re

import pytest

from data.zh_skills.curriculum import SPLITS, TASKS, generate_group
from nanochat.agent.session import Session, validate_interactive
from nanochat.training_routes.admission import reward_question_key
from zh_test_helpers import last_reply


@pytest.mark.parametrize("task", TASKS)
def test_group_identity_reproducible_and_scoped(task):
    state = random.getstate()
    group = generate_group(task, "train", 2)
    assert group and generate_group(task, "train", 2) == group
    assert generate_group(task, "dev", 2)[0]["group_id"] != group[0]["group_id"]
    assert generate_group(task, "train", 2, seed=43)[0]["group_id"] != group[0]["group_id"]
    assert random.getstate() == state
    assert len({r["id"] for r in group}) == len(group)
    assert len({r["group_id"] for r in group}) == 1
    for row in group:
        assert row["level"] == 3 and row["generalization"] == []
        assert [m["role"] for m in row["messages"]] == ["user", "assistant"] * (len(row["messages"]) // 2)
        assert all(set(m) == {"content", "role"} and m["content"].strip() for m in row["messages"])


@pytest.mark.parametrize("options", [
    dict(min_length=3), dict(min_length=9, max_length=8), dict(max_length=4097),
    dict(min_value=0), dict(max_value=1), dict(max_value=10**9 + 1),
    dict(templates=0), dict(templates=5), dict(level=0), dict(level=6),
    dict(seed=True), dict(index=-1), dict(index=0.5), dict(split="validation"), dict(task="missing"),
])
def test_reject_invalid_generation_domains(options):
    with pytest.raises(ValueError):
        generate_group(**({"task": "text", "split": "train", "index": 0} | options))


def test_followups_and_observations_are_split_isolated():
    seen = {}
    for split in SPLITS:
        for task in ("tool", "memory"):
            for index in range(12):
                row, = generate_group(task, split, index)
                for turn in row["messages"][::2]:
                    key = reward_question_key(turn["content"])
                    assert seen.setdefault(key, split) == split


@pytest.mark.parametrize("split", SPLITS)
def test_interventions_have_one_source_and_order_sensitive_answers(split):
    group = generate_group("instruction", split, 7, min_length=4, max_length=4)
    assert len({r["source"] for r in group}) == 1
    value = group[0]["source"]
    answers = {r["skill"]: last_reply(r) for r in group}
    assert answers["copy"] == value
    assert answers["reverse"] == value[::-1]
    assert answers["digits"] == "".join(c for c in value if c.isdigit())
    assert answers["letters"] == "".join(c for c in value if c.isascii() and c.isalpha())
    peer = next(r["paired_skill"] for r in group if r["skill"] == "rephrase")
    assert answers["rephrase"] == answers[peer]
    assert answers["order_a"] != answers["order_b"]
    assert (len(value) > 4) == (split == "ood")
    assert ("composition" in group[-1]["generalization"]) == (split == "ood")


def test_literal_transformations_are_grounded_in_inputs():
    rows = [generate_group("text", "test", i)[0] for i in range(19)]
    by_op = {row["skill"]: row for row in rows}
    assert len(by_op) == 19
    row = by_op["unique"]
    assert last_reply(row) == "".join(dict.fromkeys(row["source"]))
    assert len(last_reply(row)) < row["source_length"]
    row = by_op["filter"]
    assert last_reply(row) == "".join(c for c in row["source"] if c in "02468")
    row = by_op["json"]
    assert json.loads(last_reply(row)) == {
        "数字": "".join(re.findall("[0-9]", row["source"])),
        "字母": "".join(re.findall("[a-zA-Z]", row["source"])),
    }


@pytest.mark.parametrize("index", range(6))
def test_counterfactual_never_points_to_the_reply(index):
    first, rephrased, swapped = generate_group("binding", "dev", index)
    assert last_reply(first) == last_reply(rephrased) != last_reply(swapped)
    record, query = first["messages"][0]["content"].split("\n")
    assert rephrased["messages"][0]["content"].split("\n")[0] == record
    assert swapped["messages"][0]["content"].split("\n")[1] == query
    for row in (first, rephrased, swapped):
        prompt = row["messages"][0]["content"]
        entity, answer = row["links"]
        assert prompt[answer["start"]:answer["end"]] == last_reply(row)
        assert answer["end"] < entity["start"] < entity["end"] <= len(prompt)
        assert entity["query"] is answer["query"] is None


def test_writing_control_changes_length_while_protecting_facts():
    rows = generate_group("style", "train", 2)
    for level, row in enumerate(rows[:4]):
        assert row["control_level"] == level and row["scoring"] == "review"
        assert row["messages"][0]["content"].startswith(f"精简等级 {level}，")
        assert all(key in last_reply(row) for key in row["protected"] + row["negations"])
        assert re.findall("[0-9]+", last_reply(row)) == row["numbers"]
    lengths = [len(last_reply(row)) for row in rows[:4]]
    assert lengths[0] > lengths[1] > lengths[2] > lengths[3]
    assert len(last_reply(rows[-1])) <= rows[-1]["max_chars"]
    assert "control_level" not in rows[-1]


def test_concept_instance_is_not_the_training_example():
    probes = [generate_group("concept", split, 0) for split in SPLITS]
    items = {group[1]["messages"][0]["content"].split("从")[-1].split("出发")[0] for group in probes}
    assert len(items) == len(SPLITS)
    assert all({r["concept_axis"] for r in group} ==
               {"direct", "two_hop", "context_transfer", "lexical"} for group in probes)


def test_memory_requires_history_and_preserves_constraints():
    row, = generate_group("memory", "test", 0)
    msgs = row["messages"]
    suffix = re.search("末尾加“([^”]+)”", msgs[0]["content"])[1]
    assert all(m["content"].endswith(suffix) for m in msgs[1::2])
    answers = {u["content"]: a["content"] for u, a in zip(msgs[::2], msgs[1::2], strict=True)}
    assert answers["我最早说自己平时喝什么？"] != answers["我改喝哪一种了？"]
    query, = [q for q in answers if q.startswith("那个人的")]
    assert answers[query].startswith("请补充") and answers[query] not in query


def test_task_type_is_not_determined_by_course_level():
    levels = {}
    for index in range(32):
        row, = generate_group("code", "train", index)
        levels.setdefault(row["skill"], set()).add(row["level"])
    assert all(values == {1, 2, 3, 4} for values in levels.values())


@pytest.mark.parametrize("level", range(1, 6))
def test_reference_steps_recomputed_from_the_shuffled_records(level):
    ops = {"+": operator.add, "-": operator.sub, "×": operator.mul, "÷": operator.floordiv}
    for i in (1, 4, 7, 13):
        row = generate_group("reasoning", "ood", i, level=level)[0]
        prompt = row["messages"][0]["content"]
        answer = json.loads(last_reply(row))
        value = int(re.search("初始值为([0-9]+)", prompt)[1])
        steps = []
        for step, op, arg in sorted(re.findall(r"第(\d+)步对当前值执行 (.) (\d+)", prompt)):
            assert int(step) == len(steps) + 1
            value = ops[op](value, int(arg))
            steps.append(str(value))
        assert steps == answer["steps"] and len(steps) == (1, 2, 3, 3, 4)[level-1]
        assert answer["answer"].split(",")[-1] == steps[-1]
        assert len(answer["evidence"]) == 1 + len(steps)
        assert all(f"[{x}]" in prompt for x in answer["evidence"])


def test_reliability_abstentions_and_evidence_are_distinct():
    refs = {}
    for index in range(6):
        row, = generate_group("reliability", "dev", index)
        gold = refs[row["skill"]] = json.loads(last_reply(row))
        assert gold["confidence"] == int(row["answerable"])
        assert all(f"[{label}]" in row["messages"][0]["content"] for label in gold["evidence"])
    assert refs["known"]["answer"].isdigit()
    assert refs["unknown"]["evidence"] == []
    assert len(refs["conflict"]["evidence"]) == 2
    assert refs["false_premise"]["answer"] == "前提错误"


@pytest.mark.parametrize("index", range(4))
def test_virtual_agent_replays_only_permitted_actions(index):
    row, = generate_group("tool", "test", index)
    env, messages = row["environment"], row["messages"]
    validate_interactive(row["verifier"], [], env)
    assert set(env["tools"]) <= {"list", "read", "search", "document"}
    episode = Session(env)
    for i in range(1, len(messages), 2):
        observation = episode.step(messages[i]["content"])
        if i < len(messages) - 1:
            assert observation == messages[i+1]["content"]
    assert episode.passed and episode.done and not episode.remaining
    rejected = Session(env).step('{"tool":"write","path":"x","text":"y"}')
    assert json.loads(rejected)["ok"] is False


def test_generated_code_requires_review_or_explicit_sandbox():
    activities = [generate_group("code", "dev", i)[0] for i in range(8)]
    assert len({r["skill"] for r in activities}) == 8
    assert {r["skill"] for r in activities if "code_suite" in r} == {"function", "repair"}
    assert all(r["scoring"] == "review" for r in activities if r["skill"] != "cross_file")
