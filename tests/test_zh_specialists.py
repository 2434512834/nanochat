"""Contracts for the opt-in specialist source. Does not execute generated code."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
import random

import pytest

from data.zh_skills.specialists import TASKS, generate_specialists, solve_logic, style_metrics
from data.zh_skills.specialists.code import offline_code
from data.zh_skills.specialists.math import SKILLS, problem
from data.zh_skills.curriculum import Scenario
from nanochat.chat_protocol import render_supervised_conversation
from nanochat.control import control_level_for
from nanochat.training_routes.admission import rlvr_messages
from scripts.zh_specialists import groups, publish, views


def generate(task, n=1, **kwargs):
    return generate_specialists(**dict(dict(seed=9, split="train", sample_count=n, task_family=task), **kwargs))


def template():
    path = Path(__file__).resolve().parents[1] / "configs/training/specialist_mixture.json"
    return json.loads(path.read_text(encoding="utf8"))


@pytest.mark.parametrize("task", TASKS)
def test_group_stability_and_projection(task):
    before = random.getstate()
    rows = list(generate(task, 32))
    assert rows == list(generate(task, 32))
    assert before == random.getstate()
    assert len({g[0]["group_id"] for g in rows}) == 32
    for g in rows:
        assert len({r["group_id"] for r in g}) == 1
        assert len({r["id"] for r in g}) == len(g)
        for r in g:
            projection = dict(views(r))
            public = projection["sft/train.jsonl"]
            assert set(public) == {"task", "domain", "sample_id", "group_id", "document_id",
                                   "messages", "split", "difficulty"}
            assert ("rlvr/train.jsonl" in projection) == (r["scoring"] == "exact")
            if "rlvr/train.jsonl" in projection:
                assert rlvr_messages(projection["rlvr/train.jsonl"]) == r["messages"]
    for g in generate(task, 3, split="test"):
        for r in g:
            assert dict(views(r)) == {"test.jsonl": r}


@pytest.mark.parametrize("options", [
    {"difficulty": True}, {"difficulty": 6}, {"sample_count": 0}, {"split": "val"},
    {"language": "xx"}, {"seed": False}, {"number_range": [1, 1]},
    {"entity_pool": ["林南", "林南"]}, {"length_range": [1, 90]}, {"template_family": "unknown"},
])
def test_reject_before_publication(options):
    with pytest.raises(ValueError):
        list(generate("copy", **options))


def test_equivalent_math_views_and_output_boundary():
    direct = list(generate("math", len(SKILLS), output_format="direct"))
    structured = list(generate("math", len(SKILLS), output_format="json"))
    for (a,), (b,) in zip(direct, structured, strict=True):
        assert a["question"] == b["question"]
        assert a["answer"] == json.loads(b["messages"][1]["content"])["answer"]

    class CharacterCodec:
        def encode_special(self, name):
            return -1

        def get_bos_token_id(self):
            return -2

        def encode(self, text):
            return list(map(ord, text))

    for (row,) in generate("math", 15, output_format="tool"):
        parts = row["messages"][1]["content"]
        assert [p["type"] for p in parts] == ["python", "python_output", "text"]
        assert parts[1]["text"] == parts[2]["text"] == row["answer"]
        _, mask, _ = render_supervised_conversation(CharacterCodec(), row)
        call, obs, final = (len(p["text"]) for p in parts)
        assert mask[-(call+obs+final+5):] == [1]*(call+2) + [0]*(obs+2) + [1]*(final+1)


def test_math_rounding_and_fraction():
    class Fixed(Scenario):
        def values(self):
            return 5, 4

    c = Fixed("test", 0, random.Random(1), 1, 1, 4, 4, 1, 2)
    assert problem(c, "decimal").result == "0.09"
    assert str(problem(c, "fraction").result) in {"29/5", "33/10"}
    assert problem(c, "divide").result == 4


def test_logic_countermodels_and_conflict():
    env = dict(kind="size", nodes=["甲", "乙", "丙", "丁"], edges=[["甲", "乙"], ["乙", "丙"]])
    for query, expected in [(["甲", "丙"], "真"), (["丙", "甲"], "假"), (["丁", "甲"], "信息不足")]:
        assert solve_logic(dict(env, query=query)) == expected
    implication = dict(kind="necessary", nodes=["报名", "入场"], rules=[[["入场"], "报名"]],
                       facts=[["报名", True]], query="入场")
    assert solve_logic(implication) == "信息不足"
    assert solve_logic(dict(implication, facts=[["报名", False]])) == "假"
    assert solve_logic(dict(implication, facts=[["报名", False], ["入场", True]])) == "条件冲突"


def test_evidence_pairs_and_sealed_references():
    for group in generate("evidence", 36):
        if len(group) == 2:
            a, b = group
            assert a["question"] == b["question"]
            assert a["answer"] != b["answer"] and a["context"] != b["context"]
            assert a["source_id"] != b["source_id"]
        for row in group:
            prompt = row["messages"][0]["content"]
            assert row["context"] in prompt and row["question"] in prompt
            assert str(row["source_id"]) not in prompt
            assert all(f"[{x}]" in prompt for x in row["evidence"])
            assert row["answerable"] == (row["answer"] not in {"资料冲突", "资料不足"})


def test_style_semantics_independent_of_length():
    levels = next(generate("style", language_control=dict(conditional_embedding=True, prompt_control=False)))
    assert list(map(control_level_for, levels)) == [0, 1, 2, 3]
    assert len({r["source"] for r in levels}) == 1
    assert all(r["fact_consistency"] and r["style_match"] for r in levels)
    assert all(a["compression_ratio"] < b["compression_ratio"] for a, b in zip(levels, levels[1:]))
    changed = style_metrics(levels[3], "我喜欢吃葡萄。")
    assert not changed["literals_retained"] and changed["fact_consistency"] == "UNKNOWN"
    faithful = style_metrics(levels[0], levels[3]["messages"][1]["content"])
    assert faithful["fact_consistency"] and not faithful["style_match"]


def test_publication_is_exclusive_and_split_scoped(tmp_path):
    spec = template()
    for split in spec["splits"].values():
        split["sample_count"] = 4
    out = tmp_path / "new"
    manifest = publish(spec, out)
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert not (out / "sft/test.jsonl").exists()
    assert not (out / "rlvr/ood.jsonl").exists()
    with pytest.raises(FileExistsError):
        publish(spec, out)
    spec["splits"]["test"]["template_family"] = spec["splits"]["train"]["template_family"]
    with pytest.raises(ValueError, match="different template"):
        list(groups(spec))


def test_external_code_is_data_only():
    suites = [r["code_suite"] for g in generate("code", 18) for r in g if "code_suite" in r]
    assert len(suites) >= 7
    assert all(t["args"] and "expected" in t for s in suites for t in s["tests"])
    entry = dict(origin_id="foo", kind="repair", split="train", difficulty=2,
                 prompt="修复加法程序", answer="raise RuntimeError('never run me')")
    raw = json.dumps(entry).encode() + b"\n"
    row, = offline_code(BytesIO(raw), hashlib.sha256(raw).hexdigest(), set())
    assert row["messages"][-1]["content"] == entry["answer"]
    with pytest.raises(ValueError, match="changed"):
        list(offline_code(BytesIO(raw), "0"*64, set()))
    leaked = raw + json.dumps(dict(entry, prompt="改写加法", split="test")).encode()
    with pytest.raises(ValueError, match="cross-split"):
        list(offline_code(BytesIO(leaked), hashlib.sha256(leaked).hexdigest(), set()))
