"""The supervised corpus and the tool-free scorer must agree without leaking labels."""

import hashlib
import json
from pathlib import Path

import pytest

from advanced_llm import reason_eval
from advanced_llm.reason_chat import arithmetic_consistency, respond
from advanced_llm.reasoning import MODES, audit, cases, prompt, score, target
from advanced_llm.reason_stages import examples, reject_unverified


def _splits():
    return {name: cases(name) for name in ("train", "dev", "test")}


def test_corpus_complete_isolated_and_deterministic():
    splits = _splits()
    assert splits == _splits()
    assert audit(splits) == {"train": 156, "dev": 26, "test": 26}
    for split, rows in splits.items():
        assert len({r["task"] for r in rows}) == 13
        for row in rows:
            assert row["split"] == split and row["source"] and row["verified"]
            assert len({prompt(row, m) for m in MODES}) == 3
            assert len({target(row, m) for m in MODES}) == 3
            for mode in MODES:
                assert prompt({"question": row["question"]}, mode) == prompt(row, mode)
                result = score(row, mode, target(row, mode))
                assert result["success"] and result["outcome_correct"]
                assert result["step_scores"] == ([] if mode == "direct" else [True, True])


@pytest.mark.parametrize("change", [
    {"steps": ["3*3=8", "8-2=7"]}, {"steps": ["无法验证"]}, {"answer": "99"},
    {"question": "新问题"}, {"quality": float("nan")}, {"verified": False},
    {"plan": "无关步骤"}, {"verification": "自检通过"}, {"source": "model"},
    {"split": "test"}, {"id": "replacement"}, {"instance": 2},
])
def test_fail_closed_on_untrusted_supervision(change):
    splits = _splits()
    splits["train"][0].update(change)
    with pytest.raises(ValueError):
        audit(splits)


def test_correct_number_cannot_excuse_a_wrong_step_or_heading():
    row = cases("train")[0]
    assert row["answer"] == "7" and row["steps"] == ["3*3=9", "9-2=7"]
    answer = target(row, "structured_reasoning")
    bad = score(row, "structured_reasoning", answer.replace("3*3=9", "3*3=8"))
    assert bad["outcome_correct"] and bad["format_valid"]
    assert not bad["success"] and bad["step_scores"] == [False, True]
    bad_final = answer.removesuffix("7") + "8"
    assert score(row, "structured_reasoning", bad_final)["process_correct"]
    assert not score(row, "structured_reasoning", bad_final)["outcome_correct"]
    assert not score(row, "reasoning", answer)["format_valid"]
    assert not score(row, "structured_reasoning", target(row, "reasoning"))["format_valid"]
    assert not score(row, "direct", answer)["success"]
    assert not score(row, "direct", "7\n第二行")["format_valid"]
    assert not score(row, "reasoning", "")["success"]
    row["answer"] = "8"
    assert not score(row, "direct", "8")["success"]
    with pytest.raises(ValueError):
        prompt(row, "steps")
    with pytest.raises(ValueError):
        prompt({"question": ""})


def test_relations_are_grounded_and_not_only_answer_matching():
    row = next(r for r in cases("test") if r["task"] == "multi_hop")
    assert row["steps"] == ["小兰就读梅校", "梅校位于梨村"]
    text = target(row, "structured_reasoning")
    bad = score(row, "structured_reasoning", text.replace("梅校位于梨村", "松校位于梨村"))
    assert not bad["success"] and bad["outcome_correct"] and bad["step_scores"] == [True, False]
    assert arithmetic_consistency(text, "structured_reasoning") == "unverifiable"


def test_generated_arithmetic_check_is_local_and_non_executing():
    mode = "structured_reasoning"
    text = target(cases("train")[0], mode)
    assert arithmetic_consistency(text, mode) == "consistent"
    for old, new in (("3*3=9", "3*3=8"), ("9-2=7", "8-1=7"), ("7+2=9", "7+1=9"),
                     ("9-2=7", "9/0=7")):
        assert arithmetic_consistency(text.replace(old, new), mode) == "inconsistent"
    assert arithmetic_consistency(text.replace("3*3=9", "print(9)"), mode) == "unverifiable"
    assert arithmetic_consistency(text.replace("3*3=9", "9" * 5000), mode) == "unverifiable"
    assert arithmetic_consistency("", mode) == "malformed"
    assert arithmetic_consistency("7", "direct") == "unverifiable"


def test_fixed_budget_and_score_only_after_generation(monkeypatch):
    row = cases("train")[0]
    calls = []
    def draw(q, cap, seed):
        calls.append((q, cap, seed))
        return row["answer"], cap, "length"

    def after_all(*args):
        assert len(calls) == len(MODES)
        return score(*args)
    monkeypatch.setattr(reason_eval, "score", after_all)
    records, metrics = reason_eval.evaluate([row], draw, budget=9, seed=123)
    assert calls == [(prompt(row, mode), 9, 123) for mode in MODES]
    assert not any(v["success"] for v in records)
    assert all(v["attempts"][0]["text"] == "7" for v in records)
    assert metrics["direct"]["mean_tokens"] == 9 and not metrics["direct"]["outcome"]


def test_self_correction_keeps_first_failure_and_never_uses_label():
    seen = []
    def draw(q, cap, seed):
        seen.append((q, cap, seed))
        return ("错误草稿", 3, "eos") if len(seen) == 1 else ("修改稿", cap, "eos")
    result = respond(draw, "原问题", seed=9, max_thinking_tokens=12, self_correction=True)
    assert result["used"] == 12 and result["completion"] == "修改稿"
    assert [x[1:] for x in seen] == [(6, 9), (9, 10)]
    assert "错误草稿" in seen[1][0]
    assert result["attempts"][0]["text"] == "错误草稿"
    with pytest.raises(ValueError):
        respond(draw, "原问题", enabled=False, mode="reasoning")


@pytest.mark.parametrize("budget", [True, 0, -1, 1, 1.5, float("inf")])
def test_invalid_limits_rejected(budget):
    with pytest.raises(ValueError):
        respond(lambda *_: pytest.fail("no sampling"), "问题", max_thinking_tokens=budget)


def test_no_skipping_context_or_bad_accounting():
    row = cases("test")[0]
    records, _ = reason_eval.evaluate([row], lambda *_: ("", 0, "context"), self_correction=True)
    assert len(records) == len(MODES)
    assert all(not r["success"] and not r["used"] for r in records)
    with pytest.raises(ValueError):
        reason_eval.evaluate([row, row], None)
    with pytest.raises(ValueError):
        reason_eval.evaluate([], None)
    with pytest.raises(ValueError):
        reason_eval.evaluate([row], lambda q, cap, seed: ("", cap + 1, "length"))


def test_posttraining_examples_refuse_held_out_prompts_and_unverified_candidates():
    train = cases("train")
    for row in train:
        entries = list(examples(row))
        assert len(entries) == 7
        dpo = dict(entries)["dpo"]
        verdict = score(row, "reasoning", dpo["rejected"])
        assert verdict["outcome_correct"] and not verdict["process_correct"]
    with pytest.raises(ValueError):
        list(examples(cases("test")[0]))
    fake = dict(id=train[0]["id"], mode="direct", success=True, attempts=[dict(text="123", stop="eos")])
    assert not reject_unverified([fake], train)
    with pytest.raises(ValueError):
        reject_unverified([dict(fake, id=cases("test")[0]["id"])], train)
    with pytest.raises(ValueError):
        reject_unverified([fake, fake], train)


def test_full_archive_has_no_missing_failures_or_inflated_success():
    folder = Path(__file__).resolve().parents[1] / "research/advanced_llm/reasoning"
    splits = _splits()
    refs = {r["id"]: r for rows in splits.values() for r in rows}
    expected = {(r["id"], m) for r in splits["test"] for m in MODES}
    initial = set()
    for arm in (*MODES, "mixed", "correction"):
        report = json.loads((folder / arm / "summary.json").read_text(encoding="utf-8"))
        initial.add(report["sha256"]["initial_parameters"])
        for name in (*splits, "predictions", "controls"):
            raw = ((folder if name in splits else folder / arm) / f"{name}.jsonl").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == report["sha256"][name]
            data = [json.loads(x) for x in raw.splitlines()]
            if name in splits:
                assert data == splits[name]
                continue
            assert len(data) == len(expected)
            if name == "predictions":
                assert {(v["id"], v["mode"]) for v in data} == expected
            else:
                assert all(refs[v["id"]]["split"] == "train" for v in data)
            for v in data:
                final = v["attempts"][-1]
                assert sum(a["used"] for a in v["attempts"]) == v["used"] <= 64
                text = final["text"] if final["stop"] == "eos" else ""
                assert score(refs[v["id"]], v["mode"], text)["success"] == v["success"]
    assert len(initial) == 1
    results = json.loads((folder / "post/results.json").read_text(encoding="utf-8"))
    for name in ("dpo", "reject", "kd", "center", "grpo"):
        raw = (folder / f"post/{name}.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == results[name]["predictions_sha256"]
        assert results[name]["parameter_delta_l2"] > 0 and results[name]["optimizer_tensors"] > 0
        assert {(r["id"], r["mode"]) for r in map(json.loads, raw.splitlines())} == expected
