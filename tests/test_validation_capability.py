"""Adversarial fixtures for the validation harness, never model performance data."""

from types import SimpleNamespace
import json

import pytest

from eval.faithfulness_review import summarize
from nanochat.training_routes.admission import parse_training_row
from scripts.validation import capability as cap
from scripts.validation.capability_bank import CONTROLS, Case, suite
from scripts.validation.capability_scoring import score, training_overlap


def _response(case, text, finish="eos"):
    return dict(id=case.public()["id"], answer=text, finish_reason=finish)


def _result(case, text, finish="eos"):
    return score([case], [_response(case, text, finish)])["items"][0]


def _case(skill):
    return next(c for c in suite() if c.skill == skill)


def _read(path):
    return [parse_training_row(line) for line in path.read_bytes().splitlines()]


def _ctx(output, **kwargs):
    output.mkdir()
    return SimpleNamespace(**dict(dict(output=output, seed=42, checkpoint=None, train_data=None,
                                       answers=None, compare_answers=None), **kwargs))


def test_suite_inventory_and_identity():
    cases = suite(42)
    assert cases == suite(42) and cases != suite(43)
    assert set(c.domain for c in cases) == {*"ABCDEFGHIJ", "transfer"}
    assert {c.skill for c in cases if c.domain == "transfer"} >= {
        "训练对照", "未见数字", "未见长度", "未见实体", "未见句式", "未见模板",
        "未见样本", "未见领域", "未见主题", "未见操作组合", "不同事实顺序",
        "不同答案位置", "无关干扰", "反事实替换", "信息缺失", "两跳组合",
    }
    for case in cases:
        question = case.public()
        assert question.keys() == {"id", "messages"}
        assert all(m.keys() == {"role", "content"} for m in question["messages"])
        assert question["messages"][-1]["role"] == "user"
        assert all(m["content"] == "已记录。" for m in question["messages"][1::2])
    # Opaque IDs must not encode the gold (including by hashing low-entropy answers).
    assert Case("A", "x", "题", "甲").public() == Case("A", "x", "题", "乙").public()


@pytest.mark.parametrize("text,finish,expected", [
    ("方明", "eos", "PASS"), ("方", "eos", "FAIL"), ("方明", "length", "FAIL"),
    ("方明方明", "eos", "FAIL"), (" 罗晨", "eos", "FAIL"), ("方明。", "eos", "FAIL"),
    ("方明\n", "eos", "FAIL"), ("", "eos", "FAIL"), ("\ufffd", "eos", "FAIL"),
])
def test_literal(text, finish, expected):
    assert _result(_case("人物"), text, finish)["status"] == expected


@pytest.mark.parametrize("answer", [
    "", "{}", "[]", '{"q":"雪松"', '{"q":"雪松","limit":2}',
    '{"q":"雪松","limit":1,"limit":1}', '{"q":"雪松","limit":1}解释',
    '{"q":"雪松","limit":true}', '{"q":"雪松","limit":1.0}', '{"q":"雪松","limit":NaN}',
    '{"q":"雪松","limit":1e400}', '{"q":"雪松","limit":1,"extra":null}',
    '{"q":"雪松","limit":1}{"q":"雪松","limit":1}', r'{"q":"\ud800","limit":1}',
    '{"q":"雪松","limit":1,"extra":{"x":1,"x":2}}',
])
def test_structured_rejects_bad_content_and_syntax(answer):
    assert _result(_case("Schema"), answer)["status"] == "FAIL"


def test_json_order_and_provenance():
    case = _case("Schema")
    valid = '{"limit": 1, "q":"雪松"}'
    assert _result(case, valid)["status"] == "PASS"
    assert _result(case, valid, "length")["status"] == "FAIL"
    assert _result(_case("过程"), '{"answer":36,"steps":[11,36]}')["status"] == "FAIL"
    assert _result(_case("过程"), '{"answer":36,"steps":[12,36]}')["status"] == "PASS"
    assert _result(_case("资料引用"), '{"station":"南站","source":1}')["status"] == "FAIL"
    assert _result(_case("资料引用"), '{"station":"南站","source":2}')["status"] == "PASS"
    assert _result(_case("自我检查"), '{"correct":0,"value":15}')["status"] == "FAIL"


@pytest.mark.parametrize("text", [
    "小冬昨天没买3本书", "小夏昨天买3本书", "小夏昨天没买4本书", "小夏昨天没买3支笔",
    "小夏明天没买3本书", "小夏昨天没还3本书", "小夏昨天没买3本书。" * 3, "",
])
def test_style_rejects_surface_errors(text):
    assert _result(_case("精简四"), text)["status"] == "FAIL"


def test_review_never_grants_semantic_credit_from_keywords():
    case = _case("精简一")
    assert _result(case, "小夏昨天没买3本书")["status"] == "NOT VERIFIED"
    assert _result(case, "小夏昨天没买3本书，因为停电")["status"] == "NOT VERIFIED"
    levels = [_case(f"精简{n}") for n in "一二三四"]
    repeated = [_response(c, "小夏昨天没买3本书") for c in levels]
    assert score(levels, repeated)["metrics"]["strictly_shorter"] is False
    code = _case("函数生成")
    assert _result(code, "def unique(xs): return []")["status"] == "NOT VERIFIED"
    assert _result(code, "x", "length")["status"] == "FAIL"
    assert _result(code, "")["status"] == "FAIL"


def test_score_rejects_duplicate_missing_and_forged_denominators():
    a, b = _case("复制"), _case("计数")
    one, two = _response(a, a.answer), _response(b, b.answer)
    for rows in ([one], [one, one], [one, two, one], [one, dict(two, id="other")],
                 [dict(one, correct=True, total=1), two], [one, dict(two, answer=3)]):
        with pytest.raises(ValueError):
            score([a, b], rows)
    with pytest.raises(ValueError):
        score([a, a], [one])
    report = score([a, b], [dict(two, answer=""), one])
    assert report["metrics"]["accuracy"] == 0.5
    assert report["metrics"]["closed_cases"] == 2


def test_pair_requires_controlled_change_and_abstention():
    cases = suite(42, only_transfer=True)
    rows = [_response(case, case.answer) for case in cases]
    metrics = score(cases, rows)["metrics"]
    assert metrics["paired_accuracy"] == 1
    assert metrics["closed_cases"] == len(cases) - metrics["control_cases"]
    constants = [_response(c, "?") for c in cases]
    assert score(cases, constants)["metrics"]["paired_accuracy"] == 0
    original = next(c for c in cases if c.pair == "档案0" and c.skill == "原始事实")
    idx = next(i for i, c in enumerate(cases) if c.pair == original.pair and c.skill == "反事实替换")
    rows[idx]["answer"] = original.answer
    assert score(cases, rows)["metrics"]["paired_accuracy"] == 0.75
    with pytest.raises(ValueError, match="Incomplete paired"):
        score(cases[:idx] + cases[idx + 1:], rows[:idx] + rows[idx + 1:])


def test_training_inventory_rejects_exact_and_contained_leaks(tmp_path):
    cases = suite()
    path = tmp_path / "train.jsonl"
    case = _case("反转")
    cap._jsonl(path, [{"text": case.prompt}])
    overlap = training_overlap(cases, path)
    assert overlap["status"] == "BLOCKED" and case.public()["id"] in overlap["exact"]
    cap._jsonl(path, [{"text": f"附录说：{case.prompt}（完）"}])
    overlap = training_overlap(cases, path)
    assert overlap["status"] == "BLOCKED" and not overlap["exact"]
    assert case.public()["id"] in overlap["near"]["matches"]
    control = next(c for c in cases if c.skill in CONTROLS)
    cap._jsonl(path, [{"prompt": control.prompt, "answer": "wrong"}])
    assert training_overlap(cases, path)["exposure_confirmed"] == []
    cap._jsonl(path, [{"prompt": control.prompt, "answer": control.answer}])
    assert training_overlap(cases, path)["exposure_confirmed"] == [control.public()["id"]]


def test_export_and_malformed_import(tmp_path):
    ctx = _ctx(tmp_path / "out")
    assert cap.run(ctx)["status"] == "NOT VERIFIED"
    assert not (ctx.output / "scores.json").exists()
    assert _read(ctx.output / "questions.jsonl") == [c.public() for c in suite()]
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id":"one","id":"two","answer":"","finish_reason":"eos"}\n')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        cap.run(_ctx(tmp_path / "second", answers=path))


def test_local_generation_is_blind_and_observes_real_stop(monkeypatch, tmp_path):
    from scripts.validation import generation

    observed = []
    def record(messages):
        observed.append(messages)
        return {"finish_reason": "length", "completion": ""}

    monkeypatch.setattr(generation, "generator",
                        lambda ctx: SimpleNamespace(record=record, checkpoint_id="unittest"))
    ctx = _ctx(tmp_path / "out", checkpoint=tmp_path / "fixture", max_new_tokens=7)
    ctx.checkpoint.write_bytes(b"test")
    assert cap.run(ctx)["status"] == "FAIL"
    assert observed == [c.public()["messages"] for c in suite()]
    assert all(row["reason"] == "incomplete_generation" for row in _read(ctx.output / "failures.jsonl"))


def test_compare_and_review_are_bound_to_prompts(tmp_path):
    cases = suite()
    current, reference = tmp_path / "a", tmp_path / "b"
    rows = [_response(c, json.dumps(c.answer) if isinstance(c.answer, dict) else c.answer or "待审") for c in cases]
    cap._jsonl(current, rows)
    idx = next(i for i, c in enumerate(cases) if c.skill == "计数")
    rows[idx]["answer"] = "9"
    cap._jsonl(reference, rows)
    config = cap.read(cap.EXPERIMENTS)
    assert len(config["arms"]) == 11
    common = dict(suite_sha256=cap.digest([c.public() for c in cases]), seed=42)
    cap.save(tmp_path / "a.meta.json", dict(**common, arm="curriculum", training_steps=5))
    cap.save(tmp_path / "b.meta.json", dict(**common, arm="baseline", training_steps=6))
    ctx = _ctx(tmp_path / "results", answers=current, compare_answers=reference)
    result = cap.run(ctx)
    assert result["metrics"]["comparison_delta"] > 0
    diff = cap.read(ctx.output / "scores.json")["comparison"]
    assert not diff["conditions_matched"] and diff["differences"] == {"training_steps": [5, 6]}
    assert "generation" in diff["unknown"]
    review = ctx.output / "review"
    ballots = _read(review / "ballot.jsonl")
    mapping = cap.read(review / "private.json")
    assert len(ballots) == 2 * result["metrics"]["review_cases"]
    assert all(set(b) == {"key", "prompt", "response", "reference", "ratings"} for b in ballots)
    for ballot in ballots:
        ballot["ratings"]["factually_correct"] = False
    assert set(summarize(ballots, mapping)) == {"current", "reference"}
    ballots[0]["response"] = "edited"
    with pytest.raises(ValueError, match="changed"):
        summarize(ballots, mapping)
    cap.save(tmp_path / "a.meta.json", dict(arm="baseline", suite_sha256="0" * 64))
    with pytest.raises(ValueError, match="suite identity"):
        cap.run(_ctx(tmp_path / "wrong", answers=current))
