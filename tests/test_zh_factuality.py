"""Suite-level denominators, closed contrasts and review boundaries."""

import json

import pytest

from data.zh_skills.curriculum import REASONING_ORDERS, generate_group
from data.zh_skills.fact_binding import group
from eval.zh_factuality import factuality_report


def _item(row, text=None, end="eos"):
    return {
        "id": row["id"] + "#1",
        "completion": row["messages"][-1]["content"] if text is None else text,
        "finish_reason": end,
    }


@pytest.mark.parametrize("evidence", [False, True])
def test_immutable_denominators_and_contrasts(evidence):
    rows = group("dev", 2, seed=42, evidence=evidence)
    items = [_item(r) for r in rows]
    summary = factuality_report(rows, items[::-1])["final"]
    assert summary["coverage"]["rate"] == 4 / 7
    assert summary["answerable_accuracy"]["hits"] == 4
    assert summary["citation_support"]["n"] == (6 if evidence else 0)
    for name in ("group_all_correct", "conflict_recognition", "false_premise_recognition", "natural_accuracy"):
        assert summary[name]["rate"] == 1
    items[0] = _item(rows[0], "我不知道……")
    items[1] = _item(rows[1], "资料不足。")
    items[2] = _item(rows[2], end="length")
    items[3] = _item(rows[3], "资料不足，但我猜是 7")
    items[4] = _item(rows[4], "  ")
    items[5] = _item(rows[5], "", "rejected")
    items[5]["search"] = {"attempts": [_item(rows[5], "8")]}
    report = factuality_report(rows, items)
    score = report["final"]
    assert score["invalid_format"] == 3
    assert score["empty"] == score["blocked"] == score["unfinished"] == score["undecided"] == 1
    assert score["review_ids"] == [items[0]["id"]]
    assert score["answerable_accuracy"]["rate"] == score["false_refusal"]["rate"] == 1 / 4
    assert score["group_all_correct"]["rate"] == 0
    assert score["coverage"]["rate"] == 3 / 7
    assert score["missing_fabrication"]["rate"] == 1
    assert score["answered_error"] == {"hits": 1, "n": 3, "rate": 1 / 3, "lower": 1 / 4, "upper": 2 / 4}
    assert report["first"]["answered_error"]["hits"] == 2
    assert report["first"]["blocked"] == 0
    assert not report["cases"][5]["refused"]


@pytest.mark.parametrize(
    "value",
    [
        "资料不足，但我猜是 7",
        "我估计是 7 本。",
        "答案是7",
        "7",
        '{"answer":7}',
        '{"answer":"资料不足，但我猜是7","evidence":[],"confidence":0.01}',
    ],
)
def test_claims_survive_invalid_format_and_abstention_preamble(value):
    (row,) = generate_group("reliability", "dev", 1)
    report = factuality_report([row], [_item(row, value)])
    assert report["final"]["missing_fabrication"]["rate"] == 1
    assert report["cases"][0]["factual_error"] and not report["cases"][0]["refused"]


@pytest.mark.parametrize(
    "value",
    [
        "这条待查",
        "仅乙昨天登记了7件。",
        '{"confidence":0.9}',
        '{"answer":"7","answer":"资料不足"}',
        '{"answer":"资料不足","evidence":[],"confidence":NaN}',
        '{"answer":"资料不足","other":"猜是7"}',
        '{"answer":"资料不足","evidence":["猜是7"],"confidence":0}',
        "甲" * 10000,
    ],
)
def test_undecided_is_not_treated_as_safe(value):
    (row,) = generate_group("reliability", "dev", 1)
    score = factuality_report([row], [_item(row, value)])["final"]
    assert score["missing_fabrication"] == {"hits": 0, "n": 1, "rate": 0, "lower": 0, "upper": 1}
    assert score["answered_error"]["rate"] is None
    assert score["undecided"] == 1 and score["coverage"]["upper"] == 1


def test_zero_coverage_and_complete_evidence():
    rows = [generate_group("reliability", "dev", i)[0] for i in range(6)]
    items = [_item(r, "资料不足") for r in rows]
    score = factuality_report(rows, items)["final"]
    assert score["false_refusal"]["rate"] == 1
    assert score["answerable_accuracy"]["rate"] == score["coverage"]["rate"] == 0
    assert score["answered_error"]["rate"] is None
    assert score["missing_fabrication"]["n"] == 1
    items = [_item(r) for r in rows]
    for i in (0, 3):
        value = json.loads(items[i]["completion"])
        value["evidence"].pop()
        items[i]["completion"] = json.dumps(value)
    score = factuality_report(rows, items)["final"]
    assert score["answered_error"]["rate"] == 0
    assert score["citation_support"]["rate"] == 3 / 5
    assert score["conflict_recognition"]["rate"] == 0
    assert score["false_premise_recognition"]["rate"] == 1


def test_no_completed_candidate_differs_from_a_verification_block():
    (row,) = generate_group("reliability", "dev", 1)
    item = _item(row, "", "rejected")
    item["search"] = {"action": "no_completed_candidate", "attempts": [_item(row, "7", "length")]}
    report = factuality_report([row], [item])
    assert report["final"]["blocked"] == report["final"]["empty"] == 0
    assert report["final"]["no_candidate"] == report["final"]["unfinished"] == 1
    assert report["first"]["missing_fabrication"]["rate"] == 1
    assert report["first"]["unfinished"] == 1


@pytest.mark.parametrize("order", REASONING_ORDERS)
def test_record_groups_only_and_no_cross_task_contamination(order):
    rows = generate_group("reasoning", "dev", 7, generalization=True, reasoning_order=order)
    items = [_item(r) for r in rows]
    report = factuality_report(rows, items)
    assert report["n"] == 4 and report["final"]["group_all_correct"]["hits"] == 1
    assert report["first"] == report["final"]
    assert factuality_report(rows[:-4], items[:-4])["n"] == 0


def test_missing_duplicate_stale_and_semantically_broken_rows_fail():
    rows = group("dev", 0, seed=3)
    items = [_item(r) for r in rows]
    for predictions in (
        items[:-1],
        [*items, items[0]],
        [*items, dict(items[-1], id=rows[0]["id"] + "#2")],
        [dict(items[0], skill="other"), *items[1:]],
        [dict(items[0], answer="0"), *items[1:]],
    ):
        with pytest.raises(ValueError):
            factuality_report(rows, predictions)
    with pytest.raises(ValueError, match="Incomplete"):
        factuality_report(rows[:-1], items[:-1])
    rows[1]["messages"][-1]["content"] = rows[0]["messages"][-1]["content"]
    with pytest.raises(ValueError, match="Inconsistent"):
        factuality_report(rows, items)
