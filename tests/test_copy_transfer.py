"""Test the transfer split, original eight prompts, causal controls and raw-ID scoring."""

import json
from collections import Counter

import pytest

from research.advanced_llm import copy_transfer as transfer


def test_disjoint_identical_value_budgets_and_balanced_batches():
    rows = transfer.varied_rows()
    base = transfer.pc.training_rows()
    assert Counter(v for _, v in rows) == Counter(v for _, v in base)
    assert len(set(v for _, v in rows)) == len(rows) == 8192
    suite = list(transfer.copy_suite())
    seen = {m["expected"] for m, _ in suite}
    assert len(seen) == 8 + 128 + 64
    assert not seen.intersection(v for _, v in rows)
    assert not {s for _, s in suite}.intersection(q for q, _ in rows)
    assert all(m["expected"] in q for m, q in suite)
    assert all("请只抄写以下四位编号。" not in q and "原样返回" not in q for q, _ in rows)
    for i in range(0, len(rows), 16):
        for k in range(i + 4, i + 16, 2):
            (left, a), (right, b) = rows[k : k + 2]
            evidence, ask = left.split("\n")
            other, ask2 = right.split("\n")
            assert evidence == other and a != b and ask != ask2
            for part in evidence.strip("。").split("，"):
                name, val = part.split("：")
                assert val in (a, b) and name in (ask if val == a else ask2)


def test_archived_prompts_and_non_exact_predictions():
    path = transfer.HERE.parent / "benchmarks" / "A1_copy_transfer.json"
    assert (
        transfer.pc.digest(path.read_bytes())
        == "0a07f27459d55fc9249e7f76af47ad4602bbb766b28fd6c57fa049ff6e314f5b"
    )
    report = json.loads(path.read_bytes())
    transfer.verify(report)
    rows = report["arms"]["varied"]["rows"]
    assert len(rows) == 264
    for r in rows:
        r.update(ids=list(r["expected"].encode()), output_tokens=4, stop="end", prediction=r["expected"])
    assert transfer.score(rows)["original"] == {"strict": 8, "text": 8, "total": 8}
    rows[0].update(
        ids=list((" " + rows[0]["expected"]).encode()),
        prediction=" " + rows[0]["expected"],
        output_tokens=5,
    )
    assert transfer.score(rows)["original"] == {"strict": 7, "text": 8, "total": 8}
    rows[1]["prompt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Wrong question"):
        transfer.score(rows)
    with pytest.raises(ValueError, match="Incomplete"):
        transfer.score(rows[:-1])


@pytest.mark.parametrize(
    "issue,reason",
    [
        ("aux", "Auxiliary drift"),
        ("skip", "Invalid update"),
        ("stop", "Bad generation"),
        ("weights", "Training drift"),
        ("condition", "Missing conditions"),
    ],
)
def test_reject_mismatched_controls(issue, reason):
    report = json.loads((transfer.HERE.parent / "benchmarks" / "A1_copy_transfer.json").read_bytes())
    arm = report["arms"]["control"]
    if issue == "aux":
        arm["identity"]["aux"] = "bad"
    elif issue == "skip":
        arm["trace"][0][5] = 0
    elif issue == "stop":
        arm["rows"][0]["stop"] = "other"
    elif issue == "weights":
        arm["identity"]["parent"] = "wrong"
    else:
        report["before"].pop("synthetic")
    with pytest.raises(ValueError, match=reason):
        transfer.verify(report)


def test_curriculum_values_and_query_isolation():
    from research.advanced_llm import copy_curriculum as c

    pool = set(c.pc.pool()[0])
    frozen = list(c.fresh())
    codes = {m["expected"] for m, _ in frozen}
    assert len(codes) == 64 and not codes.intersection(pool)
    assert not codes.intersection(m["expected"] for m, _ in transfer.copy_suite())
    held = {q for _, q in frozen + list(transfer.copy_suite()) + list(c.pc.questions())}
    for i in range(c.EPOCHS):
        rows = c.practice(i)
        assert len(rows) == len(pool) and {v for _, v in rows} == pool
        assert not held.intersection(q for q, _ in rows)
        assert all(value in q for q, value in rows)
        assert all(
            rows[j][0].split("\n")[0] == rows[j + 1][0].split("\n")[0] for j in range(0, len(rows), 16)
        )


def test_curriculum_raw_confirmation_and_budget():
    from research.advanced_llm import copy_curriculum as c

    path = c.HERE.parent / "benchmarks" / "A1_copy_curriculum.json"
    assert (
        c.pc.digest(path.read_bytes()) == "e5cdb0e23fd7251c9cdf9384edbf72c8a88798b2c7d9b53a6134a1fa5aa0006f"
    )
    report = json.loads(path.read_bytes())
    c.verify(report)
    row = report["final"][0]
    row["terminal"] = 10
    with pytest.raises(ValueError, match="Confirmation drift"):
        c.verify(report)
    row["terminal"] = 260
    report["trace"][1][1] = 89
    with pytest.raises(ValueError, match="Invalid step"):
        c.verify(report)
