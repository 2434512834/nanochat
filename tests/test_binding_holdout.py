"""Transfer split, paired controls and negative cases for the A1 binding probe."""

from collections import Counter
import random
import re

import pytest

from research.advanced_llm import binding_holdout as holdout
from research.advanced_llm import confirm_copy, copy_curriculum, copy_transfer
from research.advanced_llm import prompt_copy as pc


def test_frozen_questions_split_and_balance():
    rng = random.getstate()
    cases = list(holdout.cases())
    assert random.getstate() == rng
    assert (
        pc.hash_rows([m for m, _ in cases])
        == "8bd829d174dac87ca6989cc8284a6bf2bf025f6dd8cfb07a678c63e3ca81a3ad"
    )
    assert Counter(m["group"] for m, _ in cases) == {"short": 32, "multi": 12, "demo": 3}
    assert len({m["body"] for m, _ in cases}) == 47
    assert {m["expected"] for m, _ in cases[-3:]} == {"1234", "5678", "8652"}
    excluded = set().union(*pc.pool(), *pc.VALUES, {"1294", "6371", "1234", "5678", "8652"})
    for source in (confirm_copy.fresh(), copy_transfer.copy_suite(), copy_curriculum.fresh()):
        excluded.update(m["expected"] for m, _ in source)
    seen = set()
    positions = Counter()
    for (a, x), (b, y) in zip(cases[:44:2], cases[1:44:2], strict=True):
        assert (a["side"], b["side"]) == (0, 1)
        assert a["group"] == b["group"] and a["pair"] == b["pair"]
        evidence, first = x.rsplit("\n", 1)
        other, second = y.rsplit("\n", 1)
        assert evidence == other and first != second and a["expected"] != b["expected"]
        assert not re.search(r"[0-9]", first + second)
        codes = re.findall("[0-9]{4}", evidence)
        assert len(set(codes)) == len(codes) == (2 if a["group"] == "short" else 6)
        assert not seen.intersection(codes) and not excluded.intersection(codes)
        seen.update(codes)
        if a["group"] == "short":
            names = holdout.SHORT[2 * a["pair"] : 2 * a["pair"] + 2]
        else:
            names = holdout.LONG[6 * a["pair"] : 6 * a["pair"] + 6]
            records = evidence.split("【简报")[1:]
            assert len(records) == 6
            assert [re.findall("[0-9]{4}", doc) for doc in records] == [[code] for code in codes]
            positions.update(codes.index(m["expected"]) for m in (a, b))
        for m, ask in ((a, first), (b, second)):
            assert [k for k in names if k in ask] == [names[codes.index(m["expected"])]]
    assert len(seen) == 68 and positions == Counter({i: 2 for i in range(6)})


@pytest.fixture
def rows(monkeypatch):
    # Use synthetic input identifiers here so tests run without the local A1 checkpoint.
    # The real tokenizer and pinned rendered-input fingerprint are checked in the GPU run.
    result = []
    for meta, text in holdout.cases():
        result.append(
            dict(
                meta,
                prompt_sha256=pc.digest(text.encode()),
                input_tokens=len(text),
                ids=list(meta["expected"].encode()),
                prediction=meta["expected"],
                output_tokens=4,
                terminal=260,
                stop="end",
            )
        )
    inputs = [(r["body"], r["prompt_sha256"], r["input_tokens"]) for r in result]
    monkeypatch.setattr(holdout, "PROMPTS", pc.hash_rows(inputs))
    return result


def test_raw_ids_and_pair_counts(rows):
    summary = holdout.score(rows)
    for key, n in (("short", 32), ("multi", 12), ("demo", 3)):
        assert summary[key]["n"] == summary[key]["strict"] == summary[key]["terminated"] == n
        assert summary[key]["changed"] == summary[key]["pairs"] == summary[key]["both"] == n // 2
    rows[1].update(ids=rows[0]["ids"], prediction=rows[0]["prediction"])
    rows[32].update(ids=[48] * 16, output_tokens=16, stop="budget", prediction="0" * 16)
    rows[34].update(ids=[], output_tokens=0, prediction="")
    rows[36].update(ids=[32] + rows[36]["ids"], output_tokens=5, prediction=" " + rows[36]["prediction"])
    changed = holdout.score(rows)
    assert changed["short"] == dict(n=32, strict=31, pairs=16, both=15, changed=15, terminated=32)
    assert changed["multi"] == dict(n=12, strict=9, pairs=6, both=3, changed=6, terminated=11)
    assert changed["demo"] == summary["demo"]


@pytest.mark.parametrize(
    "patch",
    [
        dict(prompt_sha256="0" * 64),
        dict(input_tokens=12273),
        dict(side=False),
        dict(expected="changed"),
        dict(terminal=10),
        dict(stop="budget"),
        dict(ids=[260] * 4),
        dict(ids=[13000] * 4),
        dict(ids=[True] * 4),
        dict(prediction="wrong"),
        dict(output_tokens=3),
        dict(error="context_budget"),
    ],
)
def test_reject_corrupt_rows(rows, patch):
    rows[32].update(patch)
    with pytest.raises(ValueError):
        holdout.score(rows)


def test_reject_missing_and_duplicate(rows):
    with pytest.raises(ValueError, match="Incomplete"):
        holdout.score(rows[:-1])
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="drift"):
        holdout.score(rows)
