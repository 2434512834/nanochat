"""The auxiliary exposure must preserve the common questions and the label budget."""

import json

import pytest
import torch

from research.advanced_llm import copy_replay as cr
from research.advanced_llm import confirm_copy as confirm


def batches():
    x = torch.arange(cr.pc.STEPS * cr.pc.BATCH * cr.pc.WIDTH).reshape(cr.pc.STEPS, cr.pc.BATCH, cr.pc.WIDTH)
    y = torch.full_like(x, -1)
    y[:, :, 3:8] = x[:, :, 4:9]
    text = torch.arange(2 * 127).reshape(2, 1, 127) + 500000
    return (x, y), (text, text + 1)


def test_two_auxiliaries_share_one_core_and_count():
    batch, corpus = batches()
    before = [t.clone() for t in batch + corpus]
    left, n = cr.mix(batch, corpus, 256, "synthetic")
    right, m = cr.mix(batch, corpus, 256, "lccc")
    assert n == 8192 and m == 6
    for i in range(2):
        assert torch.equal(left[i][:, :16], right[i][:, :16])
        assert torch.equal(left[i][:, :16], batch[i].repeat(cr.REPEATS, 1, 1))
    for x, y in [left, right]:
        assert y.ne(-1).sum((-1, -2)).eq(90).all()
        assert not (x[:, -2:, None, 0] == x[:, None, :16, 0]).any()
    assert left[0][:, -2:, 0].unique().numel() == cr.N * 2
    assert torch.equal(right[1][:, -2:, 7::8], right[0][:, -2:, 7::8] + 1)
    assert all(torch.equal(a, b) for a, b in zip(batch + corpus, before, strict=True))


def test_replay_rejects_wrong_shift_empty_windows_and_crossings():
    batch, (x, y) = batches()
    for bad in [y + 1, torch.full_like(y, -1)]:
        with pytest.raises(ValueError, match="spans"):
            cr.mix(batch, (x, bad), 256, "lccc")
    y[0, 0, 6] = -1
    x[1, 0, 51] = 256
    mixed, n = cr.mix(batch, (x, y), 256, "lccc")
    assert n == 4 and not mixed[0][:, -2:].eq(256).any()
    with pytest.raises(ValueError, match="source"):
        cr.mix(batch, (x, y), 256, "unknown")


def test_archive_and_rejection():
    path = cr.HERE.parent / "benchmarks" / "A1_copy_replay.json"
    assert (
        cr.pc.digest(path.read_bytes())
        == "28017ef75db2f4cae2956874257fc064220dd8e632282b1e367c44633b71b700"
    )
    r = json.loads(path.read_bytes())
    cr.verify(r)
    part = r["arms"]["lccc"]
    part["trace"][0][1] = 0
    with pytest.raises(ValueError, match="Invalid update"):
        cr.verify(r)
    part["trace"][0][1] = 90
    part["after"]["rows"][0]["prompt_sha256"] = "x" * 64
    with pytest.raises(ValueError, match="Different prompts"):
        cr.verify(r)


def test_fresh_values_and_diagnostic_shortcuts():
    path = confirm.HERE.parent / "benchmarks" / "A1_copy_confirm.json"
    assert (
        cr.pc.digest(path.read_bytes())
        == "e9b4de745aea8331d91bb5994d4b8a9ffd1a88dc7703713f67721db9efaf03be"
    )
    data = json.loads(path.read_bytes())
    confirm.verify(data)
    cases = list(confirm.fresh())
    codes = {q["expected"] for q, _ in cases}
    assert len(codes) == 128 and not codes.intersection(set().union(*cr.pc.pool()))
    rows = data["runs"]["synthetic"]["rows"]
    for i in range(0, len(rows), 4):
        left, right = rows[i + 2 : i + 4]
        assert cases[i + 2][1].rsplit("\n", 1)[0] == cases[i + 3][1].rsplit("\n", 1)[0]
        for row in (left, right):
            row.update(ids=list(left["expected"].encode()), output_tokens=4, stop="end")
    scores = confirm.rescore(rows)
    assert scores["always_first"] == scores["select"] == 64
    assert scores["both"] == scores["changed"] == 0
    with pytest.raises(ValueError, match="Score mismatch"):
        confirm.verify(data)
