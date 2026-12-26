"""D01.001 data variants and checkpoint identity, no live blind material."""
from pathlib import Path

import pytest
import torch

from experiments.serial_text import corpus, train
from experiments.serial_text.recovery import compare
from experiments.serial_text.positions import SegmentPosition


@pytest.mark.parametrize("varied,clauses", [(True, False), (True, True), (False, True)])
def test_frames_holdout(varied, clauses):
    rows = corpus.train(2048, varied, clauses)
    dev = corpus.dev()
    summary = corpus.audit(rows, {"dev": dev})
    assert rows[:512] == corpus.train(512)
    assert len({r["input"] for r in rows}) == 2048
    assert not any("请把" in r["input"] or "一下" in r["input"] for r in rows)
    assert all(r["input"].count(r["target"]) >= 1 and r["difficulty"] <= 12 for r in rows)
    assert summary["sets"]["dev"]["shared_train_prompts"] == 0
    if clauses:
        pairs = [r for r in rows if r["family_id"].startswith("clause:") and r["distractor"]]
        assert {r["template"].index("{x}") < r["template"].index("{y}") for r in pairs} == {True,False}
        i = rows.index(pairs[0])
        rows[i] = dict(rows[i], family_id="clause:33:0:1:0:2")
        with pytest.raises(ValueError):
            corpus.audit(rows, {})


def test_position_transition_no_future_and_zero_supervision_prior():
    layer = SegmentPosition(32, 64, separator=31, transitions=True).eval()
    holder = torch.nn.Module()
    holder.positions = layer
    y = torch.tensor([[1, 2, -1], [1, 3, 4]])
    train.init_unigrams(holder, y, 4)
    assert layer.reset[1] < layer.reset[2] < layer.reset[4] == layer.reset[0]
    ids = torch.tensor([[1,2,3,31,4,7,6], [1,2,3,31,4,8,31]])
    torch.testing.assert_close(layer(ids)[0,:5], layer(ids)[1,:5], atol=0, rtol=0)
    out = layer(ids)
    out.square().mean().backward()
    assert layer.reset.grad.isfinite().all() and layer.reset.grad.abs().sum() > 0


def test_checkpoint_binding_and_corrupt_bytes(tmp_path):
    plan = dict(batch=2, task="D01.001", consumed=1)
    path = tmp_path/"step-00001.pt"
    state = dict(plan=plan, step=1, trace=[{}], cursor=2, phase="dev", cuda_rng=torch.arange(8))
    train.save_point(path, state)
    compare(state, train.load_point(path, plan))
    with pytest.raises(ValueError, match="contract"):
        train.load_point(path, dict(plan, consumed=2))
    with pytest.raises(ValueError, match="immutable"):
        train.frozen(path.with_suffix(".json"), {"step": 2})
    path.write_bytes(path.read_bytes()[:30])
    with pytest.raises(ValueError, match="digest"):
        train.load_point(path, plan)
    with pytest.raises(ValueError, match="tensor mismatch"):
        compare(state, dict(state, cuda_rng=torch.zeros(8)))


def test_schedule_full_coverage_reproducible_prefix():
    small = train.schedule(512, 16, 32, 127)
    large = train.schedule(512, 48, 32, 127)
    assert torch.equal(small, large[:16])
    for epoch in large.split(16):
        assert torch.equal(epoch.flatten().sort().values, torch.arange(512))


def test_changed_bytes_and_duplicate_data_refused(tmp_path: Path):
    path = tmp_path/"train.jsonl"
    rows = corpus.train(512)
    assert train.rows_file(path, rows) == train.rows_file(path, rows)
    with pytest.raises(ValueError, match="changed"):
        train.rows_file(path, rows[:-1])
    with pytest.raises(ValueError):
        corpus.audit(rows+[rows[1]], {})


def test_conservative_grammar_and_decoy_balance():
    rows = corpus.train(2048, varied=True, clauses=True, strict=True)
    assert rows[:512] == corpus.train(512)
    corpus.audit(rows, {"dev": corpus.dev()})
    assert all(corpus._conservative(r["template"]) for r in rows)
    assert not any("请把" in r["input"] or "一下" in r["input"] for r in rows)
    paired = [r for r in rows[512:] if r["distractor"]]
    values = [r["distractor"].strip("".join(corpus.QUOTES)) for r in paired]
    assert set(map(len, values)) == set(range(1, 13))
    assert any(" " in v for v in values) and any(set(v)&set(corpus.MARKS) for v in values)
    assert all(r["distractor"] == corpus._quote(v, r["quotes"]) for r,v in zip(paired,values))
    assert sum(len(r["target"]) == len(v) for r,v in zip(paired,values)) > len(paired)*.35


def test_extended_contexts_keep_evaluation_and_first_training_batch_fixed():
    rows = corpus.train(2048, varied=True, clauses=True, strict=True, wide=True)
    assert rows[:512] == corpus.train(512)
    assert any(r["family_id"].startswith("wide-") for r in rows)
    assert all(corpus._conservative(r["template"]) for r in rows)
    assert all(corpus._pool(r["target"]) >= 11 for r in rows[1:])
    assert max(len(r["target"]) for r in rows) == 12
    corpus.audit(rows, {"dev": corpus.dev()})


def test_role_pairs_preserve_order_and_exchange_target():
    rows = corpus.train(2048, varied=True, clauses=True, strict=True, wide=True, paired=True)
    assert rows[:512] == corpus.train(512)
    corpus.audit(rows, {"dev": corpus.dev()})
    pairs = [r for r in rows if r["family_id"].startswith("pair-")]
    assert pairs and len(pairs) % 2 == 0
    for a, b in zip(pairs[::2], pairs[1::2]):
        assert a["family_id"][:-1] == b["family_id"][:-1]
        assert a["family_id"][-1] != b["family_id"][-1]
        assert a["target"] != b["target"]
        for wanted, ignored in ((a,b), (b,a)):
            assert corpus._quote(wanted["target"], wanted["quotes"]) == ignored["distractor"]
            assert 1 <= len(wanted["target"]) <= 12
            assert corpus._pool(wanted["target"]) >= 11
        assert (a["template"].index("{x}") < a["template"].index("{y}")) == (
            b["template"].index("{y}") < b["template"].index("{x}"))
    with pytest.raises(ValueError, match="conservative"):
        corpus.train(1024, paired=True)


def test_noise_has_no_effect_on_inference_and_no_control_changes():
    from types import SimpleNamespace
    wte = torch.nn.Embedding(64, 8)
    ids = torch.arange(64)[None]
    raw = wte(ids).detach()
    model = SimpleNamespace(get_device=lambda: "cpu", transformer=SimpleNamespace(wte=wte))
    codec = SimpleNamespace(controls={1, 2}, tok=SimpleNamespace(get_vocab_size=lambda: 64))
    train.train_noise(model, codec, torch.tensor([[3,4,-1]]), .99)
    assert torch.equal(wte(ids)[:,1:5], raw[:,1:5])
    assert not torch.equal(wte(ids), raw)
    wte.eval()
    assert torch.equal(wte(ids), raw)
