"""Regression tests for leakage, fixed-budget calibration and resumed supervision."""
import json
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from nanochat.local_recipe import build, replay
from nanochat.training_routes.exposure import Exposure, supervision_report
from nanochat.training_routes.fairness import FairSampler
from nanochat.training_routes.pipeline_audit import audit_stage_splits, reward_sources
from scripts import reward_train, training_cycle
from test_checkpoint_manager import make_tokenizer


@pytest.mark.parametrize("kind", ["pair", "outcome", "process", "quality"])
@pytest.mark.parametrize("variant", ["normalized", "semantic"])
def test_reward_entry_blocks_holdout_before_loading_parent(tmp_path, monkeypatch, kind, variant):
    field = "text" if kind == "quality" else "prompt"
    train, valid, output = (tmp_path/name for name in ("fit", "holdout", "head.pt"))
    dev = {field: "３＋５是多少？", "semantic_cluster": "sum-3-5"}
    fit = ({field: "麻烦问一下，3+5是多少!"} if variant == "normalized" else
           {field: "计算五加三", "semantic_cluster": "sum-3-5"})
    train.write_text(json.dumps(fit))
    valid.write_text(json.dumps(dev))
    monkeypatch.setattr(sys, "argv", ["reward_train", "--source-dir", str(tmp_path), "--source-step", "1",
                                    "--kind", kind, "--train", str(train), "--validation", str(valid),
                                    "--output", str(output)])
    monkeypatch.setattr(reward_train, "build_model", lambda *a, **kw: pytest.fail("loaded leaked data"))
    with pytest.raises(ValueError, match="Validation leakage"):
        reward_train.main()
    assert not output.exists()


@pytest.mark.parametrize("kind", ["process", "outcome"])
@pytest.mark.parametrize("held", [False, True], ids=["fit", "selection"])
def test_automatic_reward_rejects_overlap_with_promotion_cases(tmp_path, kind, held):
    train, valid = tmp_path/"train", tmp_path/"valid"
    args = [f"--kind={kind}", "--train", str(train), "--validation", str(valid)]
    stages = list(reward_sources([{"reward": {"args": args}}]))
    dev = [dict(messages=[dict(role="user", content="A 不等于 5？")], semantic_cluster="negative")]
    train.write_text(json.dumps(dict(prompt="A 等于 5？")))
    valid.write_text(json.dumps(dict(prompt="a 不等于 5？")))
    # Negation and variable case must survive normalization.
    audit_stage_splits(stages, dev)
    path = valid if held else train
    for row in (dict(prompt="请问，Ａ 不等于 ５!"),
                dict(prompt="A 与五是否不同", semantic_cluster="negative")):
        path.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="Validation leakage"):
            audit_stage_splits(stages, dev)


def test_fixed_budget_cannot_buy_supervised_balance_by_repeating_one_row(tmp_path):
    # Four short answers and four long ones. Achieve a balanced token share
    # without changing the eight-draw budget, then reject infeasible caps.
    tok = make_tokenizer()
    for split in ("train", "dev"):
        rows = [dict(task="short" if i < 4 else "long", document_id=i//2,
                     messages=[dict(role="user", content=f"{split}-{i}"),
                               dict(role="assistant", content="x" if i < 4 else "xyzuv")])
                for i in range(8)]
        (tmp_path/f"{split}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    spec = dict(sources=[dict(id="a", kind="jsonl", path=str(tmp_path))], samples=8, seed=18,
                field="task", weights={"short": 3, "long": 1},
                caps=dict(sample_id=2, content=2, cluster=2),
                coverage=dict(min_sample_fraction=.75, min_document_fraction=.75,
                              supervised_shares={"short": .5, "long": .5}, max_share_error=0))
    plan, train, dev = build(spec, tok, 64)
    assert len(train) == len(plan["indices"]) == 8
    assert Counter(r["task"] for r in train) == {"short": 6, "long": 2}
    assert max(Counter(r["sample_id"] for r in train).values()) == 2
    assert plan["coverage"]["supervised"] == {"short": 12, "long": 12}
    assert replay(json.loads(json.dumps(plan)), tok, 64) == (train, dev)
    with pytest.raises(ValueError, match="exposure conflict"):
        build(dict(spec, caps=dict(spec["caps"], sample_id=1)), tok, 64)
    with pytest.raises(ValueError, match="sample coverage"):
        build(dict(spec, coverage=dict(spec["coverage"], min_sample_fraction=.76)), tok, 64)
    with pytest.raises(ValueError, match="repeat conflict"):
        build(dict(spec, repeat_limits={"task": {"short": .30}}), tok, 64)


def test_resumed_replay_cannot_fill_primary_document_or_token_budget():
    first = Exposure(4, domain_supervision=True, primary=True)
    first.register(["train", "replay"])
    main = (([1, 2, 3, 4], [-100, -100, 3, 4]),)
    replay_row = (([5, 6, 7, 8], [5, 6, 7, 8]),)
    first.record([main], splits=["train"])
    resumed = Exposure(4, json.loads(json.dumps(first.counts)), domain_supervision=True, primary=True)
    resumed.register(["train", "replay"])
    resumed.record([replay_row]*4, splits=["replay"]*4)
    assert resumed.counts["train_full_length_sequences"] == 1
    args = SimpleNamespace(steps=2, min_supervised_tokens=18, min_train_tokens=2, min_train_coverage=.5)
    windows = SimpleNamespace(documents={"train": [1, 2], "replay": [1, 2]})
    sampler = FairSampler(17)
    report = supervision_report(resumed.counts, windows, sampler, args, 2)
    assert report["supervised_tokens"] == 18 and report["primary_tokens"] == 2
    assert report["dataset_coverage"] == .5 and report["sources"]["replay"]["dataset_coverage"] == 1
    args.min_train_coverage = 1.
    with pytest.raises(ValueError, match="Primary CPT document coverage"):
        supervision_report(resumed.counts, windows, sampler, args, 2)
    args.min_train_tokens = 3
    with pytest.raises(ValueError, match="Primary CPT supervision"):
        supervision_report(resumed.counts, windows, sampler, args, 2)


def test_sft_parent_must_be_reachable_not_merely_present(tmp_path, monkeypatch):
    chain = {1: ("a", "base"), 2: ("b", "a"), 3: ("c", "b")}
    for step in chain:
        (tmp_path/f"meta_{step:06d}.json").touch()

    def verify(folder, step, *, purpose):
        assert folder == tmp_path and purpose == "model"
        uid, parent = chain[step]
        return dict(checkpoint_id=uid, source_checkpoint_id=parent)

    monkeypatch.setattr(training_cycle, "_verify_candidate_checkpoint", verify)
    training_cycle.verify_sft_parent(tmp_path, 3, "base")
    chain[2] = ("b", "unrelated")
    with pytest.raises(ValueError, match="promoted input"):
        training_cycle.verify_sft_parent(tmp_path, 3, "base")
