"""Regression tests for the evidence boundary. No CLI training in these unit tests."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from scripts.validation import training
from scripts.validation.training_evidence import _read, _regrade, _stages


def test_lifecycle_has_enough_independent_dpo_pairs(tmp_path):
    from eval.promotion import preference_gates
    from scripts.lifecycle_smoke import fixture

    stage, = (s for s in fixture(tmp_path)["stages"] if s["mode"] == "dpo")
    args = stage["args"]
    def prompts(flag):
        path = Path(args[args.index(flag) + 1])
        pairs = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        assert pairs and all(p["chosen"] != p["rejected"] for p in pairs)
        return {p["prompt"] for p in pairs}

    held_out = prompts("--validation")
    assert held_out.isdisjoint(prompts("--train"))
    assert len(held_out) >= max(g["value"] for g in preference_gates(stage["gates"])
                                if g["metric"] == "preference_decisive_count")


@pytest.mark.parametrize("a,b", [
    (0., -0.), (float("inf"), float("inf")), (True, 1), ([], ()), ({"step": 2}, {"step": 3}),
    (torch.tensor([0.]), torch.tensor([-0.])),
    (torch.zeros(1), torch.zeros(1, dtype=torch.bfloat16)),
    (torch.zeros(1), torch.zeros(())), (torch.tensor(float("nan")), torch.tensor(float("nan"))),
])
def test_replay_rejects_inexact_or_nonfinite_state(a, b):
    with pytest.raises(ValueError, match="update"):
        training._exact({"update": a}, {"update": b}, "step-1")


def test_replay_compares_nested_logits_and_optimizer_views():
    state = {"moments": [torch.arange(12).reshape(3, 4).T, (None, torch.tensor(.5))]}
    other = deepcopy(state)
    training._exact(state, other, "checkpoint")
    other["moments"][0][0, 0] += 1
    with pytest.raises(ValueError, match=r"checkpoint.moments.0"):
        training._exact(state, other, "checkpoint")


@pytest.mark.parametrize("value", [None, 0., float("inf"), float("nan")])
def test_rejects_missing_invalid_and_zero_updates(value):
    with pytest.raises(ValueError, match="update norm"):
        training._norm([None if value is None else torch.tensor(value)], "update")
    assert training._norm([torch.tensor([3., 4.]), None], "gradient") == 5.


def test_wrong_parent_checkpoint(tmp_path):
    from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.model_config import bind_model_config
    from nanochat.tokenizer import RustBPETokenizer
    from scripts.training_cycle import verify_sft_parent

    tok = RustBPETokenizer.train_from_iterator(["训练时绑定原始父模型。" * 4], 272)
    cfg = GPTConfig(sequence_len=64, vocab_size=tok.get_vocab_size(), n_layer=1,
                    n_head=2, n_kv_head=2, n_embd=128, window_pattern="L", compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    for tag in ("source", "unrelated"):
        save_checkpoint(tmp_path / tag, 0, model.state_dict(), None,
                        bind_model_config(cfg), tokenizer=tok)
    correct, other = [load_checkpoint(tmp_path / tag, 0, "cpu")[2]["checkpoint_id"]
                      for tag in ("source", "unrelated")]
    child = tmp_path / "child"
    save_checkpoint(child, 1, model.state_dict(), None,
                    dict(bind_model_config(cfg), sft_parent_id=correct), tokenizer=tok)
    verify_sft_parent(child, 1, correct)
    with pytest.raises(ValueError, match="promoted input"):
        verify_sft_parent(child, 1, other)


def test_formal_lifecycle_never_starts_a_diagnostic_without_evidence():
    ctx = Namespace(formal=True, stages="all", evidence=None)
    assert training.lifecycle(ctx)["status"] == "BLOCKED"
    assert len(training._selection("all")) == 15
    assert training._selection("BASE, SFT") == ["base", "sft"]
    for name in ("", "base,base", "x", "base,all"):
        with pytest.raises(ValueError):
            training._selection(name)


def test_unpublished_or_ambiguous_record(tmp_path):
    path = tmp_path / "decision-1.json"
    with pytest.raises(FileNotFoundError):
        _read(path)
    for raw in ('{"passed":false,"passed":true}', '{"score":NaN}', '[]', '{"step":'):
        path.write_text(raw)
        with pytest.raises(ValueError):
            _read(path)


def test_reject_unordered_plan():
    plan = dict(stages=[dict(mode="base", steps=2), dict(mode="tokenizer")])
    with pytest.raises(ValueError, match="ordered"):
        _stages(plan)


def test_fixed_suite_records_are_actually_rescored():
    from eval.fixed_scoring import fingerprint_protocol, summarize_results

    cases = [dict(id="sample", domain="zh", slice="fixed", metric="exact", answer="二",
                  messages=[dict(role="user", content="一加一等于几？")])]
    identity, digest, tokenizer = "a" * 32, "b" * 64, "c" * 64
    report = summarize_results(cases, {"sample": "二"})
    report["model"] = dict(checkpoint_id=identity)
    report["protocol"] = fingerprint_protocol(suite_sha256=digest, tokenizer_sha256=tokenizer,
                                               checkpoint_id=identity, settings={})
    assert _regrade(report, cases, identity, digest, tokenizer)["overall"]["correct"] == 1
    for mutation in ("omit", "repeat", "completion", "denominator", "protocol", "model"):
        changed = deepcopy(report)
        if mutation == "omit":
            changed["items"].clear()
        elif mutation == "repeat":
            changed["items"] *= 2
        elif mutation == "completion":
            changed["items"][0]["completion"] = "三"
        elif mutation == "denominator":
            changed["scoring"]["normalized"]["overall"]["total"] = 0
        elif mutation == "protocol":
            changed["protocol"]["suite_sha256"] = "d" * 64
        else:
            changed["model"]["checkpoint_id"] = "e" * 32
        with pytest.raises(ValueError):
            _regrade(changed, cases, identity, digest, tokenizer)
