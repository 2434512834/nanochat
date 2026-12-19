from types import SimpleNamespace
import json
from pathlib import Path

import torch

from eval.capabilities import decide
from eval.promotion import assess
from nanochat.gpt import GPT
from nanochat.rollout import specification, sample_group
from scripts.moe_diagnostics import diagnose
from scripts.scaling_law import plan
from scripts.training_cli import base_parser
from test_checkpoint_manager import make_tokenizer, small_config


def test_nine_plans():
    jobs = list(plan(json.loads(Path("runs/attention_ablation.json").read_text()), True))
    assert len(jobs) == 9
    for name, flags in jobs:
        assert base_parser().parse_args(flags).ngram_buckets == 0


def test_diagnostic():
    tok = make_tokenizer()
    config = small_config(tok)
    config.experts = 4
    config.expert_top_k = 2
    config.compute_dtype = "float32"
    m = GPT(config)
    m.init_weights()
    m.configure_attention_backend("cpu", "auto")
    report = diagnose(m, tok, [{"text":"abcdef", "domain":"test"}])
    row = next(iter(report["test"].values()))
    grads = diagnose(m, tok, [{"text":"abcdef"}], gradients=True)
    assert len(next(iter(grads["all"].values()))["gradient_l2"]) == 4
    assert all(p.grad is None for p in m.parameters())
    assert sum(row["counts"]) == row["tokens"] * 2
    assert all(v == (1.0 if n else None) for v, n in zip(row["domain_lift"], row["counts"]))


def test_moe_recipe():
    jobs = list(plan(json.loads(Path("runs/moe_residual_ablation.json").read_text()), True))
    assert len(jobs) == 6
    for _, flags in jobs:
        args = base_parser().parse_args(flags)
        assert args.experts == 64 and args.expert_top_k == 4 and args.shared_expert
        assert not (args.router_balance and args.router_bias_rate)
        assert args.ngram_buckets == 0


def test_interactive():
    tok = make_tokenizer()
    gold = '["direct"]'
    env = dict(initial="home", goal="end", max_steps=3, interactive=True,
               transitions={"home":{"direct":"end","left":"other"}, "other":{"right":"end"}})
    spec = specification(dict(environment=env, prompt="finish"), "agent", gold)
    from nanochat.rollout.trajectories import verified_episode
    result = verified_episode("finish", [], lambda msgs, i: ["left", "right"][i], "agent", gold, env)
    assert [m["content"] for m in result] == ["finish", "left", "other", "right"]
    prefix = tok.render_next_turn("finish")
    end = tok.encode_special("<|assistant_end|>")
    ex = ((prefix + tok.encode(gold), [-100]*(len(prefix)-1) + tok.encode(gold) + [end]),)
    for path, expected in [(["direct"], 1), (["bad","left","right"], 1), (["bad"]*3, 0)]:
        choices = iter(path)
        def generate(*a, **kw):
            return tok.encode(next(choices)) + [end]
        result = sample_group(SimpleNamespace(generate=generate), tok, ex, None, 256,
                              SimpleNamespace(reply_budget=32), None, True, {tuple(prefix):spec})
        assert result[0][1] == expected
    choices = iter(["left"])
    result = sample_group(SimpleNamespace(generate=generate), tok, ex, None, 256,
                          SimpleNamespace(reply_budget=32, episode_budget=len(tok.encode("left"))+1),
                          None, True, {tuple(prefix):spec}, audit=True)
    assert result[0][1] == 0 and result[0][3] == "budget"


def test_strict_promotion():
    assert not assess([dict(min_accuracy=.2, max_drop=.05)], [.82],
                      dict(scores=[.86], best_scores=[.90]))
    cfg = dict(type="fixed", floor=.8, confidence_z=1.96, min_samples=3, max_regression=.1)
    assert not decide({"example":cfg}, {"example":dict(score=1., total=3)})["passed"]
    assert decide({"example":cfg}, {"example":dict(score=1., total=300)})["passed"]


def test_on_policy_candidates(tmp_path, monkeypatch):
    import sys
    from nanochat.checkpoint_manager import save_checkpoint, build_model
    from nanochat.model_config import bind_model_config
    from scripts.stage_train import main

    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len = 64
    cfg.compute_dtype = "float32"
    for seed, folder in enumerate(["src", "teacher"]):
        torch.manual_seed(seed)
        model = GPT(cfg)
        model.init_weights()
        save_checkpoint(tmp_path/folder, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    for split in ["train", "validation"]:
        (tmp_path/split).write_text(json.dumps(dict(prompt=split, response="hello", teacher="sample")))
    generated = []
    def generate(*a, **kwargs):
        generated.append(kwargs["seed"])
        return iter(tok.encode("a" if len(generated) == 1 else "bb") + [tok.encode_special("<|assistant_end|>")])
    monkeypatch.setattr(GPT, "generate", generate)
    monkeypatch.setattr(sys, "argv", ["distill", "--source-dir", str(tmp_path/"src"), "--source-step=0",
        "--teacher-dir", str(tmp_path/"teacher"), "--teacher-step=0", "--train", str(tmp_path/"train"),
        "--validation", str(tmp_path/"validation"), "--output-dir", str(tmp_path/"dst"), "--steps=1",
        "--device=cpu", "--on-policy-fraction=1", "--soft-weight=1", "--student-candidates=2"])
    main("distill")
    assert len(generated) == 2
    build_model(tmp_path/"dst", 1, torch.device("cpu"), "eval")


def test_phase_and_retry(tmp_path, monkeypatch):
    from scripts.training_cli import lr_phases, phase_multiplier
    from nanochat.rollout.service import RemotePolicy
    from nanochat.rewards import score
    points = lr_phases("[[0,0.2],[0.5,1],[1,0]]")
    import pytest
    assert [phase_multiplier(points,i,5) for i in range(5)] == pytest.approx([.2,.6,1.,.5,0.])
    remote = RemotePolicy(tmp_path, 1, 20, 1, retries=1)
    calls = []
    def request(*args):
        calls.append(args)
        if len(calls) == 1:
            raise TimeoutError
        return iter([2])
    monkeypatch.setattr(remote, "request", request)
    assert list(remote.generate([1], 2, temperature=1., seed=3)) == [2]
    assert calls[0] == calls[1]
    assert score("numeric_strict", "", "1.00", "1", {}) == 1
    assert not score("numeric_strict", "", "0 or 1", "1", {})


def test_dynamic_budget():
    from nanochat.attention.dsa import DeepSeekSparseAttention
    from nanochat.model_config import bind_model_config, parse_model_config
    cfg = small_config(make_tokenizer())
    cfg.dsa_top_k, cfg.dsa_score_gap = 3, .5
    layer = DeepSeekSparseAttention(parse_model_config(bind_model_config(cfg)), 0)
    scores = torch.tensor([[3.,2.,1.],[2.,1.5,1.4]])
    assert layer.prune(scores).isfinite().sum(-1).tolist() == [1,2]
