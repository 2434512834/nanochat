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
    assert sum(row["counts"]) == row["tokens"] * 2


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


def test_strict_promotion():
    assert not assess([dict(min_accuracy=.2, max_drop=.05)], [.82],
                      dict(scores=[.86], best_scores=[.90]))
    cfg = dict(type="fixed", floor=.8, confidence_z=1.96, min_samples=3, max_regression=.1)
    assert not decide({"example":cfg}, {"example":dict(score=1., total=3)})["passed"]
    assert decide({"example":cfg}, {"example":dict(score=1., total=300)})["passed"]
