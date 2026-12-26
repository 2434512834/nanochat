"""Formal single-card plans, response-only CE and held-out quality gates."""
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from eval import context_curriculum as ctx
from eval.promotion import improves
from experiments.text_skills.writing import review
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.recompute import configure_memory
from nanochat.training_routes.stage_options import stage_settings
from scripts import launch_text, reasoning_search
from test_checkpoint_manager import make_tokenizer
from test_quality_routes import DEVICES, model


def test_legacy_ampere_base_flags_match_current_parser():
    from scripts.training_cli import base_parser
    source = Path("runs/ampere_base.sh").read_text(encoding="utf8")
    launch = source.split("-m scripts.base_train", 1)[1].split("local final_step", 1)[0]
    options = set(re.findall(r"(?<!\S)--[a-z0-9-]+", launch))
    assert "--device-batch-size" in options
    assert options <= set(base_parser()._option_string_actions)


def test_shared_ampere_plan(tmp_path, capsys):
    checks = tmp_path/"checks.json"
    checks.write_text(json.dumps(dict(repeats=3, budget=16, min_binding=.5, min_retrieval=.8,
                                      min_understanding=.7, max_drop=.02)))
    plans = []
    for card in ("a100", "a800"):
        launch_text.main([card, "--plan", "--distill", "train", "validation", "4",
                          "--shared-ampere-plan", "--backbone=gqa-4", "--base-microbatch=4",
                          "--sft-microbatch=2", "--response-active-only", "--max-domain-drop=.03",
                          "--context-checks", str(checks), "--protect-first-answer"])
        plans.append(json.loads(capsys.readouterr().out))
    assert plans[0] == plans[1]
    spec = plans[0]
    args = {s["mode"]:s["args"] for s in spec["stages"]}
    assert "indexer" not in args and not any(a.startswith("--dsa-") for a in args["base"])
    assert "--attention=gqa-4" in args["base"]
    for name, batch in [("base", 4), ("sft", 2)]:
        assert args[name].count(f"--device-batch-size={batch}") == 1
        assert "--total-batch-size=262144" in args[name] and "--gpu-model=auto" in args[name]
    for name, flags in args.items():
        assert ("--response-active-only" in flags) == (name in {"cold_start", "distill"})
    assert all(g["max_domain_drop"] == .03 for g in spec["evaluations"])
    assert spec["self_improve"]["protect_first_answer"]
    assert spec["context_checks"]["min_binding"] == .5


@pytest.mark.parametrize("card,override", [
    ("rtx", "--shared-ampere-plan"), ("3090", "--backbone=gqa-4"),
    ("a100", "--base-microbatch=3"), ("a800", "--sft-microbatch=0"),
    ("a800", "--max-domain-drop=nan"), ("a100", "--gpu-model=a800"),
])
def test_reject_unsafe_plan(card, override):
    with pytest.raises(SystemExit) as exc:
        launch_text.main([card, "--plan", "--no-teacher", override])
    assert exc.value.code == 2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("targets", [[-100, 3, -100, 5, 6], [-100]*4+[2], [2, 3, 4, 5, 6]])
@pytest.mark.parametrize("chunk", [0, 2])
def test_response_ce_gradients_and_state(device, targets, chunk):
    torch.manual_seed(12)
    net = model(device)
    sample = [([1, 2, 3, 4, 5], targets)]
    args = SimpleNamespace(response_active_only=False)
    assert "response_active_only" not in stage_settings(args)
    loss = make_objective("distill", net, None, args, device)
    ref, _ = loss(sample)
    ref.backward()
    grads = {n: p.grad for n, p in net.named_parameters() if p.grad is not None}
    net.zero_grad(set_to_none=True)
    args.response_active_only = True
    args.recompute, args.loss_chunk_size = "off", chunk
    configure_memory(net, args)
    assert stage_settings(args)["response_active_only"]
    with patch.object(net.lm_head, "forward", wraps=net.lm_head.forward) as project:
        actual, _ = loss(sample, [tuple(torch.tensor([v], device=device) for v in sample[0])])
        widths = [c.args[0].numel() // c.args[0].size(-1) for c in project.call_args_list]
        count = sum(t != -100 for t in targets)
        assert widths == ([min(chunk, count-i) for i in range(0, count, chunk)] if chunk else [count])
    actual.backward()
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close({n:p.grad for n,p in net.named_parameters() if p.grad is not None},
                               grads, rtol=1e-5, atol=1e-6)
    assert net.lm_head.weight.grad.norm() > 0
    with pytest.raises(ValueError, match="no supervised"):
        loss([([3], [-100])])


def test_binding_requires_both_answers_and_normal_termination():
    tok = make_tokenizer()
    cfg = dict(repeats=1, budget=16, min_binding=.5, min_retrieval=1, min_understanding=1, max_drop=0)
    seed = "42:2048:binding:0"
    x, a, spans = ctx.probe(tok, 2048, 16, "binding", seed)
    y, b, other = ctx.probe(tok, 2048, 16, "binding", seed, swap=True)
    lo, hi = spans[1]
    assert spans == other and len(x) == len(y) == 2032 and a != b
    assert x[:lo] == y[:lo] and x[hi:] == y[hi:] and x[lo:hi] != y[lo:hi]
    expected = {}
    for kind in (*ctx.POSITIONS, "language"):
        ids, answer, _ = ctx.probe(tok, 2048, 16, kind, f"42:2048:{kind}:0")
        expected[tuple(ids)] = answer
    expected.update({tuple(x):a, tuple(y):b})
    def generate(ids, **kw):
        assert not kw["enable_tools"]
        return [ids + tok.encode(expected[tuple(ids)])], None, [{"finish_reason":stop if ids == y else "eos"}]
    for stop, score in [("eos", 1), ("length", 0)]:
        result = ctx.measure(SimpleNamespace(generate_batch=generate), tok, 2048, cfg)
        assert result["scores"]["binding"] == score
        assert ctx.judge({"2048":result}, {}, cfg) == ([] if score else ["2048:binding"])
    for bad in [None, {}, dict(sequences=0,full_length_sequences=0), dict(sequences=2,full_length_sequences=3)]:
        with pytest.raises(ValueError):
            ctx.check_exposure(bad, .1, [])
    failures = []
    ctx.check_exposure(dict(sequences=10,full_length_sequences=2), .3, failures)
    assert failures == ["insufficient_full_length_training"]


def test_repair_cannot_hide_worse_first_answer():
    rows = [dict(prompt="复制甲", answer="甲", verifier="exact", domain=d) for d in ("copy", "logic")]
    def prediction(first, final):
        return dict(first=first, answer=final, attempts=1, tokens=3)
    old = reasoning_search.evaluate(rows, [prediction("甲","甲"), prediction("乙","乙")])
    new = reasoning_search.evaluate(rows, [prediction("乙","甲"), prediction("甲","甲")])
    assert improves(new, old)
    assert not improves(new, old, protect_first_answer=True)
    del new["first_domains"]
    with pytest.raises(ValueError, match="first-answer"):
        improves(new, old, protect_first_answer=True)


def test_writing_review_vetoes_truncation(tmp_path):
    dev, _ = review.validate()
    paths = [tmp_path/"old", tmp_path/"new"]
    for path, stop in zip(paths, ["assistant_end", "length"]):
        review.write(path, [dict(id=k, answer="答复", stop=stop) for k in dev])
    folder = tmp_path/"review"
    review.create(paths, 1, folder)
    sheet = review.read(folder/"review.jsonl")
    key = folder/"private.jsonl"
    for row in sheet:
        for side in "AB":
            row[side].update({"pass":True,"evidence":"test","scores":dict.fromkeys(review.DIMS, 1)})
    review.write(tmp_path/"bad", sheet)
    with pytest.raises(ValueError, match="incomplete"):
        review.score(tmp_path/"bad", key)
    for row, private in zip(sheet, review.read(key), strict=True):
        row["AB"[1-private["A_index"]]]["pass"] = False
    review.write(tmp_path/"good", sheet)
    result = review.score(tmp_path/"good", key)
    assert result["hard_regressions"] == sorted(dev)
    assert result["dimension_totals_with_failures_zeroed"][0]["logic"] == len(dev)
