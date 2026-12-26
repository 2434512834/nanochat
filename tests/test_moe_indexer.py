"""Joint indexer training uses eval kernels, but LM updates still own route counts."""
from dataclasses import replace
import sys

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.experts import SparseExperts
from scripts import indexer_train
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_indexer_router_bias(tmp_path, monkeypatch, joint, replay):
    torch.manual_seed(13)
    tok = make_tokenizer()
    cfg = replace(small_config(tok), dsa_top_k=2, compute_dtype="float32",
                  experts=4, router_bias_rate=.01)
    source = GPT(cfg)
    source.init_weights()
    mlp = source.transformer.h[0].mlp
    torch.nn.init.zeros_(mlp.router.weight)
    torch.nn.init.normal_(mlp.experts[0].c_proj.weight, std=.02)
    mlp.route_bias[0] = .125  # Ensure a unique winner for both updates.
    src, dst = tmp_path / "original", tmp_path / "trained"
    save_checkpoint(src, 1, source.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    data = tmp_path / "data"
    data.write_text('{"text":"abcdefgh"}\n{"text":"mnopqrst"}\n')
    args = ["indexer", "--source-dir", str(src), "--source-step", "1", "--data", str(data),
            "--output-dir", str(dst), "--lm-weight", ".2" if joint else "0"]
    if replay:
        (tmp_path / "past").write_text('{"text":"12345678"}')
        (tmp_path / "held").write_text('{"text":"87654321"}')
        plan = tmp_path / "continual.json"
        plan.write_text('{"domains":{"numbers":{"train":"past","validation":"held"}}}')
        args.extend(["--continual-config", str(plan)])

    counts = []
    record = SparseExperts._record

    def observe(layer, grad, load):
        assert not layer.training
        counts.append(load.tolist())
        return record(layer, grad, load)

    monkeypatch.setattr(SparseExperts, "_record", observe)
    monkeypatch.setattr(sys, "argv", args)
    indexer_train.run()

    trained, _, _ = build_model(dst, 2, torch.device("cpu"), "eval")
    updated = trained.transformer.h[0].mlp
    assert source.state_dict().keys() == trained.state_dict().keys()
    assert torch.equal(mlp.router.weight, updated.router.weight) == (not joint)
    delta = torch.tensor([-.015, .005, .005, .005])
    torch.testing.assert_close(updated.route_bias, mlp.route_bias + (2 if joint else 0) * delta)
    expected = [[7, 0, 0, 0]]
    if replay:
        expected.append([8, 0, 0, 0])
    assert counts == (expected * 2 if joint else [])
    # A separately loaded eval model must not collect counts even with gradients.
    updated(torch.ones(1, 1, cfg.n_embd, requires_grad=True)).sum().backward()
    assert updated.pending_counts is None

