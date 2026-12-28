"""Adaptive routing must follow successful post-training optimizer updates."""
import json

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts import post_train
from test_checkpoint_manager import make_tokenizer, small_config


def _source(tmp_path):
    torch.manual_seed(5)
    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 32
    config.compute_dtype = "float32"
    config.experts = 4
    config.router_bias_rate = .01
    model = GPT(config)
    model.init_weights()
    block = model.transformer.h[0]
    torch.nn.init.normal_(block.attn.c_proj.weight, std=.04)
    # Fix the winning expert without relying on the device's top-k tie order.
    torch.nn.init.zeros_(block.mlp.router.weight)
    block.mlp.route_bias[0] = .125
    src = tmp_path / "text"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    return src


def _check_bias(model, updates):
    layer = model.transformer.h[0].mlp
    assert layer.pending_counts is None
    expected = torch.tensor([.125, 0., 0., 0.]) + updates * torch.tensor([-.015, .005, .005, .005])
    torch.testing.assert_close(layer.route_bias, expected)


@pytest.mark.parametrize("kind", ["cpt", "kd", "dpo"])
def test_post_update_commits_bias_before_save_and_resume(tmp_path, kind):
    src = _source(tmp_path)
    out = tmp_path / kind
    args = ["--source", str(src), "--source-step", "0", "--output", str(out),
            "--steps", "2", "--save-every", "1", "--device", "cpu"]
    for split in ("train", "valid", "general"):
        row = dict(text=split[0] + "xxxxxxxxxx", prompt=split[0], teacher="tiny",
                   response="xxxx", chosen="xxxx", rejected="yyyy")
        path = tmp_path / split
        path.write_text(json.dumps(row), encoding="utf8")
        args.extend(["--" + split, str(path)])
    post_train.run(kind, args)
    first, _, _ = build_model(tmp_path / "stage_work" / kind, 1, torch.device("cpu"), "eval")
    final, _, _ = build_model(out, 2, torch.device("cpu"), "eval")
    _check_bias(first, 1)
    _check_bias(final, 2)
    out.rename(tmp_path / "continuous")
    post_train.run(kind, args + ["--resume", "1"])
    resumed, _, _ = build_model(out, 2, torch.device("cpu"), "eval")
    torch.testing.assert_close(resumed.state_dict(), final.state_dict(), atol=0., rtol=0.)
