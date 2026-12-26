"""Adaptive routing must follow successful post-training optimizer updates."""
import json
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts import post_train, vision_chat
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


@pytest.mark.parametrize("frozen", [False, True])
def test_vision_update_preserves_frozen_text_and_clears_routes(tmp_path, monkeypatch, frozen):
    src = _source(tmp_path)
    model, tok, meta = build_model(src, 0, torch.device("cpu"), "train")
    text = {name: value.clone() for name, value in model.state_dict().items()}
    data = tmp_path / "pairs.jsonl"
    data.write_text(json.dumps(dict(image="sample", prompt="color?", response="red")), encoding="utf8")
    monkeypatch.setattr(vision_chat, "load_image", lambda path, size: torch.ones(3, size, size))
    args = SimpleNamespace(source_dir=src, output_dir=tmp_path / "vision", data=data,
                           image_size=16, patch_size=8, epochs=2, lr=.001,
                           freeze_text=frozen, max_video_frames=1)
    vision_chat.train(args, model, tok, meta)
    assert model.vision.patch.weight.grad.abs().sum() > 0
    _check_bias(model, 0 if frozen else 2)
    loaded, _, _ = build_model(args.output_dir, 2, torch.device("cpu"), "eval")
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), atol=0., rtol=0.)
    if frozen:
        for name, value in text.items():
            torch.testing.assert_close(loaded.state_dict()[name], value, atol=0., rtol=0.)
