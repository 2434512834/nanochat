from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from nanochat import checkpoint_manager
from nanochat.gpt import GPT, GPTConfig


@pytest.mark.parametrize("device_type", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_build_model_assigns_legacy_checkpoint_without_initializing_weights(tmp_path, monkeypatch, device_type):
    config = GPTConfig(sequence_len=8, vocab_size=64, n_layer=1, n_head=1, n_kv_head=1, n_embd=32, window_pattern="L")
    with torch.device(device_type):
        reference = GPT(config)
    device = reference.get_device()
    weights = reference.state_dict()
    weights.pop("resid_lambdas")
    weights.pop("x0_lambdas")
    weights["transformer.wte.weight"] = weights["transformer.wte.weight"].bfloat16()
    legacy_weights = {f"_orig_mod.{key}": value for key, value in weights.items()}
    legacy_config = asdict(config)
    legacy_config.pop("window_pattern")
    checkpoint_manager.save_checkpoint(tmp_path, 1, legacy_weights, None, {"model_config": legacy_config})
    tokenizer = SimpleNamespace(get_vocab_size=lambda: config.vocab_size)
    monkeypatch.setattr(checkpoint_manager, "get_tokenizer", lambda: tokenizer)

    def unexpected_initialization(*args, **kwargs):
        pytest.fail("Loading a checkpoint must not allocate or initialize fresh model weights")

    monkeypatch.setattr(GPT, "to_empty", unexpected_initialization)
    monkeypatch.setattr(GPT, "init_weights", unexpected_initialization)
    model, _, _ = checkpoint_manager.build_model(tmp_path, 1, device, phase="eval")

    assert not model.training
    assert model.config.window_pattern == "L"
    embedding = weights["transformer.wte.weight"]
    torch.testing.assert_close(model.transformer.wte.weight, embedding.float() if device_type == "cpu" else embedding)
    torch.testing.assert_close(model.resid_lambdas, torch.ones_like(reference.resid_lambdas))
    torch.testing.assert_close(model.x0_lambdas, torch.zeros_like(reference.x0_lambdas))
    torch.testing.assert_close(model.cos, reference.cos, atol=0, rtol=0)
    torch.testing.assert_close(model.sin, reference.sin, atol=0, rtol=0)
    assert {"cos", "sin"}.isdisjoint(model.state_dict())
