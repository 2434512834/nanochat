from dataclasses import replace

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import KVCache
from nanochat.gpt import GPT
from nanochat.model_config import RoPEConfig, bind_model_config
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rotary_growth_preserves_prefix_and_cached_decode(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = replace(small_config(make_tokenizer()), sequence_len=4, long_window=9, compute_dtype="float32",
                  position=RoPEConfig(base=80_000, initial_max_position=2, max_position_embeddings=9))
    model = GPT(cfg).to(device).eval()
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    old_cos, old_sin = model.cos.clone(), model.sin.clone()
    policy = resolve_context_policy(cfg, validation_mode=True, candidate_max_len=9)
    policy.check_sequence_len(9, model=model)
    assert model.cos.size(1) == 2
    with pytest.raises(ValueError, match="context limit"):
        resolve_context_policy(cfg).check_sequence_len(5, model=model)
    tokens = torch.arange(1, 10, device=device)[None]
    cache = KVCache(1, 1, 9, 32, 1, device, torch.float32, **model.kv_cache_options())
    with torch.inference_mode():
        logits = torch.cat([model(part, kv_cache=cache) for part in tokens.split((2, 2, 5), dim=1)], dim=1)
        torch.testing.assert_close(logits, model(tokens), rtol=1e-4, atol=2e-5)
    assert model.cos.size(1) == 9
    assert not model.cos.is_inference()
    assert torch.equal(model.cos[:, :2], old_cos)
    assert torch.equal(model.sin[:, :2], old_sin)
    model.train()
    model(tokens[:, :4], targets=tokens[:, 1:5]).backward()
    with pytest.raises(ValueError, match="configured limit 9"):
        model(torch.ones((1, 10), dtype=torch.long, device=device))


def test_mrope_explicit_positions_use_configured_capacity():
    cfg = replace(small_config(make_tokenizer()), sequence_len=8, compute_dtype="float32",
                  n_layer=4, qsa_budget=4, qsa_rope_type="mrope",
                  position=RoPEConfig(initial_max_position=2, max_position_embeddings=16))
    model = GPT(cfg).eval()
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    positions = torch.tensor([[[0, 0, 0], [3, 5, 9]]])
    tokens = torch.tensor([[1, 2]])
    with torch.no_grad():
        assert torch.isfinite(model(tokens, mrope_position_ids=positions)).all()
        assert model.cos.size(1) == 10
        positions[0, 1, 2] = 16
        with pytest.raises(ValueError, match="configured limit 16"):
            model(tokens, mrope_position_ids=positions)
        positions[0, 1, 2] = -1
        with pytest.raises(ValueError, match="nonnegative"):
            model(tokens, mrope_position_ids=positions)


def test_checkpoint_preserves_rope_config_and_recreates_initial_cache(tmp_path):
    tokenizer = make_tokenizer()
    position = RoPEConfig(base=87_000, initial_max_position=3, max_position_embeddings=12)
    cfg = replace(small_config(tokenizer), compute_dtype="float32", position=position)
    model = GPT(cfg)
    model.init_weights()
    model.grow_rotary_cache(10)
    save_checkpoint(tmp_path, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tokenizer)
    loaded, _, metadata = build_model(tmp_path, 0, torch.device("cpu"), "eval")
    assert loaded.config.position == position
    assert metadata["model_config"]["position"]["base"] == 87_000
    assert loaded.cos.size(1) == 3
    loaded.grow_rotary_cache(10)
    torch.testing.assert_close(loaded.cos, model.cos, rtol=0, atol=0)
    torch.testing.assert_close(loaded.sin, model.sin, rtol=0, atol=0)


def test_static_cache_requires_all_configured_positions_at_init():
    cfg = small_config(make_tokenizer())
    model = GPT(replace(cfg, position=RoPEConfig(dynamic_cache=False, max_position_embeddings=12)))
    assert model.cos.size(1) == 12
    with pytest.raises(ValueError, match="static caches"):
        GPT(replace(cfg, position=RoPEConfig(dynamic_cache=False, initial_max_position=8,
                                             max_position_embeddings=12)))


def test_dynamic_growth_only_computes_new_positions(monkeypatch):
    cfg = replace(small_config(make_tokenizer()), sequence_len=8,
                  position=RoPEConfig(initial_max_position=2, max_position_embeddings=16))
    model = GPT(cfg)
    original = model._precompute_rotary_embeddings
    calls = []

    def record(length, head_dim, *args, **kwargs):
        calls.append((kwargs.get("start", 0), length))
        return original(length, head_dim, *args, **kwargs)

    monkeypatch.setattr(model, "_precompute_rotary_embeddings", record)
    prefix = model.cos.clone(), model.sin.clone()
    model.grow_rotary_cache(3)
    model.grow_rotary_cache(9)
    assert calls == [(2, 4), (4, 9)]
    for table, previous in zip((model.cos, model.sin), prefix, strict=True):
        assert torch.equal(table[:, :2], previous)
