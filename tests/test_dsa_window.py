"""Sliding-window DSA must not select, project, or gather expired cache entries."""
import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("length", [1, 4])
@torch.inference_mode()
def test_dsa_sliding_window_excludes_expired_history(device, latent, length, monkeypatch):
    torch.manual_seed(57)
    config = GPTConfig(n_layer=2, n_embd=32, n_head=4, n_kv_head=4, vocab_size=64,
                       sequence_len=16, window_pattern="SL", short_window=2,
                       dsa_top_k=8, dsa_mla=latent, compute_dtype="float32")
    model = GPT(config).to(device).eval()
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    for block in model.transformer.h:
        block.attn.c_proj.weight.normal_(std=0.1)

    def cache():
        return KVCache(1, 4, 16, 8, 2, device, torch.float32, **model.kv_cache_options())

    clean, poisoned = cache(), cache()
    prompt = torch.arange(3, 16, device=device)[None]
    model(prompt[:, :8], kv_cache=clean, logits_mode="none")
    poisoned.prefill(clean)
    expired = 8 - config.short_window
    k, v = poisoned.get_layer_cache(0)
    k[:, :expired] = torch.nan
    v[:, :expired] = torch.inf
    if latent:
        poisoned.hybrid[0][0][:, :expired] = torch.nan
    layer = model.transformer.h[0].attn
    gather, select = layer._gather, layer._select
    reads = []

    def trace_selection(iq, ik, weights, visible):
        reads.append(ik.size(1))
        return select(iq, ik, weights, visible)

    def trace_gather(q, k, v, ids, scores):
        reads.extend((k.size(1), v.size(1)))
        return gather(q, k, v, ids, scores)

    monkeypatch.setattr(layer, "_select", trace_selection)
    monkeypatch.setattr(layer, "_gather", trace_gather)
    for part in (prompt[:, 8:8 + length], prompt[:, 8 + length:9 + length]):
        expected = model(part, kv_cache=clean)
        actual = model(part, kv_cache=poisoned)
        assert expected.isfinite().all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert reads[-3:] == [part.size(1) + config.short_window] * 3
    assert k[:, :expired].isnan().all() and v[:, :expired].isposinf().all()
