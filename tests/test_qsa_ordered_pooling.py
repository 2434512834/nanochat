"""QSA must rank exactly the same group keys in packed and streaming mode."""
from types import SimpleNamespace

import pytest
import torch

from nanochat.attention.qsa import QwenSparseAttention
from nanochat.gpt import GPTConfig


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_qsa_packed_keys_match_cache_group_mean(monkeypatch, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA pooling")
    cfg = GPTConfig(sequence_len=513, vocab_size=32, n_layer=4, n_embd=64, n_head=4,
                    n_kv_head=4, qsa_budget=8, qsa_attention_backend="compact")
    layer = QwenSparseAttention(cfg, 3).to(device)
    generator = torch.Generator(device=device).manual_seed(17)
    ik = torch.randn(2, 513, 16, device=device, generator=generator).to(dtype)
    iq = torch.zeros(2, 513, 4, 16, device=device, dtype=dtype)
    cos = torch.ones(2, 513, 1, 8, device=device, dtype=dtype)
    sin = torch.zeros_like(cos)
    docs = (torch.arange(513, device=device)[None] >= torch.tensor([[5], [10]], device=device)).long()
    # Ties must be ordered by the first visible token, including an unfinished tail.
    ranked = []
    rank = layer._rank

    def capture(query, keys, first, *args):
        ranked.append((keys, first))
        return rank(query, keys, first, *args)

    monkeypatch.setattr(layer, "_rank", capture)
    blocks = layer._mask(iq, ik, cos, sin, (None, docs), compact=True, chunk_size=513)
    ids, bias = blocks[0]
    for batch, cut in enumerate((5, 10)):
        cache = SimpleNamespace(hybrid={}, pending_hybrid={})
        def part(tensor, lo, hi):
            return tensor[batch:batch + 1, lo:hi]
        layer._append_index(*[part(x, cut, cut + 3) for x in (ik, cos, sin)], cache, 0)
        cache.hybrid = cache.pending_hybrid
        streamed = layer._append_index(*[part(x, cut + 3, 513) for x in (ik, cos, sin)], cache, 3)
        keys, first = ranked[0]
        end = ik.size(1) - layer.group + 1
        expected_starts = torch.arange(cut, end, layer.group, device=device)
        in_document = (first[batch] >= cut) & (first[batch] < end)
        torch.testing.assert_close(first[batch, in_document], expected_starts, atol=0, rtol=0)
        packed = keys[batch:batch + 1, in_document]
        torch.testing.assert_close(packed, streamed, atol=0, rtol=0)
        for pos in (cut, cut + 3, cut + 8, cut + 14, 512):
            actual = ids[batch, pos, bias[batch, pos].isfinite()].tolist()
            tail = cut + (pos + 1 - cut) // 4 * 4
            assert actual == list(range(cut, min(cut + 8, tail))) + list(range(tail, pos + 1))


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_qsa_merged_tiles_preserve_repeated_key_gradients(kv_heads):
    cfg = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=kv_heads, qsa_budget=8)
    layer = QwenSparseAttention(cfg, 3)
    rng = torch.Generator().manual_seed(64)
    q, k, v = [torch.randn(2, 17, heads, 16, generator=rng, dtype=torch.float64, requires_grad=True)
               for heads in (4, kv_heads, kv_heads)]
    ids = torch.randint(5, (2, 17, 7), generator=rng)
    bias = torch.randn(ids.shape, generator=rng, dtype=q.dtype, requires_grad=True)
    parts = list(zip(ids.split(3, 1), bias.split(3, 1)))
    original = torch.cat([layer._attend_selected(u, k, v, i, b)
                          for u, (i, b) in zip(q.split(3, 1), parts)], 1)
    grouped = torch.cat([layer._attend_selected(u, k, v, i, b, tile=3)
                         for u, (i, b) in zip(q.split(12, 1), layer._merge_tiles(parts))], 1)
    torch.testing.assert_close(original, grouped, atol=1e-12, rtol=1e-12)
    grad = torch.randn(original.shape, generator=rng, dtype=q.dtype)
    expected = torch.autograd.grad(original, (q, k, v, bias), grad)
    actual = torch.autograd.grad(grouped, (q, k, v, bias), grad)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
