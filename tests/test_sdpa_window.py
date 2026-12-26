"""Bottom-right SDPA windows, including stale history outside the visible union."""
import pytest
import torch
import torch.nn.functional as F

from nanochat.flash_attention import SDPA, flash_attn_func, flash_attn_with_kvcache


@pytest.mark.parametrize("query_len, key_len", [(9, 9), (4, 11), (8, 5)])
@pytest.mark.parametrize("causal, window", [
    (True, (-1, 0)), (True, (0, 0)), (True, (2, 3)), (True, (2, -1)),
    (False, (2, -1)), (False, (-1, 1)), (False, (2, 1)),
])
def test_sdpa_window_outputs_and_gradients(query_len, key_len, causal, window):
    rng = torch.Generator().manual_seed(71)
    q, k, v = [torch.randn(2, n, 2, 16, generator=rng)[..., ::2].requires_grad_()
               for n in (query_len, key_len, key_len)]
    delta = torch.arange(key_len - query_len, key_len)[:, None] - torch.arange(key_len)
    left, right = window
    allowed = torch.ones_like(delta, dtype=torch.bool)
    if causal:
        allowed &= delta >= 0
    if left >= 0:
        allowed &= delta <= left
    if right >= 0:
        allowed &= delta >= -right
    expected = F.scaled_dot_product_attention(
        *(x.transpose(1, 2) for x in (q, k, v)), attn_mask=allowed,
    ).transpose(1, 2)
    actual = flash_attn_func(q, k, v, causal=causal, window_size=window, backend=SDPA)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn(actual.shape, generator=rng)
    for got, ref in zip(torch.autograd.grad(actual, (q, k, v), dy),
                        torch.autograd.grad(expected, (q, k, v), dy)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("added,left", [(0, 0), (0, 3), (1, 3), (4, 0), (4, 3), (4, 12)])
@torch.inference_mode()
def test_cached_window_excludes_expired_kv(device, dtype, kv_heads, added, left, monkeypatch):
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    pos, size = 12, max(added, 1)
    end = pos + added
    first = max(0, end - size - left)
    gen = torch.Generator().manual_seed(39)
    q = torch.randn(2, size, 4, 16, generator=gen).to(device, dtype)
    k, v = torch.randn(2, 2, end, kv_heads, 16, generator=gen).to(device, dtype)
    kc = torch.full((2, 19, kv_heads, 16), torch.nan, device=device, dtype=dtype)
    vc = torch.full_like(kc, torch.inf)
    kc[:, first:pos] = k[:, first:pos]
    vc[:, first:pos] = v[:, first:pos]
    lengths = torch.full((2,), pos, device=device, dtype=torch.int32)
    expected = flash_attn_func(q, k[:, first:], v[:, first:], causal=True,
                               window_size=(left, 0), backend=SDPA)
    sdpa = F.scaled_dot_product_attention
    reads = []

    def trace(query, keys, values, **kwargs):
        reads.append((keys.size(-2), values.size(-2)))
        return sdpa(query, keys, values, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", trace)
    actual = flash_attn_with_kvcache(
        q, kc, vc, k[:, pos:] if added else None, v[:, pos:] if added else None,
        lengths, window_size=(left, 0), backend=SDPA,
    )
    assert reads == [(end - first, end - first)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert (lengths == pos).all()
    for cache, source, check in [(kc, k, torch.isnan), (vc, v, torch.isposinf)]:
        assert check(cache[:, :first]).all() and check(cache[:, end:]).all()
        assert torch.equal(cache[:, first:end], source[:, first:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_window_cache_cuda_graph_replay_on_side_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        rng = torch.Generator(device="cuda").manual_seed(71)
        q, k, v = torch.randn(3, 2, 8, 4, 32, generator=rng, device="cuda", dtype=torch.float16)
        kc, vc = torch.full((2, 2, 64, 4, 32), torch.nan, device="cuda", dtype=q.dtype)
        lengths = torch.full((2,), 48, device="cuda", dtype=torch.int32)
        kc[:, 40:48].normal_(generator=rng)
        vc[:, 40:48].normal_(generator=rng)

        def append():
            return flash_attn_with_kvcache(q, kc, vc, k, v, lengths, window_size=(8, 0),
                                           backend=SDPA, _validated_pos=48)

        for _ in range(3):
            append()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = append()
        for _ in range(2):
            v.normal_(generator=rng)
            graph.replay()
            expected = flash_attn_func(q, kc[:, 40:56], vc[:, 40:56], causal=True,
                                       window_size=(8, 0), backend=SDPA)
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
            assert torch.equal(vc[:, 48:56], v)
