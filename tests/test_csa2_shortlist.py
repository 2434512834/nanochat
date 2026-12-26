"""Stable CSA2 candidate order must include the same masked padding slots."""
import pytest
import torch

from nanochat.attention import csa2
from nanochat.engine import KVCache
from nanochat.gpt import GPTConfig
from csa2_test_helpers import assert_shortlist_matches_reference


@pytest.mark.parametrize("length,count,queries", [
    (129, 4, 129), (130, 6, 16), (131, 8, 1), (132, 64, 132),
    (255, 126, 31), (256, 128, 256), (257, 128, 1), (4096, 128, 37),
    (8193, 64, 3),
])
def test_shortlist_matches_stable_order_and_validity(length, count, queries):
    pos = torch.arange(length)
    gen = torch.Generator().manual_seed(471)
    scores = torch.randint(-2, 3, (2, queries, 2 * length), generator=gen).float()[..., ::2]
    scores[0, 0] = -torch.inf
    scores[1, 0] = -0.
    scores[1, -1, 3::12] = torch.inf
    if length <= 256:
        scores[1, -1, 15] = torch.nan
    masked = scores.masked_fill(~((pos % 4 == 3) & (pos[-queries:, None] - pos >= 4)), -torch.inf)
    actual = csa2._cached_shortlist(scores, pos, count)
    assert_shortlist_matches_reference(actual, masked, count)


@pytest.fixture
def sort_widths(monkeypatch):
    widths = []
    select = csa2.stable_indices

    def record(scores, count):
        widths.append(scores.size(-1))
        return select(scores, count)

    monkeypatch.setattr(csa2, "stable_indices", record)
    return widths


@pytest.mark.parametrize("length,budget,shortened", [
    (128, 2, False), (129, 40, False), (256, 2, True), (257, 2, False),
])
@torch.inference_mode()
def test_cached_sort_dispatch_preserves_selector_boundaries(sort_widths, length, budget, shortened):
    cfg = GPTConfig(n_layer=3, n_head=4, n_kv_head=4, n_embd=32, sparse_budget=budget,
                    attention_variant="csa2")
    layer = csa2.CompressedSparseAttention(cfg, 0).eval()
    cache = KVCache(1, 4, length, 8, 3, "cpu", torch.float32, kv_layers=(0,))
    cache.advance(length - 1)
    tables = torch.ones(1, 1, 1, 4), torch.zeros(1, 1, 1, 4)
    layer(torch.ones(1, 1, 32), tables, (-1, 0), cache, _validated_pos=length - 1, shared={})
    assert (sort_widths[0] < length) == shortened


@pytest.mark.parametrize("dtype,length,dim,channels", [
    (torch.bfloat16, 129, 16, [13, 10, 15]),
    (torch.float16, 130, 64, [33, 8, 43]),
])
@torch.inference_mode()
def test_near_ties_use_original_score_matrix(sort_widths, dtype, length, dim, channels):
    # Cancellation in these channels puts two keys at the Top-2 boundary.
    # Changing GEMM width can round one of those scores to zero.
    cfg = GPTConfig(n_layer=3, n_head=4, n_kv_head=4, n_embd=4 * dim, sparse_budget=2,
                    attention_variant="csa2")
    torch.manual_seed(25)
    layer = csa2.CompressedSparseAttention(cfg, 0)
    for projection, start in ((layer.index_k, 0), (layer.index_q, 0), (layer.kv, dim)):
        projection.weight.zero_()
        projection.weight[:dim, start:start + dim].copy_(torch.eye(dim))
    layer.kv.weight[dim:, 2 * dim:3 * dim].copy_(torch.eye(dim))
    k = torch.full((1, length, dim), -1., dtype=dtype)
    k[:, :12] = 0
    k[:, :4, channels] = torch.tensor([1., -1., 2**-22], dtype=dtype)
    k[:, 4:8, channels[-1]] = 2**-22
    k[:, 8:12, 0] = 1
    x = torch.randn(1, 128, 4 * dim, dtype=dtype)
    x[..., :dim] = 1
    x[..., channels[:2]] = 16
    x[..., dim:2 * dim] = k[:, -128:]
    cos = torch.ones(1, 128, 1, dim // 2, dtype=dtype)

    def run(training):
        cache = KVCache(1, 4, length, dim, 3, "cpu", dtype, kv_layers=(0,))
        start = length - x.size(1)
        cache.k_cache[0, :, :start, 0].copy_(k[:, :start])
        cache.advance(start)
        shared = {}
        y = layer.train(training)(x, (cos, torch.zeros_like(cos)), (-1, 0), cache,
                                  _validated_pos=start, shared=shared)
        return y, shared["shortlist"], shared["ids"], shared["compact"]

    expected = run(True)
    actual = run(False)
    assert sort_widths[0] == length and sort_widths[1] < length
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
