"""Compare CSA2's selected-score gradients with an explicit full-width mask."""
import pytest
import torch

from nanochat.attention import csa2
from nanochat.flash_attention import packed_document_attention_masks
from nanochat.gpt import GPTConfig


def _dense_bias(selections, starts, budget):
    # Reconstruct the previous scatter-to-history path from each selector's
    # actual scores. A second GEMM can change near-tied mixed-precision scores.
    scores, order = selections[0]
    n = scores.size(-1)
    pos = torch.arange(n)
    first = torch.where(starts, pos, 0).cummax(1).values
    offsets = pos - first.unsqueeze(-1)
    eligible = (offsets >= 0) & (offsets % 4 == 3) & (pos <= pos[:, None] - 4)
    assert torch.equal(scores.isfinite(), eligible)
    if len(selections) == 2:
        shortlist = order.sort(-1).values
        short, ranked = selections[1]
        assert torch.equal(short.isfinite(), eligible.gather(-1, shortlist))
        scores = torch.full_like(scores, -torch.inf).scatter(-1, shortlist, short)
        order = shortlist.gather(-1, ranked)
    selected = order[..., :budget]
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, selected, True) & scores.isfinite()
    proxy = scores.masked_fill(~keep, 0.)
    sparse = (proxy - proxy.detach()).masked_fill(~keep, -torch.inf)

    local = first + ((pos - first - 3).clamp_min(0) // 4) * 4
    visible = (pos >= local.unsqueeze(-1)) & (pos <= pos[:, None])
    raw = torch.zeros_like(scores).masked_fill(~visible, -torch.inf)
    recent = pos[:, None] - torch.arange(7)
    recent_ids = recent.clamp_min(0).expand(scores.size(0), -1, -1)
    ids = torch.cat((selected, recent_ids + n), -1)
    tail = raw.gather(-1, recent_ids).masked_fill(recent < 0, -torch.inf)
    return ids, torch.cat((sparse.gather(-1, selected), tail), -1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length,packed,learned", [
    (128, True, False), (129, False, False), (137, True, True), (513, True, False),
])
def test_compact_ste_matches_dense_history(monkeypatch, dtype, length, packed, learned):
    torch.manual_seed(53)
    cfg = GPTConfig(n_layer=3, n_embd=32, n_head=4, n_kv_head=4, sparse_budget=5,
                    attention_variant="csa2", csa_learned_pool=learned)
    full, reindex, reuse = [csa2.CompressedSparseAttention(cfg, i) for i in range(3)]
    starts = torch.zeros(2, length, dtype=torch.bool)
    starts[:, 0] = True
    if packed:
        starts[0, [7, 31, 32, 91]] = True
        starts[1, 17::47] = True
    window = (-1, 0)
    mask = packed_document_attention_masks(torch.arange(length), starts, [window])[window] if packed else None
    cos = torch.ones(1, length, 1, 4, dtype=dtype)
    x = torch.randn(2, length, 64, dtype=dtype)[..., ::2].requires_grad_()
    args = (x, (cos, torch.zeros_like(cos)), window, None, None, mask)
    shared, selections = {}, []
    select = csa2.stable_indices

    def record(scores, count):
        order = select(scores, count)
        selections.append((scores, order))
        return order

    shortlist = csa2._cached_shortlist

    def record_shortlist(scores, positions, count, *args):
        # The optimized sort sees fewer columns and runs without autograd.
        # Feed the reference the original, differentiable, full-width GEMM.
        result = shortlist(scores, positions, count, *args)
        assert selections[0][0].size(-1) < length
        first = torch.where(starts, positions, 0).cummax(1).values
        distance = positions - first.unsqueeze(-1)
        legal = (distance >= 0) & (distance % 4 == 3) & (positions <= positions[:, None] - 4)
        dense = scores.masked_fill(~legal, -torch.inf)
        selections[0] = (dense, select(dense, count))
        return result

    monkeypatch.setattr(csa2, "_cached_shortlist", record_shortlist)
    monkeypatch.setattr(csa2, "stable_indices", record)
    for layer in (full, reindex):
        out = layer(*args, shared=shared)
        bias = shared["compact"]
        expected_ids, expected = _dense_bias(selections, starts, cfg.sparse_budget)
        assert torch.equal(shared["ids"], expected_ids)
        torch.testing.assert_close(bias, expected.to(dtype), atol=0, rtol=0)
        assert ("mask" in shared) == (length <= 128)
        if layer is reindex:
            out = reuse(*args, shared=shared)
            assert shared["compact"] is bias
        loss = out.float().square().sum()
        upstream, query_grad = torch.autograd.grad(loss, (bias, layer.index_q.weight), retain_graph=True)
        inputs = [x, layer.index_q.weight, full.index_k.weight, full.kv.weight]
        if learned:
            inputs.append(full.pool.weight)
        actual = torch.autograd.grad(bias, inputs, upstream, retain_graph=True)
        reference = torch.autograd.grad(expected.to(dtype), inputs, upstream, retain_graph=True)
        torch.testing.assert_close(query_grad, reference[1], rtol=0, atol=0)
        for got, want in zip(actual, reference, strict=True):
            assert got.isfinite().all() and got.count_nonzero()
            torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_shortlist_backward_does_not_pin_full_scores():
    torch.manual_seed(37)
    length = 193
    cfg = GPTConfig(n_layer=3, n_embd=32, n_head=4, n_kv_head=4, sparse_budget=5,
                    attention_variant="csa2")
    layer = csa2.CompressedSparseAttention(cfg, 0)
    x = torch.randn(2, length, 32)
    cos = torch.ones(1, length, 1, 4)
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = layer(x, (cos, torch.zeros_like(cos)), (-1, 0), None, shared={})
    y.square().sum().backward()
    assert layer.index_q.weight.grad.count_nonzero()
    assert (2, length, length) not in saved
