"""Latent windows and compact group bias at cached and packed boundaries."""
import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.qsa import QwenSparseAttention
from nanochat.engine import KVCache
from nanochat.mla import MultiHeadLatentAttention
from nanochat.model_config import GPTConfig


@pytest.mark.parametrize("offset,left", [(0, 2), (5, -1), (5, 0), (5, 3), (5, 7), (5, 8)])
@torch.inference_mode()
def test_latent_chunk_uses_only_visible_cache_and_lower_right_mask(offset, left, monkeypatch):
    torch.manual_seed(86)
    cfg = GPTConfig(n_head=4, n_kv_head=4, n_embd=32, use_mla=True)
    layer = MultiHeadLatentAttention(cfg, 0).eval()
    cache = KVCache(2, 4, 12, 8, 1, "cpu", torch.float32, latent=True)
    start = max(0, offset - left) if left >= 0 else 0
    end = offset + 4
    for tensor in cache.get_layer_cache(0):
        tensor.fill_(torch.nan)
        tensor[:, start:offset].normal_()
    cache.advance(offset)
    sdpa = F.scaled_dot_product_attention
    masks = []

    def capture(q, k, v, **kwargs):
        assert not kwargs["is_causal"] and k.size(-2) == v.size(-2) == end - start
        assert k.isfinite().all() and v.isfinite().all()
        masks.append(kwargs["attn_mask"])
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", capture)
    angles = torch.randn(1, 4, 1, 4)
    y = layer(torch.randn(2, 4, 32), (angles.cos(), angles.sin()), (left, 0), cache)
    assert y.isfinite().all() and len(masks) == 1
    delta = torch.arange(offset, end)[:, None] - torch.arange(start, end)
    expected = delta >= 0 if left < 0 else (delta >= 0) & (delta <= left)
    assert torch.equal(masks[0], expected)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("reference_graph", [False, True])
def test_compact_qsa_preserves_group_ids_tail_and_score_gradients(packed, reference_graph):
    cfg = GPTConfig(n_head=4, n_kv_head=4, n_embd=32, n_layer=4, qsa_budget=8,
                    text_profile="qwen4" if reference_graph else "native",
                    attention_layout="grouped-qsa" if reference_graph else "standard",
                    qsa_reference_graph=reference_graph)
    layer = QwenSparseAttention(cfg, 3)
    first = torch.tensor([[0, 4, 8], [1, 5, 9]])[:2 if packed else 1]
    scores = torch.tensor([[[1., 1., -torch.inf], [torch.inf, 2., 3.]],
                           [[0., torch.nan, -1.], [2., 4., -torch.inf]]], requires_grad=True)
    chosen = torch.tensor([[[1, 0, 2], [0, 1, 2]], [[1, 2, 0], [2, 0, 1]]])[..., :2]
    assert not chosen.is_contiguous()
    positions = torch.tensor([8, 9])
    tail = first.expand(2, -1)[:, -1:].expand(-1, 2)
    args = (scores, chosen, first, tail, positions, 10)
    ids, bias = layer._compact_indices(*args)
    with torch.inference_mode():
        infer_ids, infer_bias = layer._compact_indices(*args)
    base = first.expand(2, -1)[torch.arange(2)[:, None, None], chosen]
    tokens = (base.unsqueeze(-1) + torch.arange(4)).flatten(-2)
    suffix = tail.unsqueeze(-1) + torch.arange(3)
    expected_ids = torch.cat((tokens, suffix), -1).clamp_max(9)
    valid = scores.gather(-1, chosen).isfinite()
    visible = torch.cat((valid.repeat_interleave(4, -1), suffix <= positions[:, None]), -1)
    expected_bias = torch.zeros_like(bias).masked_fill_(~visible, -torch.inf)
    assert torch.equal(ids, expected_ids) and torch.equal(infer_ids, expected_ids)
    assert torch.equal(bias, expected_bias) and torch.equal(infer_bias, expected_bias)
    assert bias.requires_grad == (not reference_graph) and not infer_bias.requires_grad
    if not reference_graph:
        seed = torch.arange(bias.numel(), dtype=bias.dtype).view_as(bias)
        groups = seed[..., :8].unflatten(-1, (2, 4)).sum(-1)
        expected = torch.zeros_like(scores).scatter_(-1, chosen, groups.masked_fill(~valid, 0))
        assert torch.equal(torch.autograd.grad(bias, scores, seed)[0], expected)
