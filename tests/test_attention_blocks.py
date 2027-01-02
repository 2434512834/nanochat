import math

import pytest
import torch
from torch.nn import functional as F

from nanochat.attention import blocks
from nanochat.attention.blocks import (
    DeepSeekV4Attention,
    HierarchicalAttention,
    MiniMaxSparseAttention,
    MoBA,
    NativeSparseAttention,
)
from nanochat.gpt import GPTConfig


def _config():
    return GPTConfig(n_head=4, n_kv_head=2, n_embd=32, sequence_len=16,
                     attention_block_size=2, sparse_budget=2, short_window=1)


def _heads(numbers, heads):
    values = torch.tensor(numbers, dtype=torch.float32).view(1, -1, 1, 1)
    return F.pad(values.expand(-1, -1, heads, -1), (0, 7))


def _inputs(keys, values, query=1.0):
    length = len(keys)
    x = torch.zeros(1, length, 32)
    q = _heads([query] * length, 4)
    k, v = _heads(keys, 2), _heads(values, 2)
    positions = torch.arange(length).unsqueeze(0)
    visible = torch.ones(1, length, length, dtype=torch.bool).tril()
    return x, q, k, v, positions, visible


def _scalar_attention(query, keys, values):
    scores = query * torch.as_tensor(keys) / math.sqrt(8)
    return (scores.softmax(0) * torch.as_tensor(values)).sum()


@pytest.mark.parametrize(("architecture", "positive_indices"), [(MoBA, [2, 3, 8]),
                                                                   (MiniMaxSparseAttention, [0, 1, 8])])
@torch.inference_mode()
def test_block_mean_and_index_max_choose_different_visible_support(architecture, positive_indices):
    model = architecture(_config(), 0)
    keys = [0.0, 4.0, 3.0, 3.0, 0.0, 0.0, -1.0, -2.0, 0.0, 90.0]
    values = [1.0, 7.0, 3.0, 8.0, 5.0, 2.0, 4.0, 6.0, 9.0, 100.0]
    x, q, k, v, positions, visible = _inputs(keys, values)
    q[:, :, 2:] *= -1
    if architecture is MiniMaxSparseAttention:
        # The shared index key follows the scalar K. Each KV group has its
        # own index query and the same causal budget as the main readout.
        model.index_q.weight.zero_()
        model.index_q.weight[0, 0] = 1
        model.index_q.weight[8, 0] = -1
        model.index_k.weight.zero_()
        model.index_k.weight[0, 0] = 1
        model.index_output.weight.zero_()
        x[..., 0] = 1
    result = model.attend(x, q, k, v, positions, visible)
    negative_indices = [6, 7, 8]
    positive = _scalar_attention(1.0, [keys[i] for i in positive_indices], [values[i] for i in positive_indices])
    negative = _scalar_attention(-1.0, [keys[i] for i in negative_indices], [values[i] for i in negative_indices])
    torch.testing.assert_close(result[0, 8, :, 0], torch.stack((positive, positive, negative, negative)))


@torch.inference_mode()
def test_nsa_combines_three_independently_normalized_reads():
    model = NativeSparseAttention(_config(), 0)
    keys = torch.tensor([-2., -1., 1., 2., 3., 4., 5.])
    values = torch.tensor([1., 3., 2., 6., 7., 8., 9.])
    x, q, k, v, positions, visible = _inputs(keys.tolist(), values.tolist())
    for projection in (model.compress_k, model.compress_v):
        projection.weight.zero_()
        projection.weight[0, [0, 8]] = 0.5
    model.local_k.weight.copy_(torch.eye(8))
    model.local_v.weight.copy_(torch.eye(8))
    model.branch_gate.weight.zero_()
    gate_logits = torch.tensor([-0.4, 0.6, 1.2])
    model.branch_gate.weight[:, 0] = gate_logits.repeat(4)
    x[..., 0] = 1
    compressed_keys = F.silu(keys[:6].view(3, 2).mean(1))
    compressed_values = F.silu(values[:6].view(3, 2).mean(1))
    expected = torch.stack((
        _scalar_attention(1.0, compressed_keys, compressed_values),
        _scalar_attention(1.0, keys[2:6], values[2:6]),
        _scalar_attention(1.0, keys[-2:], values[-2:]),
    )).dot(gate_logits.sigmoid())
    result = model.attend(x, q, k, v, positions, visible)
    torch.testing.assert_close(result[0, -1, :, 0], expected.expand(4))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or torch.cuda.get_device_capability()[0] < 8, reason="Indexed readout requires NVIDIA SM80+")
@pytest.mark.parametrize("architecture", [MoBA, NativeSparseAttention])
@pytest.mark.parametrize("packed", [False, True])
def test_indexed_block_readout_matches_dense_outputs_and_gradients(monkeypatch, architecture, packed):
    torch.manual_seed(49)
    length = 1025
    layer = architecture(_config(), 0).cuda()
    batch, heads, kv_heads, dim = 2, 4, 2, 8
    x = torch.randn(batch, length, heads * dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v = (torch.randn(batch, length, h, dim, device="cuda", dtype=x.dtype, requires_grad=True)
               for h in (heads, kv_heads, kv_heads))
    columns = torch.arange(length, device="cuda")
    documents = None
    if packed:
        breaks = torch.tensor([[7], [49]], device="cuda")
        segments = (columns >= breaks).int() + (columns >= breaks + 53).int()
        documents = columns, segments, -1
    positions, visible = layer.attention_layout(x, 0, documents)
    args = x, q, k, v, positions, visible
    leaves = (q, k, v) if architecture is MoBA else (x, q, k, v, *(
        projection.weight for projection in (layer.compress_k, layer.compress_v, layer.local_k,
                                              layer.local_v, layer.branch_gate)))
    original = blocks._indexed_read
    calls = []

    def read(*read_args):
        calls.append(read_args[3].size(2))
        return original(*read_args)

    with monkeypatch.context() as scoped:
        scoped.setattr(blocks, "_indexed_read", read)
        actual = layer.attend(*args)
        dy = torch.randn_like(actual)
        gradients = torch.autograd.grad(actual, leaves, dy)
    assert calls == ([heads] if architecture is MoBA else [kv_heads, 1])
    monkeypatch.setattr(blocks, "_indexed_supported", lambda *args: False)
    expected = layer.attend(*args)
    reference = torch.autograd.grad(expected, leaves, dy)
    for got, want in zip((actual, *gradients), (expected, *reference), strict=True):
        assert got.isfinite().all()
        assert (got.float() - want.float()).norm() <= 0.015 * want.float().norm()


@torch.inference_mode()
def test_csa_and_hca_use_only_completed_compression_groups():
    values = torch.arange(10, dtype=torch.float32).square()
    x, q, k, v, positions, visible = _inputs([0.0] * 10, values.tolist(), query=0.0)
    csa, hca = (DeepSeekV4Attention(_config(), layer) for layer in (0, 1))
    for layer in (csa, hca):
        layer.pool_gate.weight.zero_()
    csa_output = csa.attend(x, q, k, v, positions, visible)[0, :, :, 0]
    hca_output = hca.attend(x, q, k, v, positions, visible)[0, :, :, 0]
    shared = values / 2

    # CSA keeps the earliest two visible tied blocks. Its second summary
    # overlaps the first group; both summaries share the local normalizer.
    expected_csa = torch.stack((shared[:2].mean(), shared[:4].mean(), shared[7], shared[8])).mean()
    torch.testing.assert_close(csa_output[8], expected_csa.expand(4))
    # HCA's first summary must be excluded until position 7 is available.
    torch.testing.assert_close(hca_output[6], shared[5:7].mean().expand(4))
    expected_hca = torch.stack((shared[:8].mean(), shared[7], shared[8])).mean()
    torch.testing.assert_close(hca_output[8], expected_hca.expand(4))


@torch.inference_mode()
def test_hierarchical_coarse_keys_preserve_token_mass():
    model = HierarchicalAttention(_config(), 0)
    keys = torch.tensor([0.5, 2.0, 0.0, 3.0, -1.0, 2.0, 3.0, 8.0, -2.0])
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 11.0, 13.0, 17.0])
    x, q, k, v, positions, visible = _inputs(keys.tolist(), values.tolist())
    flat = model.attend(x, torch.zeros_like(q), k, v, positions, visible)[0, :, :, 0]
    expected_flat = (values.cumsum(0) / torch.arange(1, 10))[:, None].expand(-1, 4)
    torch.testing.assert_close(flat, expected_flat)

    # The final query sees three logical entries: two coarse groups of four
    # keys and one uncompressed key, with group multiplicity in the normalizer.
    coarse_scores = torch.stack((keys[:4].mean(), keys[4:8].mean(), keys[8])) / math.sqrt(8)
    masses = coarse_scores.exp() * torch.tensor([4.0, 4.0, 1.0])
    coarse_values = torch.stack((values[:4].mean(), values[4:8].mean(), values[8]))
    expected = masses.dot(coarse_values) / masses.sum()
    result = model.attend(x, q, k, v, positions, visible)
    torch.testing.assert_close(result[0, -1, :, 0], expected.expand(4))
