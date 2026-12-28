"""Small FP32 references for the public Qwen4 text attention equations.

The reference expressions follow the Qwen4 MoE Transformers decoder, but use
the corresponding nanochat tensors so the comparison is independent of tensor
names, checkpoint conversion, and a Transformers installation.
"""

import math

import torch
import torch.nn.functional as F
import pytest

from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.qsa import QwenSparseAttention
from nanochat.model_config import GPTConfig


def _l2(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _gdn_reference(layer, x):
    batch, length, width = x.shape
    heads, dim = layer.heads, layer.dim
    projected = layer.qkv(x)
    # Qwen applies the depthwise causal convolution before repeating Q/K heads.
    mixed = F.silu(F.conv1d(projected.transpose(1, 2), layer.taps[:, None],
                             padding=3, groups=projected.size(-1))[..., :length].transpose(1, 2))
    q, k, v = mixed.split((width, width, 2 * width), -1)
    q = _l2(q.view(batch, length, heads // 2, dim).repeat_interleave(2, 2)) / math.sqrt(dim)
    k = _l2(k.view(batch, length, heads // 2, dim).repeat_interleave(2, 2))
    v = v.view(batch, length, heads, dim)
    a, b = layer.rates(x).float().chunk(2, -1)
    decay = (-layer.decay_log_scale.exp() * F.softplus(a + layer.decay_bias)).exp()
    beta = b.sigmoid()
    state = x.new_zeros(batch, heads, dim, dim)
    values = []
    for step in range(length):
        state = state * decay[:, step, :, None, None]
        prediction = torch.einsum("bhkd,bhk->bhd", state, k[:, step])
        delta = beta[:, step, :, None] * (v[:, step] - prediction)
        state = state + k[:, step, :, :, None] * delta[:, :, None, :]
        values.append(torch.einsum("bhkd,bhk->bhd", state, q[:, step]))
    output = torch.stack(values, 1)
    output = F.rms_norm(output, (dim,), eps=1e-6) * layer.output_scale
    output = output.flatten(-2) * layer.gate(x).sigmoid()
    return layer.c_proj(output)


def _rope(x, cos, sin, width):
    x_rot, x_rest = x[..., :width], x[..., width:]
    half = width // 2
    c = torch.cat((cos[..., :half], cos[..., :half]), -1)
    s = torch.cat((sin[..., :half], sin[..., :half]), -1)
    first, second = x_rot[..., :half], x_rot[..., half:]
    return torch.cat((x_rot * c + torch.cat((-second, first), -1) * s, x_rest), -1)


def _rms_scaled(x, weight):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=1e-6) * weight).to(x.dtype)


def _qsa_reference(layer, x, cos, sin):
    batch, length, _ = x.shape
    heads, kv_heads, dim = layer.n_head, layer.n_kv_head, layer.head_dim
    q = layer.c_q(x).view(batch, length, heads, dim)
    k = layer.c_k(x).view(batch, length, kv_heads, dim)
    v = layer.c_v(x).view(batch, length, kv_heads, dim)
    q = _rope(_rms_scaled(q, layer.attention_q_scale), cos, sin, layer.rotary_dim)
    k = _rope(_rms_scaled(k, layer.attention_k_scale), cos, sin, layer.rotary_dim)

    iq = layer.index_q(x).view(batch, length, layer.index_heads, layer.index_dim)
    iq = _rope(_rms_scaled(iq, layer.query_scale), cos, sin, layer.rotary_dim)
    ik = layer.index_k(x).view(batch, length // 4, 4, layer.index_dim)
    ik = _rms_scaled(ik.float().mean(2).to(x.dtype), layer.key_scale)
    ik = _rope(ik.unsqueeze(2), cos[:, ::4], sin[:, ::4], layer.rotary_dim).squeeze(2)
    scores = torch.einsum("bthd,bsd->bths", iq.float(), ik.float()).relu().sum(2) / math.sqrt(layer.index_dim)
    positions = torch.arange(length, device=x.device)
    complete = (4 * torch.arange(length // 4, device=x.device))[None, None] < (
        (positions + 1) // 4 * 4)[None, :, None]
    scores = scores.masked_fill(~complete, -torch.inf)
    selected = scores.topk(layer.budget // 4, -1).indices
    groups = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, selected,
                                                               scores.gather(-1, selected).isfinite())
    visible = groups.repeat_interleave(4, -1)
    tail = ((positions + 1) // 4 * 4)[:, None]
    visible = visible | ((positions[None] >= tail) & (positions[None] <= positions[:, None]))[None]

    k = k.repeat_interleave(heads // kv_heads, 2)
    v = v.repeat_interleave(heads // kv_heads, 2)
    dots = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(dim)
    weights = dots.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
    output = torch.einsum("bhts,bshd->bthd", weights, v).flatten(-2)
    return layer.c_proj(output * layer.gate(x).sigmoid()), selected


def test_qwen4_gdn_matches_public_recurrence_and_gradient():
    torch.manual_seed(13)
    cfg = GPTConfig(n_embd=32, n_head=4, n_layer=4, text_profile="qwen4", attention_layout="grouped-qsa")
    layer = GatedDeltaNet(cfg, 0).eval()
    layer.taps.data.uniform_(-0.3, 0.3)
    x = torch.randn(2, 7, 32, requires_grad=True)
    actual = layer(x, None, (-1, 0), None)
    expected = _gdn_reference(layer, x)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    inputs = (x, layer.qkv.weight, layer.taps, layer.rates.weight,
              layer.decay_log_scale, layer.decay_bias, layer.gate.weight, layer.c_proj.weight)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("length", [8, 20])
def test_qwen4_qsa_matches_public_compression_selection_and_gradient(length):
    torch.manual_seed(17)
    cfg = GPTConfig(n_embd=32, n_head=4, n_kv_head=2, n_layer=4,
                    text_profile="qwen4", attention_layout="grouped-qsa", qsa_budget=8, qsa_tie_policy="upstream",
                    qsa_reference_graph=True)
    layer = QwenSparseAttention(cfg, 3).eval()
    x = torch.randn(1, length, 32, requires_grad=True)
    angles = torch.arange(length).float()[None, :, None, None] * torch.tensor([0.11, 0.03])[None, None, None]
    cos, sin = angles.cos(), angles.sin()
    actual = layer(x, (cos, sin), (-1, 0), None)
    expected, selected = _qsa_reference(layer, x, cos, sin)
    assert selected.shape == (1, length, 2)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    inputs = (x, layer.c_q.weight, layer.c_k.weight, layer.c_v.weight,
              layer.gate.weight, layer.c_proj.weight)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
