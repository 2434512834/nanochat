"""Dense GQA score scaling, including the real CUDA kernel boundary."""

import math

import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.dense import CausalSelfAttention
from nanochat.flash_attention import SDPA, flash_attn_func, resolve_attention_backend
from nanochat.model_config import GPTConfig


def test_folded_scale_matches_explicit_gqa_and_gradients():
    # Exercise a non-power-of-two width.
    cfg = GPTConfig(n_embd=48, n_head=4, n_kv_head=2)
    layer = CausalSelfAttention(cfg, 0).double()
    x = torch.randn(2, 7, 48, dtype=torch.float64, requires_grad=True)
    phase = torch.randn(1, 7, 1, 6, dtype=x.dtype)
    rope = phase.cos(), phase.sin()
    q, k, v = layer.project(x, rope)
    scores = torch.einsum("bthd,bshd->bhts", q, k.repeat_interleave(2, 2)) / math.sqrt(12)
    scores = scores.masked_fill(torch.ones(7, 7, dtype=torch.bool).triu(1), -torch.inf)
    expected = torch.einsum("bhts,bshd->bthd", scores.softmax(-1), v.repeat_interleave(2, 2))
    scale = math.log(2)
    actual = flash_attn_func(*layer.project(x, rope, _softmax_scale=scale),
                             causal=True, backend=SDPA, _softmax_scale=scale)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    grad = torch.randn_like(expected)
    inputs = (x, layer.c_q.weight, layer.c_k.weight, layer.c_v.weight)
    reference = torch.autograd.grad(expected, inputs, grad)
    for a, b in zip(torch.autograd.grad(actual, inputs, grad), reference):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="requires CUDA BF16")
@pytest.mark.parametrize("name", ["sdpa", "sdpa-fa2", "fa2"])
def test_training_scale_reaches_selected_kernel_only(monkeypatch, name):
    if name == "fa2":
        pytest.importorskip("flash_attn")
    backend = resolve_attention_backend("cuda", torch.bfloat16, 32, name)
    layer = CausalSelfAttention(GPTConfig(n_embd=128, n_head=4, n_kv_head=2), 0).cuda()
    x = torch.randn(2, 23, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    phase = torch.randn(1, 23, 1, 16, device=x.device, dtype=x.dtype)
    rope = phase.cos(), phase.sin()
    module, func, keyword = ((F, "scaled_dot_product_attention", "scale") if name != "fa2"
                             else (backend.implementation, "flash_attn_func", "softmax_scale"))
    kernel = getattr(module, func)
    calls = []

    def observe_kernel(q, k, v, **kwargs):
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        calls.append(kwargs.get(keyword))
        return kernel(q, k, v, **kwargs)

    monkeypatch.setattr(module, func, observe_kernel)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        out = layer(x, rope, (-1, 0), None, backend)
        out.float().square().mean().backward()
    if name != "fa2":
        expected = "flash_attention" if name == "sdpa-fa2" else "attention_math"
        assert f"aten::_scaled_dot_product_{expected}" in {event.key for event in trace.key_averages()}
    assert torch.isfinite(x.grad).all() and x.grad.count_nonzero()
    observed = []
    layer(x, rope, (-1, 0), None, backend, _observe_qk=lambda q, k: observed.extend((q, k)))
    for actual, expected in zip(observed, layer.project(x, rope)[:2], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if name == "sdpa-fa2":
        # Pinned Flash cannot accept a sliding-window mask in torch 2.9.
        with pytest.warns(UserWarning) as diagnostics, pytest.raises(RuntimeError, match="No available kernel"):
            layer(x, rope, (3, 0), None, backend)
        assert any("attn_mask" in str(w.message) for w in diagnostics)
    else:
        layer(x, rope, (3, 0), None, backend)
    layer.eval()(x, rope, (-1, 0), None, backend)
    assert calls == [math.log(2), None, None, None]
