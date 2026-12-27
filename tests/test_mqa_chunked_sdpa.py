"""Lower-right MQA chunking maintains the actual legal history."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import nanochat.flash_attention as attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 SDPA")
@pytest.mark.parametrize("left", [-1, 2])
@torch.no_grad()
def test_mqa_append_bias_keeps_full_or_sliding_causal_history(monkeypatch, left):
    rng = torch.Generator(device="cuda").manual_seed(8)
    q, k, v = (torch.randn((2, heads, 7, 64), device="cuda", dtype=torch.bfloat16, generator=rng)
               for heads in (4, 1, 1))
    real_bias = attention.causal_lower_right
    bias_calls = []

    def observe(tq, tk):
        bias_calls.append((tq, tk))
        return real_bias(tq, tk)

    monkeypatch.setattr(attention, "causal_lower_right", observe)
    mask = torch.arange(7, device="cuda") <= torch.arange(3, 7, device="cuda")[:, None]
    if left >= 0:
        mask &= torch.arange(7, device="cuda") >= torch.arange(3, 7, device="cuda")[:, None] - left
    with sdpa_kernel(SDPBackend.MATH):
        actual = attention._sdpa_attention(q[:, :, 3:], k, v, True, (left, 0), True)
        expected = F.scaled_dot_product_attention(q[:, :, 3:], k, v, attn_mask=mask, enable_gqa=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert bias_calls == ([(4, 7)] if left < 0 else [])
