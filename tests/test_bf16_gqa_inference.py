"""Regression coverage for cached GQA kernel selection and lower-right alignment."""
from types import SimpleNamespace

import pytest
import torch

from nanochat.flash_attention import _causal_gqa_inference


@pytest.mark.parametrize("left", [-1, 0, 3, 18])
@pytest.mark.parametrize("query_len", [1, 7, 19])
def test_causal_gqa_chunks_preserve_visible_keys(left, query_len):
    gen = torch.Generator().manual_seed(37)
    q = torch.randn(2, 4, query_len, 8, generator=gen).bfloat16()
    k, v = torch.randn(2, 2, 2, 19, 8, generator=gen).bfloat16()
    # Budget forces multi-chunk evaluation even for a tiny prompt.
    actual = _causal_gqa_inference(q, k, v, (left, 0), score_budget=2 * 4 * 19 * 3)
    ends = torch.arange(19 - query_len, 19)[:, None]
    positions = torch.arange(19)
    mask = positions <= ends
    if left >= 0:
        mask &= positions >= ends - left
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float().repeat_interleave(2, 1), v.float().repeat_interleave(2, 1),
        attn_mask=mask,
    )
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="Requires CUDA BF16")
@pytest.mark.parametrize("seed", [42, 211])
def test_bf16_gqa_cached_and_full_greedy_match(seed):
    from scripts.validation.model_inference import run

    result = run(SimpleNamespace(seed=seed, device="cuda", dtype="bf16"))
    assert result["status"] == "PASS", result
