"""Numerical and failure contracts for the small matched efficiency benchmark."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.flash_attention import _causal_gqa_inference
from scripts import bench_efficiency as bench
from scripts.validation.model_inference import run as check_inference


@pytest.fixture
def tf32_inference():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    original = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        yield
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(original)


@pytest.mark.parametrize("seed", [42, 211])
@pytest.mark.parametrize("math_only", [False, True])
def test_tf32_gqa_cached_tokens(tf32_inference, seed, math_only):
    with sdpa_kernel(SDPBackend.MATH) if math_only else nullcontext():
        result = check_inference(SimpleNamespace(seed=seed, device="cuda", dtype="bf16"))
    assert result["status"] == "PASS", result


@pytest.mark.parametrize("math_only", [False, True])
@torch.inference_mode()
def test_tf32_gqa_group_layout_and_budget(tf32_inference, math_only):
    generator = torch.Generator(device="cuda").manual_seed(101)
    # Non-contiguous cache, two KV heads, three queries sharing each KV head.
    q = torch.randn(2, 7, 6, 16, generator=generator, device="cuda").bfloat16().transpose(1, 2)
    k, v = torch.randn(2, 2, 19, 2, 16, generator=generator, device="cuda").bfloat16().transpose(2, 3)
    distance = torch.arange(12, 19, device="cuda")[:, None] - torch.arange(19, device="cuda")
    mask = (distance >= 0) & (distance <= 5)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.double(), k.double().repeat_interleave(3, 1), v.double().repeat_interleave(3, 1), attn_mask=mask
    )
    with sdpa_kernel(SDPBackend.MATH) if math_only else nullcontext():
        actual = _causal_gqa_inference(q, k, v, (5, 0), score_budget=2 * 6 * 19 * 4)
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


@torch.inference_mode()
def test_tf32_gqa_preserves_value_width(tf32_inference):
    generator = torch.Generator(device="cuda").manual_seed(102)
    q, k, v = [
        torch.randn(*shape, generator=generator, device="cuda").bfloat16()
        for shape in [(1, 4, 7, 16), (1, 2, 7, 16), (1, 2, 7, 8)]
    ]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.double(), k.double(), v.double(), is_causal=True, enable_gqa=True
    )
    actual = _causal_gqa_inference(q, k, v, (-1, 0))
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


def test_dense_recompute_preserves_fp32_update_and_rng():
    before = torch.get_rng_state()
    state = bench.initial_state("ffn")
    assert torch.equal(before, torch.get_rng_state())
    batch = torch.arange(2 * 17).view(2, 17)
    captures = []
    for candidate in (False, True):
        model, optimizer = bench.build("ffn", candidate, state, torch.device("cpu"), dtype="float32")
        assert model.transformer.h[0].recompute_mlp == candidate
        captures.append(bench.audit(model, optimizer, batch))
    torch.testing.assert_close(*captures, rtol=0, atol=0)
    metrics = bench.compare(*captures)
    assert metrics["loss"]["reference"] > 0
    assert metrics["update"]["candidate_norm"] > 0
    assert metrics["exp_avg_sq"]["max_abs"] == 0


def test_packing_keeps_logits_and_reduces_storage():
    state = bench.initial_state("mx")
    batch = torch.arange(17).unsqueeze(0)
    sizes, scores = [], []
    for candidate in (False, True):
        model, opt = bench.build("mx", candidate, state, torch.device("cpu"), dtype="float32")
        sizes.append(sum(t.numel() * t.element_size() for t in model.state_dict().values()))
        scores.append(bench.audit(model, opt, batch))
    assert sizes[1] < sizes[0]
    torch.testing.assert_close(*scores, rtol=0, atol=0)


def test_bad_inputs():
    for steps, rounds in ((0, 2), (129, 2), (2, 1)):
        with pytest.raises(ValueError):
            bench.run(steps, rounds)
    for bad in (0.0, float("inf"), float("nan")):
        with pytest.raises(FloatingPointError):
            bench.checked_vector([torch.tensor([bad])])
    with pytest.raises(ValueError):
        bench.compare({"a": torch.ones(2)}, {"b": torch.ones(2)})
    with pytest.raises(ValueError):
        bench.compare({"a": torch.ones(2)}, {"a": torch.ones(1)})
    with pytest.raises(ValueError):
        bench.configuration("unknown")
