"""Independent FP32 attention oracle for the actual CUDA BF16 SDPA route."""

import json

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from nanochat.flash_attention import SDPA, flash_attn_func
from scripts.bench_bf16_gradient_reference import metrics


def _attention(q, k, v, visible):
    group = q.size(2) // k.size(2)
    heads = []
    for index in range(q.size(2)):
        owner = index // group
        scores = q[:, :, index] @ k[:, :, owner].transpose(-1, -2) / q.size(-1)**0.5
        heads.append(scores.masked_fill(~visible, -torch.inf).softmax(-1) @ v[:, :, owner])
    return torch.stack(heads, dim=2)


def _forward_and_backward(operation, inputs, upstream):
    leaves = tuple(value.detach().requires_grad_() for value in inputs)
    output = operation(*leaves)
    return output, *torch.autograd.grad(output, leaves, upstream)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="requires native CUDA BF16")
@pytest.mark.parametrize("kv_heads", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("packed", [False, True], ids=["continuous", "packed"])
def test_cuda_sdpa_bf16_against_independent_reference(kv_heads, packed, record_property):
    generator = torch.Generator(device="cuda").manual_seed(241)
    batch, length, width = 2, 65, 64
    inputs = tuple(torch.randn(batch, length, heads, width, device="cuda", generator=generator)
                   for heads in (4, kv_heads, kv_heads))
    upstream = torch.randn(inputs[0].shape, device="cuda", generator=generator)
    position = torch.arange(length, device="cuda")
    visible = position[:, None] >= position
    documents = None
    if packed:
        # Document IDs may recur after a boundary; each contiguous run is independent.
        segments = torch.stack(((position >= 13).long() + (position >= 40),
                                (position >= 5).long() + (position >= 51)))
        documents = segments.remainder(2)
        visible = visible & (segments[:, :, None] == segments[:, None, :])

    def oracle(*values):
        return _attention(*values, visible)

    def sdpa(*values):
        return flash_attn_func(*values, causal=True, backend=SDPA, document_ids=documents)

    bf16 = tuple(tensor.bfloat16() for tensor in inputs)
    seed = upstream.bfloat16()
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        full = _forward_and_backward(oracle, inputs, upstream)
        quantized = _forward_and_backward(oracle, tuple(t.float() for t in bf16), seed.float())
        precise = _forward_and_backward(oracle, tuple(t.double() for t in bf16), seed.double())
        with profile(activities=[ProfilerActivity.CPU]) as trace:
            actual = _forward_and_backward(sdpa, bf16, seed)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32

    comparisons = {}
    operators = sorted(event.key for event in trace.key_averages() if "scaled_dot_product" in event.key)
    record_property("sdpa_operators", json.dumps(operators))
    for name, value, expected, unquantized, precise_result in zip(
            ("output", "q_gradient", "k_gradient", "v_gradient"), actual, quantized, full, precise, strict=True):
        rounded = expected.bfloat16()
        comparisons[name] = {
            "implementation_vs_rounded_fp32": metrics(value, rounded),
            "bf16_vs_quantized_fp32": metrics(value, expected),
            "bf16_vs_original_fp32": metrics(value, unquantized),
            "input_quantization": metrics(expected, unquantized),
            "output_rounding": metrics(rounded, expected),
            "fp32_vs_fp64": metrics(expected, precise_result),
            "dtypes": {"actual": str(value.dtype), "reference": str(expected.dtype)},
        }
    record_property("precision_diagnostics", json.dumps(comparisons, allow_nan=False))
    assert "aten::_scaled_dot_product_attention_math" in operators
    for value, expected in zip(actual, quantized, strict=True):
        assert value.dtype == torch.bfloat16 and value.isfinite().all()
        # Existing CUDA attention error budget in audit_attention_consistency.
        torch.testing.assert_close(value.float(), expected, atol=.001, rtol=.05)
