import json

import pytest
import torch
from nanochat.attention.delta_chunk import chunk_delta
from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.hybrids import GatedDeltaProduct, KimiDeltaAttention
from nanochat.model_config import GPTConfig
from scripts.bench_bf16_gradient_reference import metrics


@pytest.mark.parametrize("layer", [GatedDeltaNet, GatedDeltaProduct, KimiDeltaAttention])
@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_chunk_vs_scan(layer, packed, device):
    torch.manual_seed(91)
    b, t, h, d = 2, 69, 4, 8
    net = layer(GPTConfig(n_head=h, n_kv_head=h, n_embd=h*d), 0).to(device)
    torch.nn.init.uniform_(net.taps, -0.5, 0.5)
    channels = net.taps.shape[0]
    raw = torch.randn(b, t, channels, device=device, requires_grad=True)
    decay = (-torch.rand(b, t, h, d if net.channel_decay else 1, device=device)).requires_grad_()
    beta = torch.rand(b, t, net.updates, h, device=device, requires_grad=True)
    state = torch.randn(b, h, d, d, device=device, requires_grad=True)
    history = torch.randn(b, 3, channels, device=device, requires_grad=True)
    keep = None
    if packed:
        keep = torch.ones(b, t, device=device, dtype=torch.bool)
        keep[0, [0, 3, 16, 31, 48, 67]] = False
        keep[1, [1, 2, 32, 65]] = False
    ref = net._scan(raw, decay.exp(), beta, state, history, keep)
    fast = chunk_delta(raw, decay, beta, state, history, keep, net.taps)
    seeds = tuple(torch.randn_like(x) for x in ref)
    inputs = (raw, decay, beta, state, history, net.taps)
    expected = torch.autograd.grad(ref, inputs, seeds)
    actual = torch.autograd.grad(fast, inputs, seeds)
    for a, r in zip(fast + actual, ref + expected):
        torch.testing.assert_close(a, r, atol=2e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="requires native CUDA BF16")
@pytest.mark.parametrize("layer,length", [
    *((GatedDeltaNet, length) for length in (17, 65, 69, 127, 128, 129, 257, 512, 1024)),
    (KimiDeltaAttention, 69),
])
@pytest.mark.parametrize("packed", [True, False])
def test_cuda_bf16_chunk_against_fp32_scan(layer, length, packed, record_property):
    generator = torch.Generator(device="cuda").manual_seed(91)
    batch, heads, dim = 2, 4, 16
    net = layer(GPTConfig(n_head=heads, n_kv_head=heads, n_embd=heads * dim), 0).cuda()
    channels = net.taps.size(0)

    def normal(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    decay_width = dim if net.channel_decay else 1
    source = (normal(batch, length, channels), -normal(batch, length, heads, decay_width).abs(),
              normal(batch, length, 1, heads).sigmoid(), normal(batch, heads, dim, dim) * .03,
              normal(batch, 3, channels), normal(channels, 4) * .2)
    keep = None
    if packed:
        keep = torch.ones(batch, length, device="cuda", dtype=torch.bool)
        keep[0, [i for i in (3, 16, 31, 48, 67) if i < length]] = False
        keep[1, [i for i in (1, 2, 32, 65) if i < length]] = False

    def evaluate(values, parallel):
        leaves = tuple(tensor.detach().requires_grad_() for tensor in values)
        raw, log_decay, beta, state, history, taps = leaves
        if parallel:
            results = chunk_delta(raw, log_decay, beta, state, history, keep, taps)
        else:
            results = net._scan(raw, log_decay.exp(), beta, state, history, keep, taps)
        cotangents = tuple(seed.to(result.dtype) for seed, result in zip(seeds, results, strict=True))
        return *results, *torch.autograd.grad(results, leaves, cotangents)

    bf16 = tuple(tensor.bfloat16() if index in (0, 4) else tensor for index, tensor in enumerate(source))
    quantized = (*[tensor.float() for tensor in bf16[:-1]], bf16[-1].bfloat16().float())
    seeds = (normal(batch, length, heads, dim), normal(batch, heads, dim, dim),
             normal(batch, 3, channels).bfloat16())
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        actual = evaluate(bf16, parallel=True)
        expected = evaluate(quantized, parallel=False)
        full = evaluate(source, parallel=False)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32

    comparisons = {}
    names = ("output", "final_state", "history", "d_raw", "d_decay", "d_beta", "d_state", "d_history", "d_taps")
    for name, value, reference, original in zip(names, actual, expected, full, strict=True):
        comparisons[name] = {
            "bf16_vs_quantized_fp32": metrics(value, reference),
            "input_quantization": metrics(reference, original),
            "output_rounding": metrics(reference.to(value.dtype), reference),
        }
    record_property("precision_diagnostics", json.dumps(comparisons, allow_nan=False))
    for name, row in comparisons.items():
        # Keep the existing BF16 delta recurrence gradient budget from test_fla_gradients.
        error = row["bf16_vs_quantized_fp32"]["relative_l2"]
        assert error is not None and error < .025, (name, row)


@pytest.mark.parametrize("layer", [GatedDeltaNet, GatedDeltaProduct, KimiDeltaAttention])
@pytest.mark.parametrize("batch,length", [(1, 69), (2, 256), (3, 69)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_inference_blocks_preserve_ordered_matmul(layer, batch, length, device):
    """Packing across rows and heads must preserve both readout and recurrent state."""
    torch.manual_seed(157)
    h, d = 8, 64
    net = layer(GPTConfig(n_head=h, n_kv_head=h, n_embd=h*d), 0).to(device)
    taps = torch.empty_like(net.taps).uniform_(-0.5, 0.5)
    args = (torch.randn(batch, length, taps.size(0), device=device),
            -torch.rand(batch, length, h, d if net.channel_decay else 1, device=device),
            torch.rand(batch, length, net.updates, h, device=device),
            torch.randn(batch, h, d, d, device=device),
            torch.randn(batch, 3, taps.size(0), device=device), None, taps, net.grouped_values)
    with torch.enable_grad():
        expected = chunk_delta(*args)
    with torch.inference_mode():
        actual = chunk_delta(*args)
        stored = chunk_delta(*args, state_only=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert stored[0] is None
    torch.testing.assert_close(stored[1:], expected[1:], atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_product_decay_broadcast_with_packed_documents(device, dtype):
    torch.manual_seed(83)
    b, t, h, d = 2, 65, 4, 16
    net = GatedDeltaProduct(GPTConfig(n_head=h, n_kv_head=h, n_embd=h*d), 0).to(device)
    taps = torch.empty_like(net.taps).uniform_(-0.5, 0.5)
    keep = torch.ones(b, t, device=device, dtype=torch.bool)
    keep[0, [0, 15, 16, 63]] = False
    keep[1, [2, 17, 32, 64]] = False
    args = (torch.randn(b, t, taps.size(0), dtype=dtype, device=device),
            -torch.rand(b, t, h, 1, device=device),
            torch.rand(b, t, net.updates, h, device=device),
            torch.randn(b, h, d, d, device=device),
            torch.randn(b, 3, taps.size(0), dtype=dtype, device=device), keep, taps)
    with torch.enable_grad():
        expected = chunk_delta(*args)
    with torch.inference_mode():
        actual = chunk_delta(*args)
        stored = chunk_delta(*args, state_only=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert stored[0] is None
    torch.testing.assert_close(stored[1:], expected[1:], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("layer", [GatedDeltaNet, GatedDeltaProduct, KimiDeltaAttention])
@torch.no_grad()
def test_bf16_prefill_to_decode(layer):
    from nanochat.engine import KVCache

    torch.manual_seed(42)
    net = layer(GPTConfig(n_head=4, n_kv_head=4, n_embd=128), 0).cuda().eval()
    torch.nn.init.uniform_(net.taps, -0.5, 0.5)
    x = torch.randn(1, 269, 128, device="cuda", dtype=torch.bfloat16)
    cache = KVCache(1, 4, 269, 32, 1, "cuda", torch.bfloat16)
    expected = net(x, None, (-1, 0), None)
    parts = []
    for start, stop in [(0, 268), (268, 269)]:
        parts.append(net(x[:, start:stop], None, (-1, 0), cache, _validated_pos=start))
        cache.hybrid.update(cache.pending_hybrid)
    torch.testing.assert_close(torch.cat(parts, 1), expected, atol=0.004, rtol=0.02)
