import pytest
import torch
from nanochat.attention.delta_chunk import chunk_delta
from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.hybrids import GatedDeltaProduct, KimiDeltaAttention
from nanochat.model_config import GPTConfig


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
