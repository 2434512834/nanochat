"""One-token delta updates must preserve the original per-write arithmetic."""
import pytest
import torch

from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.hybrids import GatedDeltaProduct, KimiDeltaAttention
from nanochat.model_config import GPTConfig


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("layer", [GatedDeltaNet, GatedDeltaProduct, KimiDeltaAttention])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,heads,dim", [(1, 8, 64), (2, 4, 32), (3, 2, 14)])
@pytest.mark.parametrize("extreme", [False, True], ids=["normal", "extreme"])
def test_single_token_scan_exact(layer, dtype, batch, heads, dim, extreme, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")

    cfg = GPTConfig(n_head=heads, n_kv_head=heads, n_embd=heads * dim)
    rng = torch.Generator().manual_seed(431)
    with torch.random.fork_rng(devices=[]):
        net = layer(cfg, 0).eval()
    torch.nn.init.uniform_(net.taps, -.5, .5, generator=rng)
    net.to(device)
    channels = net.taps.size(0)
    # A previously returned convolution history is a view of the last three frames.
    frames = torch.randn(batch, 4, channels, generator=rng).to(device, dtype)
    history = frames[:, 1:]
    raw = torch.randn(batch, 1, channels, generator=rng).to(device, dtype)
    state = torch.randn(batch, heads, dim, dim, generator=rng).to(device)
    decay = torch.rand(batch, 1, heads, dim if net.channel_decay else 1, generator=rng).to(device)
    beta = torch.rand(batch, 1, net.updates, heads, generator=rng).to(device)
    keep = None
    if extreme:
        # Zero-norm queries and keys, saturated gates, and a reset in one batch row.
        for x in (history, raw):
            x[..., :dim] = 0
            x[..., heads * dim:(heads + 1) * dim] = 0
            x[..., -2:] = torch.finfo(dtype).tiny
            x[..., -3] = 8192
        state.mul_(2**24)
        decay[:, :, 0] = 0
        decay[:, :, -1] = 1
        beta[..., 0] = 0
        beta[..., -1] = 1
        if batch > 1:
            keep = torch.arange(batch, device=device)[:, None] != 0

    published = state.clone(), history.clone()
    args = raw, decay, beta, state, history, keep
    with torch.enable_grad():
        expected = net._scan(*args)
    assert all(t.isfinite().all() for t in expected)
    with torch.no_grad():
        actual = net._scan(*args)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close((state, history), published, atol=0, rtol=0)
    with torch.inference_mode():
        stored = net._scan(*args, state_only=True)
        assert stored[0] is None
        torch.testing.assert_close(stored[1:], expected[1:], atol=0, rtol=0)
        torch.testing.assert_close((state, history), published, atol=0, rtol=0)
