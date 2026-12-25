"""Single-device query blocking. Run explicitly in a sandbox with candidate.patch."""
from unittest.mock import patch

import pytest
import torch
from nanochat.gpt import GPT, GPTConfig


def model(device, gap, length=4097):
    torch.manual_seed(33)
    m = GPT(GPTConfig(n_layer=1, n_embd=32, n_head=4, n_kv_head=4,
                      sequence_len=length, vocab_size=64, window_pattern="L",
                      compute_dtype="float32", dsa_top_k=8, dsa_score_gap=gap)).to(device)
    m.init_weights()
    m.configure_attention_backend(device, "sdpa")
    torch.nn.init.normal_(m.transformer.h[0].attn.c_proj.weight, std=.1)
    return m


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="single CUDA device required"))]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("gap", [None, 0.5])
def test_rectangular_ste(device, gap):
    m = model(device, gap)
    a = m.transformer.h[0].attn
    b, t, s = 2, 17, 67
    shapes = [(b,t,4,8), (b,s,4,8), (b,s,4,8), (b,t,4,8), (b,s,8), (b,t,4)]
    xs = [torch.randn(*shape, 2, device=device)[..., 0].requires_grad_() for shape in shapes]
    upstream = torch.randn_like(xs[0])
    visible = torch.arange(s, device=device)[None,:] <= torch.arange(t, device=device)[:,None]+23
    visible = visible.repeat(b,1,1)
    visible[1, :, :21] = False
    for ties in (False, True):
        if ties:
            with torch.no_grad():
                xs[4].zero_()
        def run(fn):
            out = fn(*xs, visible)
            return out, torch.autograd.grad(out, xs, upstream)
        y, gs = run(a._attend)
        z, hs = run(a._block_attention)
        torch.testing.assert_close(z, y, atol=1e-6, rtol=1e-4)
        for x, h, g in zip(xs, hs, gs):
            assert x.grad is None and torch.isfinite(h).all()
            torch.testing.assert_close(h, g, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("device", devices)
def test_block_dispatch(device):
    m = model(device, 4.0)
    a = m.transformer.h[0].attn
    a.full_sequence_backend = "dsa-block"
    tokens = torch.randint(64, (1,4097), device=device)
    docs = torch.arange(4097, device=device)[None, :] // 75
    with patch.object(a, "_block_attention", wraps=a._block_attention) as observed:
        with torch.no_grad():
            m(tokens[:, :-1], document_ids=docs[:, :-1])
        assert observed.call_count == 0
        loss = m(tokens, targets=tokens, document_ids=docs)
        assert observed.call_count == 17
        loss.backward()
        assert observed.call_count == 34
    params = list(a.parameters())
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    before = a.c_proj.weight.detach().clone()
    optimizer = m.setup_optimizer()
    optimizer.step()
    assert not torch.equal(a.c_proj.weight, before) and optimizer.state
    print("block dispatch", device, loss.item(), (a.c_proj.weight - before).norm().item())
