"""Numerical and cache-boundary checks for the optional QSA CUDA path."""
import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8, reason="Triton QSA requires SM80+")


def _reference(q, k, v, ids, bias, block):
    # Explicit expansion is only for the small, independent FP32 oracle.
    if block:
        offsets = torch.arange(4, device=q.device)
        grouped = (ids[..., :-3, None] + offsets).flatten(-2)
        ids = torch.cat((grouped, ids[..., -3:]), -1)
        bias = torch.cat((bias[..., :-3].repeat_interleave(4, -1), bias[..., -3:]), -1)
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    group = q.size(2) // k.size(2)
    keys, values = (x[batch, ids.long()].repeat_interleave(group, 3) for x in (k, v))
    scores = (q[:, :, None] * keys).sum(-1) * q.size(-1)**-.5 + bias[..., None]
    empty = ~bias.isfinite().any(-1)
    p = scores.masked_fill(empty[..., None, None], 0.).softmax(2)
    p = p.masked_fill(empty[..., None, None], 0.)
    return (p[..., None] * values).sum(2)


@pytest.mark.parametrize("dtype,h,hk,d,block", [
    (torch.float32, 4, 4, 8, True),
    (torch.float32, 4, 2, 64, False),
    (torch.float32, 8, 2, 96, True),
    (torch.bfloat16, 4, 4, 64, False),
    (torch.bfloat16, 8, 4, 128, True),
    (torch.bfloat16, 8, 2, 64, False),
    (torch.bfloat16, 12, 1, 256, True),
    (torch.bfloat16, 8, 2, 64, True),
])
def test_indexed_and_block_gradients_against_fp32(dtype, h, hk, d, block):
    from nanochat.attention.qsa_triton import triton_attention

    torch.manual_seed(1008)
    b, t, s = 2, 7, 149
    n = 35 if block else 131
    q = torch.randn(b, t*2, h, d, dtype=dtype, device="cuda")[:, ::2].requires_grad_()
    k, v = (torch.randn(b, capacity, hk, d, dtype=dtype, device="cuda")[:, :s].requires_grad_()
            for capacity in (s+9, s+17))
    ids = torch.randint(s-3, (b, t, n), dtype=torch.int32 if block else torch.long, device="cuda")
    ids[..., 1] = ids[..., 0]
    bias = torch.randn(b, t, n, device="cuda") * .1
    bias[:, 0] = -torch.inf
    bias[:, 1, :-1] = -torch.inf
    bias[:, 2:, -2:] = -torch.inf
    bias.requires_grad_()
    actual = triton_attention(q, k, v, ids, bias, block=block)
    args = q, k, v, bias
    oracle = tuple(x.detach().float().requires_grad_() for x in args)
    expected = _reference(*oracle[:3], ids, oracle[-1], block)
    dy = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, args, dy)
    expected_grads = torch.autograd.grad(expected, oracle, dy.float())
    assert not actual[:, 0].count_nonzero() and not grads[-1][:, :2].count_nonzero()
    assert not grads[0][:, :2].count_nonzero()
    for a, r in zip((actual, *grads), (expected, *expected_grads), strict=True):
        assert a.isfinite().all() and a.count_nonzero()
        if dtype == torch.float32:
            torch.testing.assert_close(a, r, atol=1e-5, rtol=1e-4)
        else:
            assert (a.float()-r).norm() / r.norm() < (.005 if dtype == torch.bfloat16 else .001)


@pytest.mark.parametrize("block", [False, True])
def test_masked_kv_and_causal_tail_on_side_stream(block):
    from nanochat.attention.qsa_triton import triton_attention

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.ones(2, 1, 4, 64, device="cuda", requires_grad=True)
        k = torch.full((2, 37, 2, 64), torch.nan, device=q.device)
        v = torch.full_like(k, torch.inf)
        k[:, 0], v[:, 0] = 1., 2.
        k.requires_grad_()
        v.requires_grad_()
        ids = torch.tensor([[[1, 0, 7, -1]]], device=q.device).expand(2, 1, 4)
        bias = torch.tensor([[[-torch.inf, 0., -torch.inf, -torch.inf]]], device=q.device).expand_as(ids)
        out = triton_attention(q, k, v, ids, bias, block=block)
        out.sum().backward()
        with torch.inference_mode():
            cached = triton_attention(q, k, v, ids, bias, block=block)
    torch.cuda.current_stream().wait_stream(stream)
    assert (out == 2.).all() and torch.equal(cached, out)
    assert not q.grad.count_nonzero() and not k.grad.count_nonzero()
    assert not v.grad[:, 1:].count_nonzero() and (v.grad[:, 0] == 2.).all()


def test_triton_qsa_explicit_rejection():
    from nanochat.attention.qsa_triton import triton_attention

    q = torch.zeros(1, 1, 1, 16, device="cuda", requires_grad=True)
    ids = torch.zeros(1, 1, 1, device=q.device, dtype=torch.int32)
    bias = ids.float()
    with pytest.raises(ValueError, match="shape"):
        triton_attention(q, q, q, ids, bias, block=True)
    with pytest.raises(ValueError, match="shape"):
        triton_attention(q, q[:, :0], q[:, :0], ids, bias)
    with pytest.raises(ValueError, match="integer"):
        triton_attention(q, q, q, ids.float(), bias)
    with pytest.raises(ValueError, match="CUDA"):
        triton_attention(q.cpu(), q, q, ids, bias)
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(ValueError, match="atomics"):
            triton_attention(q, q, q, ids, bias)
        with torch.inference_mode():
            assert not triton_attention(q, q, q, ids, bias).count_nonzero()
    finally:
        torch.set_deterministic_debug_mode(mode)
