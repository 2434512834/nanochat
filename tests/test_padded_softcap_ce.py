"""Padded LM-head logits must behave like an explicit vocabulary slice."""
import pytest
import torch
from torch.nn import functional as F


def _bits(tensor):
    return tensor.detach().contiguous().view(-1).view(torch.uint8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype,v,p,reduction,strided", [
    (torch.float32, 1, 64, "mean", False),
    (torch.bfloat16, 127, 128, "none", True),
    (torch.float32, 256, 256, "sum", False),
    (torch.bfloat16, 13000, 13056, "sum", False),
    (torch.float32, 16384, 16448, "none", False),
    (torch.bfloat16, 16385, 16448, "mean", True),
    (torch.bfloat16, 32769, 32832, "sum", False),
])
def test_padded_softcap_matches_slice_and_eager(dtype, v, p, reduction, strided):
    pytest.importorskip("triton")
    from nanochat.training_routes.softcap_ce import softcap_ce

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    rng = torch.Generator(device="cuda").manual_seed(235)
    step = 2 if strided else 1
    x = torch.randn(2, 3, p * step, device="cuda", dtype=dtype, generator=rng)[..., ::step]
    x[..., v:] = float("nan")
    x.requires_grad_()
    labels = torch.tensor([[-1, v - 1], [0, -1], [v // 2, v // 3]], device="cuda").T
    upstream = (torch.linspace(-2., 3., 12, device="cuda")[::2] if reduction == "none"
                else torch.tensor(-1.75, device="cuda"))

    for targets in (labels, torch.full_like(labels, -1)):
        actual = softcap_ce(x, targets, reduction, vocab_size=v)
        sliced = softcap_ce(x[..., :v], targets, reduction)
        capped = 15 * torch.tanh(x[..., :v].float() / 15)
        ref = F.cross_entropy(capped.reshape(-1, v), targets.reshape(-1), ignore_index=-1,
                              reduction="sum" if reduction == "mean" else reduction)
        if reduction == "mean":
            ref = ref / targets.ne(-1).sum().clamp_min(1)

        torch.testing.assert_close(actual, ref)
        assert torch.equal(_bits(actual), _bits(sliced))
        grad, = torch.autograd.grad(actual, x, upstream)
        sliced_grad, = torch.autograd.grad(sliced, x, upstream)
        ref_grad, = torch.autograd.grad(ref, x, upstream)
        torch.testing.assert_close(grad, ref_grad)
        assert torch.equal(_bits(grad), _bits(sliced_grad))
        assert grad[..., v:].count_nonzero() == 0
        assert grad[targets == -1].count_nonzero() == 0


def test_padded_softcap_input_guards():
    pytest.importorskip("triton")
    from nanochat.training_routes.softcap_ce import softcap_ce

    # CPU preflight keeps a failing asynchronous device assertion off the CUDA stream.
    x = torch.zeros(2, 16)
    labels = torch.tensor([0, 12])
    for v in (0, -1, 17, True, 13.5):
        with pytest.raises(ValueError, match="vocab_size"):
            softcap_ce(x, labels, "sum", vocab_size=v)
    with pytest.raises(ValueError, match="target"):
        softcap_ce(x, labels[:1], "sum", vocab_size=13)
    for target in (-2, 13):
        with pytest.raises(RuntimeError, match="invalid CE target"):
            softcap_ce(x, torch.tensor([0, target]), "sum", vocab_size=13)
    huge = torch.empty((2, 2**30), device="meta")
    with pytest.raises(ValueError, match="32-bit"):
        softcap_ce(huge, labels, "sum")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("v,p", [(4088, 4096), (13000, 13056), (16376, 16384), (16384, 16384)])
def test_bf16_backward_matches_saved_fp32_gradient(v, p):
    """Cover partial and complete tiles with arbitrary upstream loss gradients."""
    pytest.importorskip("triton")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires CUDA BF16")
    from nanochat.training_routes.softcap_ce import softcap_ce

    rng = torch.Generator(device="cuda").manual_seed(2178)
    x = torch.randn(127, p, dtype=torch.bfloat16, device="cuda", generator=rng) * 9.25
    x.requires_grad_()
    labels = torch.randint(v, (len(x),), device="cuda", generator=rng)
    labels[::7] = -1
    scale = torch.randn(len(x), 3, device="cuda", generator=rng)[:, 1]

    # An extra tile forces the stored FP32 gradient path for the same logits.
    wide = F.pad(x.detach(), (0, 16448 - p), value=float("nan")).requires_grad_()
    actual = softcap_ce(x, labels, "none", vocab_size=v)
    saved = softcap_ce(wide, labels, "none", vocab_size=v)
    dx, = torch.autograd.grad(actual, x, scale)
    ref, = torch.autograd.grad(saved, wide, scale)
    assert torch.equal(_bits(actual), _bits(saved))
    assert torch.equal(_bits(dx), _bits(ref[:, :p]))
    assert dx[:, v:].count_nonzero() == 0
