"""Differential attention keeps the RMS scale when its coefficient is large."""

import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.projections import DifferentialAttention, _differential_mix
from nanochat.gpt import GPTConfig


@pytest.mark.parametrize("positive,negative,value", [
    (3.5, 0., 1e-20), (0., 3.5, 1e-20), (3.5, 3.49998, 1e-30),
    (3.5, 3.5, 1e-20), (3.5, 3.5, 1.), (3.5, 0., 0.), (3.5, 3.5, 0.),
])
def test_large_differential_coefficient_preserves_rms_scale(positive, negative, value):
    cfg = GPTConfig(n_layer=1, n_head=4, n_kv_head=4, n_embd=64, attention_variant="differential")
    layer = DifferentialAttention(cfg, 0)
    with torch.no_grad():
        layer.lambda_vectors[:2].fill_(positive)
        layer.lambda_vectors[2:].fill_(negative)
    q = torch.zeros(1, 1, 4, 16)
    v = torch.full_like(q, value).requires_grad_()
    visible = torch.ones((1, 1, 1), dtype=torch.bool)
    actual = layer.attend(None, q, q, v, None, visible)
    a, b, c, d = layer.lambda_vectors.detach().double().unbind()
    weight = (a @ b).exp() - (c @ d).exp() + layer.lambda_init
    expected = (1 - layer.lambda_init) * F.rms_norm((1 - weight) * v.detach().double(), (16,), eps=1e-5)
    torch.testing.assert_close(actual, expected.float(), atol=1e-6, rtol=1e-6)
    actual[..., ::2].sum().backward()
    assert v.grad.isfinite().all() and layer.lambda_vectors.grad.isfinite().all()


def test_differential_ordinary_coefficients_match_original_outputs_and_gradients():
    generator = torch.Generator().manual_seed(42)
    first = torch.randn(3, 4, generator=generator).requires_grad_()
    second = torch.randn(3, 4, generator=generator).requires_grad_()
    positive = torch.tensor(.13, requires_grad=True)
    negative = torch.tensor(-.07, requires_grad=True)
    actual = _differential_mix(first, second, positive, negative, .2)
    weight = positive.exp() - negative.exp() + .2
    expected = F.rms_norm(first - weight * second, (4,), eps=1e-5)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    inputs = (first, second, positive, negative)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs),
                               atol=0, rtol=0)


@pytest.mark.parametrize("p,n,scale", [(40., 0., 1.), (0., 40., 1.), (98., 0., 1e15)])
def test_differential_zero_second_read_preserves_representable_gradient(p, n, scale):
    first = (torch.tensor([[1., -2., 3., -4.]]) * scale).requires_grad_()
    second = torch.zeros_like(first, requires_grad=True)
    positive, negative = torch.tensor(p), torch.tensor(n)
    actual = _differential_mix(first, second, positive, negative, .2)
    coefficient = positive.double().exp() - negative.double().exp() + .2
    expected = F.rms_norm(first.double() - coefficient * second.double(), (4,), eps=1e-5)
    torch.testing.assert_close(actual, expected.float())
    left = torch.autograd.grad(actual.sum(), second)[0]
    right = torch.autograd.grad(expected.sum(), second)[0]
    assert right.isfinite().all() and right.abs().amax() > 1e16
    torch.testing.assert_close(left, right, atol=0, rtol=1e-5)


@pytest.mark.parametrize("p,n", [(32., 0.), (0., 32.)])
def test_differential_preserves_coefficient_gradient_at_scaling_boundary(p, n):
    first = torch.zeros((1, 4))
    second = torch.tensor([[1., -2., 3., -4.]]) * 1e-17
    positive = torch.tensor(p, requires_grad=True)
    negative = torch.tensor(n, requires_grad=True)
    actual = _differential_mix(first, second, positive, negative, .2)
    coefficient = positive.double().exp() - negative.double().exp() + .2
    expected = F.rms_norm(first.double() - coefficient * second.double(), (4,), eps=1e-5)
    torch.testing.assert_close(actual, expected.float(), atol=1e-6, rtol=1e-6)
    dominant = positive if p > n else negative
    left = torch.autograd.grad(actual.sum(), dominant)[0]
    right = torch.autograd.grad(expected.sum(), dominant)[0]
    assert right.abs() > .1
    torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-6)
