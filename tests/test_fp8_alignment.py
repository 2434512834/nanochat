import pytest
import torch

from nanochat.fp8 import Float8Linear


@pytest.mark.parametrize("tokens", [1, 31, 32])
def test_fp8_token_alignment(tokens):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Requires FP8 CUDA support")
    layer = Float8Linear(128, 128, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, tokens, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    assert y.shape == x.shape
    y.sum().backward()
    for tensor in (x, layer.weight, layer.bias):
        assert torch.isfinite(tensor.grad).all()
    torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, tokens))
