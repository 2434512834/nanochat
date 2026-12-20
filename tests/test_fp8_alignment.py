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


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_triton_fp8_cast(dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Requires FP8 CUDA support")
    pytest.importorskip("triton")
    from nanochat.fp8 import _to_fp8
    from nanochat.fp8_triton import cast_fp8
    # Qwen activations close to a rounding boundary expose a double cast via FP16.
    boundary = torch.tensor([8.125, .154296875, -.154296875, .0771484375, 0.], device="cuda")
    for x in (boundary, torch.zeros(31, 128, device="cuda"), torch.randn(513, 1024, device="cuda").t(),
              torch.randn(1024, 3072, device="cuda")):
        x = x.bfloat16()
        y, inv = cast_fp8(x, dtype)
        ref, ref_inv = _to_fp8(x, dtype)
        torch.testing.assert_close(inv, ref_inv, rtol=1e-6, atol=0)
        torch.testing.assert_close(y.float(), ref.float(), atol=0, rtol=0)
