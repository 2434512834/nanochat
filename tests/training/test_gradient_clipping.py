import pytest
import torch

from nanochat.runtime.training_runtime import clip_grad_norm_and_check_, reduce_mean_and_any


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_overflowed_clip_norm_blocks_update_even_when_clipped_gradients_are_finite(device, dtype):
    parameter = torch.nn.Parameter(torch.zeros(2, device=device, dtype=dtype))
    parameter.grad = torch.full_like(parameter, 1e30)
    loss = torch.ones((), device=device)
    norm, bad_grad = clip_grad_norm_and_check_([parameter], 1.0)
    assert torch.isinf(norm)
    assert torch.count_nonzero(parameter.grad) == 0
    _, found_bad = reduce_mean_and_any(loss, bad_grad, world_size=1, distributed=False)
    assert found_bad


def test_finite_clip_norm_preserves_normal_update():
    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([3.0, 4.0])
    norm, bad_grad = clip_grad_norm_and_check_([parameter], 1.0)
    assert not bad_grad
    torch.testing.assert_close(norm, torch.tensor(5.0))
    torch.testing.assert_close(parameter.grad, torch.tensor([0.6, 0.8]))
