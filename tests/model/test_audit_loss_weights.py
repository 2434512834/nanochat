import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from nanochat.model.gpt_loss import LossOptions, compute_language_model_loss


IMPLEMENTATIONS = (
    "full", "valid_only", "chunked", "chunked_valid_only",
    "chunked_global", "chunked_valid_only_global",
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_weighted_mean_preserves_supervision_across_weight_scales(device, dtype, implementation):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    logits = torch.tensor([[[1., 0.], [0., 2.], [2., 0.], [0., 1.]]] * 2,
                          device=device, dtype=dtype, requires_grad=True)
    targets = torch.tensor([[0, 1, 1, 0], [1, 1, 0, 0]], device=device)
    mask = torch.tensor([[True, True, False, True], [True, True, False, True]], device=device)

    for weights, loss_mask in (
        (torch.tensor([[1., 0., 3., .5]] * 2, device=device), mask),
        (torch.full_like(targets, 1e-50, dtype=torch.float64), mask),
        (torch.full_like(targets, 1e38, dtype=torch.float32), mask),
        (torch.tensor([[1e-50, 1e38, 0., 2e38]] * 2, device=device, dtype=torch.float64), mask),
        (torch.zeros_like(targets, dtype=torch.float32), mask),
        (torch.ones_like(targets, dtype=torch.float32), torch.zeros_like(mask)),
    ):
        loss = compute_language_model_loss(
            lambda rows, upcast: rows.float(), logits, targets,
            LossOptions(implementation=implementation, chunk_size=2, z_loss_coeff=0.01),
            training=True, loss_mask=loss_mask, token_weights=weights,
        )
        ref_logits = logits.detach().double().requires_grad_()
        ref_weights = weights.double() * loss_mask
        terms = F.cross_entropy(ref_logits.flatten(0, 1), targets.flatten(), reduction="none")
        terms = terms + 0.01 * ref_logits.flatten(0, 1).logsumexp(-1).square()
        denominator = ref_weights.sum()
        expected = (terms * ref_weights.flatten()).sum() / torch.where(denominator > 0, denominator, 1.)
        grad = torch.autograd.grad(loss, logits)[0]
        ref_grad = torch.autograd.grad(expected, ref_logits)[0].to(dtype)
        torch.testing.assert_close(loss, expected.float(), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(grad, ref_grad, rtol=1e-3, atol=1e-7)
        assert bool(grad.any()) == bool(denominator)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("weight", [float("inf"), float("nan"), -1.])
def test_weighted_mean_rejects_nonfinite_or_negative_weights(implementation, weight):
    logits = torch.ones((1, 1, 2), requires_grad=True)
    with pytest.raises(ValueError, match="finite and non-negative"):
        compute_language_model_loss(
            lambda rows, upcast: rows, logits, torch.zeros((1, 1), dtype=torch.long),
            LossOptions(implementation=implementation), training=True,
            token_weights=torch.tensor([[weight]]),
        )


def test_weighted_loss_rejects_positive_means_outside_its_result_range():
    logits = torch.tensor([[[200., 0.], [0., 1.]]])
    with pytest.raises(FloatingPointError, match="outside the FP32 result range"):
        compute_language_model_loss(
            lambda rows, upcast: rows, logits, torch.zeros((1, 2), dtype=torch.long),
            LossOptions(), training=True, token_weights=torch.tensor([[1., 1e-100]], dtype=torch.float64),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nonfinite_weights_raise_in_isolated_cuda_process():
    script = """
import torch
from nanochat.model.gpt_loss import LossOptions, compute_language_model_loss
logits = torch.ones((1, 1, 2), device='cuda')
try:
    compute_language_model_loss(lambda rows, upcast: rows, logits,
        torch.zeros((1, 1), device='cuda', dtype=torch.long), LossOptions(),
        training=True, token_weights=torch.full((1, 1), float('inf'), device='cuda'))
    torch.cuda.synchronize()
except RuntimeError as error:
    assert 'device-side assert' in str(error)
else:
    raise AssertionError('accepted nonfinite weights')
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
