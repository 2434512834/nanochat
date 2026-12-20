import pytest
import torch
import torch.nn.functional as F

from nanochat.training_routes.chunked_loss import projected_loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_chunked_softcap_matches_reference(dtype, reduction, all_ignored):
    from nanochat.training_routes.softcap_ce import softcap_ce

    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(2, 7, 32, device="cuda", generator=generator, requires_grad=True)
    weight = torch.randn(127, 32, device="cuda", generator=generator, requires_grad=True)
    targets = torch.arange(14, device="cuda").reshape(2, 7)
    targets[:, ::3] = -1
    if all_ignored:
        targets.fill_(-1)

    def project(states):
        return F.linear(states.to(dtype), weight.to(dtype))

    def fused(states, labels, mode):
        return softcap_ce(project(states), labels, mode)

    actual = projected_loss(project, x, targets, 5, reduction, loss_fn=fused)
    logits = 15 * torch.tanh(project(x.flatten(0, 1)).float() / 15)
    if reduction == "mean":
        expected = F.cross_entropy(logits, targets.flatten(), ignore_index=-1, reduction="sum")
        expected = expected / targets.ne(-1).sum().clamp_min(1)
    else:
        expected = F.cross_entropy(logits, targets.flatten(), ignore_index=-1, reduction=reduction)
    torch.testing.assert_close(actual, expected, rtol=0.005, atol=0.005)
    upstream = torch.linspace(0.5, 1.5, 14, device="cuda") if reduction == "none" else None
    actual_grads = torch.autograd.grad(actual, (x, weight), upstream)
    expected_grads = torch.autograd.grad(expected, (x, weight), upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0.025, atol=0.012)
