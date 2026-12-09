"""Independent loss and AdamW checks for a weighted, padded accumulation window."""

import pytest
import torch
import torch.nn.functional as F

from nanochat.model.gpt_loss import LossOptions, compute_language_model_loss


@pytest.mark.parametrize("chunk_size", [1, 2, 4, 8])
@pytest.mark.parametrize("weighted", [False, True])
def test_chunked_multistep_matches_fp64_math(chunk_size, weighted):
    hidden = torch.tensor(
        [[[.25, -.5], [.75, .5], [.5, .25], [-.25, -.75], [.125, .75], [-1., .375], [.5, -.25]]]
    )
    targets = torch.tensor([[2, -1, 1, 0, -1, 2, 1]])
    mask = torch.tensor([[True, True, False, True, False, True, True]])
    weights = torch.tensor([[.25, 3., .5, 2., 1., 0., 1.5]]) if weighted else None
    valid = (targets != -1) & mask
    if weights is not None:
        valid &= weights > 0
    token_weights = weights[valid].double() if weighted else torch.ones(int(valid.sum()), dtype=torch.float64)
    denominator = token_weights.sum()
    initial = torch.tensor([[.125, -.25], [.25, .375], [-.5, .125]])
    full, chunked = [torch.nn.Parameter(initial.clone()) for _ in range(2)]
    lr, betas, eps, decay = .003, (.9, .95), 1e-8, .07
    optimizers = [torch.optim.AdamW([w], lr=lr, betas=betas, eps=eps, weight_decay=decay) for w in (full, chunked)]
    moments = [[torch.zeros_like(initial, dtype=torch.float64) for _ in range(2)] for _ in range(2)]

    for step in range(1, 5):
        for weight, optimizer, impl, state in zip(
            (full, chunked), optimizers, ("full", "chunked"), moments, strict=True,
        ):
            ref_hidden = hidden.double().requires_grad_()
            ref_weight = weight.detach().double().requires_grad_()
            logits = F.linear(ref_hidden[valid], ref_weight)
            ref_values = -logits.log_softmax(-1).gather(1, targets[valid][:, None]).squeeze(1)
            ref_sum = (ref_values * token_weights).sum()
            ref_loss = ref_sum / denominator
            ref_grad = torch.autograd.grad(ref_loss, (ref_hidden, ref_weight))

            current_hidden = hidden.clone().requires_grad_()

            def project(values, *, upcast, projection_weight=weight):
                return F.linear(values, projection_weight)

            for reduction, reference in (("sum", ref_sum), ("mean", ref_loss)):
                result = compute_language_model_loss(
                    project, current_hidden, targets, LossOptions(
                        implementation=impl, reduction=reduction, chunk_size=chunk_size,
                    ),
                    training=True, loss_mask=mask, token_weights=weights,
                )
                torch.testing.assert_close(result.double(), reference, atol=2e-7, rtol=2e-5)
            optimizer.zero_grad(set_to_none=True)
            result.backward()
            for grad, reference in zip((current_hidden.grad, weight.grad), ref_grad, strict=True):
                torch.testing.assert_close(grad.double(), reference, atol=2e-7, rtol=2e-5)

            first, second = state
            grad = weight.grad.double()
            first.mul_(betas[0]).add_(grad, alpha=1 - betas[0])
            second.mul_(betas[1]).addcmul_(grad, grad, value=1 - betas[1])
            reference_delta = -lr * (first / (1 - betas[0] ** step)) / (
                (second / (1 - betas[1] ** step)).sqrt() + eps
            )
            expected = weight.detach().double() * (1 - lr * decay) + reference_delta
            optimizer.step()
            torch.testing.assert_close(weight, expected.float())
            torch.testing.assert_close(optimizer.state[weight]["exp_avg"].double(), first)
            torch.testing.assert_close(optimizer.state[weight]["exp_avg_sq"].double(), second)
        torch.testing.assert_close(full, chunked, atol=2e-7, rtol=2e-5)
