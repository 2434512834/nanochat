import pytest
import torch

from nanochat.post_training.rl_objective import (
    kl_regularized_advantages,
    token_level_approximate_kl,
    token_level_policy_gradient_sum,
)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), -1000.0])
def test_masked_rl_values_match_physically_removed_tokens(invalid):
    logp = torch.tensor([[-0.5, invalid], [invalid, invalid]], requires_grad=True)
    reference_logp = torch.tensor([[-1.0, 0.0], [0.0, 0.0]])
    advantages = torch.tensor([2.0, invalid], requires_grad=True)
    mask = torch.tensor([[True, False], [False, False]])
    valid_logp = logp[:1, :1]
    valid_reference = reference_logp[:1, :1]
    valid_mask = torch.ones_like(valid_logp, dtype=torch.bool)
    regularized, ratio = kl_regularized_advantages(advantages, logp, reference_logp, mask, 0.1)
    expected_regularized, expected_ratio = kl_regularized_advantages(
        advantages[:1], valid_logp, valid_reference, valid_mask, 0.1,
    )
    torch.testing.assert_close(regularized[:1], expected_regularized)
    torch.testing.assert_close(ratio, expected_ratio)
    torch.testing.assert_close(
        token_level_approximate_kl(logp, reference_logp, mask),
        token_level_approximate_kl(valid_logp, valid_reference, valid_mask),
    )
    loss, count = token_level_policy_gradient_sum(logp, regularized, mask)
    expected = (valid_logp * expected_regularized).sum()
    torch.testing.assert_close(loss, expected)
    assert count.item() == 1
    expected_grads = torch.autograd.grad(expected, (logp, advantages), retain_graph=True)
    for observed, wanted in zip(torch.autograd.grad(loss, (logp, advantages)), expected_grads):
        torch.testing.assert_close(observed, wanted)


def test_rl_policy_does_not_hide_nonfinite_supervised_values():
    logp = torch.tensor([[float("nan")]])
    loss, _ = token_level_policy_gradient_sum(logp, torch.ones(1), torch.ones_like(logp, dtype=torch.bool))
    assert torch.isnan(loss)


def test_rl_policy_empty_mask_produces_zero_loss_and_gradients():
    logp = torch.full((2, 3), float("nan"), requires_grad=True)
    advantages = torch.full((2,), float("inf"), requires_grad=True)
    mask = torch.zeros_like(logp, dtype=torch.bool)
    loss, count = token_level_policy_gradient_sum(logp, advantages, mask)
    assert loss.item() == count.item() == 0
    for grad in torch.autograd.grad(loss, (logp, advantages)):
        torch.testing.assert_close(grad, torch.zeros_like(grad))


def test_masked_rl_policy_matches_reference_adamw_update_and_state():
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    mask = torch.tensor([[True, False]])
    actual = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
    reference = torch.nn.Parameter(actual.detach().clone())
    optimizer = torch.optim.AdamW([actual], lr=0.01)
    reference_optimizer = torch.optim.AdamW([reference], lr=0.01)
    for invalid in (float("nan"), float("inf"), -float("inf")):
        optimizer.zero_grad()
        reference_optimizer.zero_grad()
        logp = (features @ actual).unsqueeze(0).masked_fill(~mask, invalid)
        objective, _ = token_level_policy_gradient_sum(logp, torch.tensor([2.0]), mask)
        objective.backward()
        (2 * (features[:1] @ reference).sum()).backward()
        torch.testing.assert_close(actual.grad, reference.grad)
        optimizer.step()
        reference_optimizer.step()
        torch.testing.assert_close(actual, reference)
        for key, expected in reference_optimizer.state[reference].items():
            torch.testing.assert_close(optimizer.state[actual][key], expected)
