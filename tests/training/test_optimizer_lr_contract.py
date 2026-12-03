import copy

import torch

from nanochat.post_training.rl_objective import token_level_policy_gradient_sum
from nanochat.runtime.schedules import apply_lr_multiplier, token_clock_warmup_warmdown_multiplier


def test_adamw_zero_lr_changes_state_but_not_weights():
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    optimizer.param_groups[0]["initial_lr"] = 0.01
    parameter.grad = torch.ones_like(parameter)
    before = parameter.detach().clone()
    apply_lr_multiplier(optimizer.param_groups, 0.0)
    optimizer.step()
    assert torch.equal(parameter.detach(), before)
    assert optimizer.state[parameter]["step"].item() == 1
    assert optimizer.state[parameter]["exp_avg"].abs().sum().item() > 0
    apply_lr_multiplier(optimizer.param_groups, 1.0)
    optimizer.step()
    assert not torch.equal(parameter.detach(), before)


def test_reinforce_policy_and_value_head_optimizer_updates():
    policy = torch.nn.Parameter(torch.tensor([0.1, -0.1]))
    value = torch.nn.Parameter(torch.tensor([0.0]))
    policy_optimizer = torch.optim.AdamW([policy], lr=0.01)
    value_optimizer = torch.optim.AdamW([value], lr=0.02)
    for optimizer in (policy_optimizer, value_optimizer):
        optimizer.param_groups[0]["base_lr"] = optimizer.param_groups[0]["lr"]
        apply_lr_multiplier(optimizer.param_groups, 0.5, base_key="base_lr")
    logp = torch.log_softmax(policy, dim=0).reshape(2, 1)
    objective, count = token_level_policy_gradient_sum(
        logp, torch.tensor([0.5, -0.5]), torch.ones((2, 1), dtype=torch.bool)
    )
    loss = -objective / count + (value - 1).square().mean()
    loss.backward()
    assert policy.grad.abs().sum().item() > 0
    assert value.grad.abs().sum().item() > 0
    before_policy = policy.detach().clone()
    before_value = value.detach().clone()
    policy_optimizer.step()
    value_optimizer.step()
    assert not torch.equal(policy.detach(), before_policy)
    assert not torch.equal(value.detach(), before_value)


def test_adamw_resume_reproduces_lr_sequence_and_weights():
    schedule = [(0, 32), (2, 64), (4, 128)]

    def make_optimizer(parameter):
        optimizer = torch.optim.AdamW([parameter], lr=0.01)
        optimizer.param_groups[0]["initial_lr"] = 0.01
        return optimizer

    def run(parameter, optimizer, start, stop):
        rates = []
        for step in range(start, stop):
            multiplier = token_clock_warmup_warmdown_multiplier(
                step, 6, 2, 3, 0.05, schedule, 32
            )
            rates.extend(apply_lr_multiplier(optimizer.param_groups, multiplier))
            parameter.grad = torch.ones_like(parameter) * (step + 1)
            optimizer.step()
        return rates

    continuous = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    continuous_lr = run(continuous, make_optimizer(continuous), 0, 6)
    interrupted = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    first_optimizer = make_optimizer(interrupted)
    before_resume_lr = run(interrupted, first_optimizer, 0, 3)
    state = copy.deepcopy(first_optimizer.state_dict())
    restored = torch.nn.Parameter(interrupted.detach().clone())
    restored_optimizer = make_optimizer(restored)
    restored_optimizer.load_state_dict(state)
    resumed_lr = run(restored, restored_optimizer, 3, 6)
    assert continuous_lr == before_resume_lr + resumed_lr
    assert torch.equal(continuous.detach(), restored.detach())
