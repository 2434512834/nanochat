import copy

import torch

from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.gpt_optimizer import build_adamw_optimizer, build_muon_optimizer
from nanochat.model.optim import MuonAdamW
from nanochat.post_training.rl_objective import token_level_policy_gradient_sum
from nanochat.runtime.schedules import apply_lr_multiplier, token_clock_warmup_warmdown_multiplier


def test_muon_non_matrix_decay_overrides_are_independent():
    model = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=16))

    def decays(optimizer):
        return {
            id(parameter): group["weight_decay"]
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

    defaults = decays(build_muon_optimizer(model, compile_optimizer=False))
    assert defaults[id(model.transformer.wte.weight)] == 0.001
    assert defaults[id(model.lm_head.weight)] == 0.01
    optimizer = build_muon_optimizer(
        model, compile_optimizer=False, matrix_weight_decay=0.2,
        embedding_weight_decay=0.0, unembedding_weight_decay=0.03, scalar_weight_decay=0.04,
    )
    overrides = decays(optimizer)
    assert overrides[id(model.transformer.wte.weight)] == 0.0
    assert overrides[id(model.lm_head.weight)] == 0.03
    assert all(overrides[id(param)] == 0.04 for param in model.final_norm.parameters())
    assert {group["weight_decay"] for group in optimizer.param_groups if group["kind"] == "muon"} == {0.2}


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


def test_gpt_optimizers_exclude_frozen_parameters():
    model = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=16))
    model.transformer.wte.requires_grad_(False)
    model.transformer.h[0].requires_grad_(False)
    expected = {id(param) for param in model.parameters() if param.requires_grad}
    for optimizer in (
        build_adamw_optimizer(model, lr=0.01),
        build_muon_optimizer(model, compile_optimizer=False),
    ):
        assert {id(p) for group in optimizer.param_groups for p in group["params"]} == expected


def test_adamw_weighted_large_batch_matches_accumulated_microbatches():
    torch.manual_seed(42)
    model = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=16))
    model.init_weights(embedding_dtype=torch.float32)
    model.compute_dtype = torch.float32
    x = torch.randint(32, (3, 8))
    y = torch.randint(32, (3, 8))
    y[0, 1:] = -1
    y[2, 3:] = -1
    weights = torch.arange(1, 25, dtype=torch.float32).reshape(3, 8) / 4
    denominator = weights.masked_fill(y == -1, 0).sum()

    def train(slices):
        candidate = copy.deepcopy(model)
        optimizer = build_adamw_optimizer(candidate, lr=0.001)
        for rows in slices:
            loss = candidate(x[rows], y[rows], loss_reduction="sum", token_weights=weights[rows])
            (loss / denominator).backward()
        gradients = [parameter.grad.clone() for parameter in candidate.parameters()]
        optimizer.step()
        return gradients, candidate.state_dict()

    expected_gradients, expected_weights = train([slice(0, 3)])
    actual_gradients, actual_weights = train([slice(0, 1), slice(1, 3)])
    torch.testing.assert_close(actual_gradients, expected_gradients, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(actual_weights, expected_weights, atol=2e-6, rtol=1e-5)


def test_muon_resume_preserves_fp32_adamw_moments_on_bf16_parameter():
    param = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    optimizer = MuonAdamW([{"params": [param], "kind": "adamw"}], compile_step=False)
    moment = torch.tensor([0.1234567, 0.9876543])
    optimizer.state[param].update(step=1, exp_avg=moment, exp_avg_sq=moment.square())
    saved = optimizer.state_dict()
    restored_param = torch.nn.Parameter(param.detach().clone())
    restored = MuonAdamW([{"params": [restored_param], "kind": "adamw"}], compile_step=False)
    restored.load_state_dict(saved)
    torch.testing.assert_close(restored.state[restored_param]["exp_avg"], moment, rtol=0, atol=0)
    torch.testing.assert_close(restored.state[restored_param]["exp_avg_sq"], moment.square(), rtol=0, atol=0)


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
