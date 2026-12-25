"""Regression coverage for the GSM8K RL schedule and policy update probe."""
import runpy
import sys

import pytest
import torch

from scripts.chat_rl_config import validate_optimizer_lrs
from scripts.chat_rl_diagnostics import PolicyAudit, reduce_action_stats
from scripts.chat_rl_state import capture_training_rng


def test_rl_entry_rejects_zero_multiplier_before_loading_or_publishing(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", [
        "chat_rl", "--device-type=cpu", "--compute-dtype=float32", "--init-lr-frac=0",
    ])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("scripts.chat_rl", run_name="__main__")
    assert error.value.code == 2
    assert "--init-lr-frac must be positive" in capsys.readouterr().err
    assert not list(tmp_path.rglob("labels.json"))


def test_rl_requires_a_positive_rate_on_a_trainable_group():
    frozen = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    active = torch.nn.Parameter(torch.ones(1))
    groups = [
        dict(params=[frozen], lr=0.1, initial_lr=0.1),
        dict(params=[active], lr=0., initial_lr=0.),
    ]
    with pytest.raises(ValueError, match="positive learning rate"):
        validate_optimizer_lrs(groups[1:], [0.])
    with pytest.raises(ValueError, match="positive learning rate"):
        validate_optimizer_lrs(groups, [0.1, 0.])
    frozen.requires_grad_(True)
    groups[0]["lr"] = 0.05
    validate_optimizer_lrs(groups, [0.1, 0.])
    groups[0]["lr"] = 0.
    with pytest.raises(ValueError, match="learning rate"):
        validate_optimizer_lrs(groups, [0.1, 0.])
    groups[0]["initial_lr"] = 0.
    with pytest.raises(ValueError, match="initial_lr"):
        validate_optimizer_lrs(groups, [0.1, 0.])


class _DropoutPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))
        self.dropout = torch.nn.Dropout(0.5)
        self.frozen = torch.nn.Identity().eval()

    def forward(self, inputs, targets, *, loss_reduction):
        assert loss_reduction == "none"
        torch.rand(1)  # Even an eval-mode forward can consume RNG.
        return self.weight * self.dropout(inputs.float())


def test_rl_update_replay_uses_matched_eval_forwards_and_preserves_training_state():
    model = _DropoutPolicy()
    inputs = torch.ones(1, 3, dtype=torch.long)
    targets = torch.tensor([[1, -1, 1]])
    logp = -model(inputs, targets, loss_reduction="none")
    audit = PolicyAudit()
    # The cached rollout can differ from both full-sequence evaluation and
    # stochastic training. Neither discrepancy is a parameter update.
    audit.record(inputs, targets, logp, [{"sampled_logps": [-1.25, -1.25]}])
    (-logp.sum()).backward()
    grad = model.weight.grad.clone()
    rng = capture_training_rng("cpu")
    audit.capture_before(model, "cpu")
    unchanged = reduce_action_stats(audit.measure(model, "cpu"), False)
    assert unchanged["probe_sampled_actions"] == 2
    assert unchanged["rollout_train_logp_mae"] > 0
    assert unchanged["sampled_logp_update_max_abs"] == 0
    with torch.no_grad():
        model.weight.add_(0.5)
    changed = reduce_action_stats(audit.measure(model, "cpu"), False)
    assert changed["sampled_logp_update_mae"] == 0.5
    assert changed["sampled_logp_after_minus_before"] == -0.5
    assert torch.equal(model.weight.grad, grad)
    assert capture_training_rng("cpu") == rng
    assert model.training and model.dropout.training and not model.frozen.training
