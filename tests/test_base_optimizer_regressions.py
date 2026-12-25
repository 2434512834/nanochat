"""BASE Muon schedule and shared optimizer write diagnostics."""

import pytest
import torch

from nanochat.training_routes.decay import base_muon_momentum
from nanochat.training_routes.update_watch import watch_updates


@pytest.mark.parametrize("steps", [401, 500])
def test_short_muon_ramp_meets_decay_without_a_second_transition(steps):
    start = steps - round(steps * 0.65)
    values = [base_muon_momentum(i, steps, 0.65) for i in range(steps)]
    assert values[0] == 0.85
    assert values[start] == 0.97
    assert values[-1] == pytest.approx(0.90 + 0.07 / (steps - start))
    for i in range(1, steps):
        expected = 0.12 / start if i <= start else -0.07 / (steps - start)
        assert values[i] - values[i - 1] == pytest.approx(expected)


def test_muon_long_run_and_legacy_resume_keep_fixed_ramp():
    for i in (0, 399, 400, 1750, 4999):
        assert base_muon_momentum(i, 5000, 0.65) == base_muon_momentum(i, 5000, 0.65, legacy=True)
    assert base_muon_momentum(399, 401, 0.65, legacy=True) == pytest.approx(0.9697)
    assert base_muon_momentum(400, 401, 0.65, legacy=True) == pytest.approx(0.90 + 0.07 / 261)
    assert base_muon_momentum(400, 5000, 0.0) == 0.97


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_muon_full_warmdown_keeps_initial_update(steps):
    values = [base_muon_momentum(i, steps, 1.0) for i in range(steps)]
    assert values[0] == 0.85
    assert all(0.90 <= value <= 0.97 for value in values[1:])


@pytest.mark.parametrize("first,second", [
    ("cpu", "cpu"),
    pytest.param("cpu", "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("cuda:0", "cuda:1", marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")),
])
def test_watch_updates_combines_devices_and_warns_once_per_stalled_group(first, second):
    def parameter(device, initial=1.0):
        p = torch.nn.Parameter(torch.full((8,), initial, device=device, dtype=torch.float32))
        p.grad = torch.ones_like(p)
        return p

    # At this LR a unit gradient changes zero but rounds away at one. Only
    # group 1 changes, and only on its second device.
    changed = parameter(second, 0.0)
    optimizer = torch.optim.SGD([
        {"params": [parameter(first), parameter(second)]},
        {"params": [parameter(first), changed]},
        {"params": [parameter(first)]},
        {"params": [parameter(second)]},
    ], lr=1e-12, foreach=False)
    watch_updates(optimizer)
    with pytest.warns(RuntimeWarning, match="no sampled parameter change") as caught:
        optimizer.step()
    assert changed.ne(0).all()
    messages = [str(w.message) for w in caught if w.category is RuntimeWarning]
    assert len(messages) == 3
    for index, message in zip((0, 2, 3), messages, strict=True):
        assert message.startswith(f"Optimizer group {index} ")
