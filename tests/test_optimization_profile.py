"""Budget and live-step profiling contracts for bounded optimization runs."""

import json

import pytest
import torch

from scripts.optimization_profile import BudgetGuard, TrainingStepProfiler


def test_budget_guard_reserve_and_resume_accounting():
    now = [100.0]
    guard = BudgetGuard(100.0, spent_gpu_seconds=20.0, gpu_count=2,
                        reserve_seconds=5.0, clock=lambda: now[0])
    assert guard.can_start_step(20.0)
    now[0] += 16.0
    assert guard.used_gpu_seconds == 52.0
    assert guard.remaining_wall_seconds == 24.0
    assert not guard.can_start_step(20.0)
    stopped = guard.snapshot(completed_steps=3, budget_stopped=True)
    assert stopped["budget_stopped"] is True
    assert stopped["schedule_complete"] is False

    resumed = BudgetGuard(100.0, spent_gpu_seconds=stopped["used_gpu_seconds"],
                          gpu_count=2, reserve_seconds=5.0, clock=lambda: now[0])
    assert resumed.remaining_wall_seconds == guard.remaining_wall_seconds


def test_budget_guard_rejects_exhausted_budget():
    with pytest.raises(ValueError, match="exhausted"):
        BudgetGuard(2.0, spent_gpu_seconds=2.0)


def test_profiler_close_without_completed_step(tmp_path):
    profiler = TrainingStepProfiler(tmp_path, active_steps=1, use_cuda=False)
    profiler.start()
    profiler.close()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["completed_steps"] == 0
    assert summary["requested_active_steps"] == 1


def test_profiler_trace_covers_successful_optimizer_steps(tmp_path):
    profiler = TrainingStepProfiler(tmp_path, active_steps=1, use_cuda=False)
    weight = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.SGD([weight], lr=0.01)
    profiler.start()
    for _ in range(2):  # one profiler warmup and one active full update
        loss = weight.square().sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        profiler.step()
    profiler.close()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["completed_steps"] == 2
    assert summary["trace_saved"] is True
    assert (tmp_path / "trace.json").stat().st_size > 0
    assert "Optimizer.step" in (tmp_path / "operators.txt").read_text()

