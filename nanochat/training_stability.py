"""Small, deterministic runtime guards for long training runs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MinMetricUpdate:
    """Result of updating a lower-is-better validation metric."""

    best_value: float
    best_step: int | None
    exact_improved: bool
    meaningful_improved: bool
    bad_evals: int
    should_stop: bool


def all_ranks_nonfinite(local_bad, *, device, distributed):
    """Synchronize a local non-finite flag with MAX over the default group."""
    if not isinstance(distributed, bool):
        raise TypeError("distributed must be boolean")
    if isinstance(local_bad, torch.Tensor):
        if local_bad.numel() != 1:
            raise ValueError("local non-finite flag tensor must be scalar")
        flag = local_bad.to(device=device, dtype=torch.int32)
    else:
        flag = torch.tensor(int(local_bad), dtype=torch.int32, device=device)
    if distributed:
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    return bool(flag.item())


def remaining_training_updates(completed_steps, total_steps):
    """Validate resume progress and return the number of updates still due.

    Treating a completed checkpoint as a fresh training invocation is a common
    zero-step false success. A checkpoint beyond the requested horizon is even
    worse for loops that terminate only on equality.
    """
    for name, value in (
        ("completed_steps", completed_steps),
        ("total_steps", total_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if completed_steps < 0:
        raise ValueError("completed_steps must be non-negative")
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if completed_steps >= total_steps:
        raise ValueError(
            "checkpoint already reached or exceeded the requested training horizon: "
            f"completed_steps={completed_steps}, total_steps={total_steps}; "
            "increase the horizon or start a new run"
        )
    return total_steps - completed_steps


def update_min_metric(
    value,
    step,
    *,
    best_value=float("inf"),
    best_step=None,
    bad_evals=0,
    patience=-1,
    min_delta=0.0,
) -> MinMetricUpdate:
    """Update best-checkpoint and early-stop state for a minimized metric.

    Every exact improvement is eligible for a best checkpoint. Early stopping
    resets only for an improvement of at least ``min_delta``; this prevents tiny
    validation noise from extending a run indefinitely.
    """
    value = float(value)
    best_value = float(best_value)
    if not math.isfinite(value):
        raise ValueError("validation metric must be finite")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if best_step is not None and (
        isinstance(best_step, bool) or not isinstance(best_step, int) or best_step < 0
    ):
        raise ValueError("best_step must be None or a non-negative integer")
    if isinstance(bad_evals, bool) or not isinstance(bad_evals, int) or bad_evals < 0:
        raise ValueError("bad_evals must be a non-negative integer")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < -1:
        raise ValueError("patience must be -1 or a non-negative integer")
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and non-negative")

    previous_best = best_value
    exact_improved = value < previous_best
    meaningful_improved = value < previous_best - min_delta
    if exact_improved:
        best_value = value
        best_step = step

    has_baseline = math.isfinite(previous_best)
    if not has_baseline or meaningful_improved or (min_delta == 0 and exact_improved):
        bad_evals = 0
    elif step > 0:
        bad_evals += 1
    should_stop = patience >= 0 and bad_evals > 0 and bad_evals >= patience
    return MinMetricUpdate(
        best_value=best_value,
        best_step=best_step,
        exact_improved=exact_improved,
        meaningful_improved=meaningful_improved,
        bad_evals=bad_evals,
        should_stop=should_stop,
    )
