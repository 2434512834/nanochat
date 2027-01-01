"""Account for cumulative GPU time across training attempts."""

import math
import time
from typing import Callable


class BudgetGuard:
    """Decide whether another complete optimizer step fits the campaign cap.

    ``spent_gpu_seconds`` is the amount charged by prior runs. During this run,
    elapsed wall seconds are multiplied by ``gpu_count``. The reserve is wall
    time for the final checkpoint and required evaluation. All ranks must make
    the same stop decision at a step boundary before a distributed collective.
    """

    def __init__(
        self,
        total_gpu_seconds: float,
        *,
        spent_gpu_seconds: float = 0.0,
        gpu_count: int = 1,
        reserve_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(total_gpu_seconds) or total_gpu_seconds <= 0:
            raise ValueError("total_gpu_seconds must be positive and finite")
        if not math.isfinite(spent_gpu_seconds) or spent_gpu_seconds < 0:
            raise ValueError("spent_gpu_seconds must be finite and nonnegative")
        if spent_gpu_seconds >= total_gpu_seconds:
            raise ValueError("campaign GPU budget is already exhausted")
        if gpu_count < 1:
            raise ValueError("gpu_count must be positive")
        if not math.isfinite(reserve_seconds) or reserve_seconds < 0:
            raise ValueError("reserve_seconds must be finite and nonnegative")
        self.total_gpu_seconds = float(total_gpu_seconds)
        self.spent_gpu_seconds = float(spent_gpu_seconds)
        self.gpu_count = gpu_count
        self.reserve_seconds = float(reserve_seconds)
        self._clock = clock
        self._started = clock()

    @property
    def used_gpu_seconds(self) -> float:
        return self.spent_gpu_seconds + max(0.0, self._clock() - self._started) * self.gpu_count

    @property
    def remaining_gpu_seconds(self) -> float:
        return max(0.0, self.total_gpu_seconds - self.used_gpu_seconds)

    @property
    def remaining_wall_seconds(self) -> float:
        return self.remaining_gpu_seconds / self.gpu_count

    def can_start_step(self, expected_step_seconds: float = 0.0) -> bool:
        """Return false early enough to leave room for save and evaluation.

        Pass a conservative complete-step upper bound, not an average. An
        outlier can still overrun; a process watchdog is needed if the budget
        is an externally enforced exact deadline.
        """
        if not math.isfinite(expected_step_seconds) or expected_step_seconds < 0:
            raise ValueError("expected_step_seconds must be finite and nonnegative")
        return self.remaining_wall_seconds > self.reserve_seconds + expected_step_seconds

    def snapshot(self, *, completed_steps: int, budget_stopped: bool) -> dict:
        if completed_steps < 0:
            raise ValueError("completed_steps must be nonnegative")
        return {
            "total_gpu_seconds": self.total_gpu_seconds,
            "used_gpu_seconds": self.used_gpu_seconds,
            "remaining_gpu_seconds": self.remaining_gpu_seconds,
            "gpu_count": self.gpu_count,
            "reserve_seconds": self.reserve_seconds,
            "completed_steps": completed_steps,
            "budget_stopped": budget_stopped,
            "schedule_complete": not budget_stopped,
        }
