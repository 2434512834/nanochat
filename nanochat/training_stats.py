"""Utilities for measuring steady-state training steps."""

import math
import time


class CompileTimer:
    """Measure PyTorch's outer compile and graph capture events."""

    def __init__(self):
        self.seconds = 0.0
        self.started = 0.0

    def start(self, _):
        self.started = time.perf_counter()

    def stop(self, _):
        self.seconds += time.perf_counter() - self.started


class TrainingStepWindow:
    def __init__(self, warmup_steps):
        self.warmup_remaining = warmup_steps
        self.samples = []

    def record_step(self, seconds, *, compiled=False):
        if self.warmup_remaining:
            self.warmup_remaining -= 1
        else:
            # A compilation on any rank invalidates the step for throughput measurement.
            self.samples.append(math.inf if compiled else seconds)

    def summarize(self, max_across_ranks):
        if not self.samples:
            return 0, 0.0
        step_times = [
            seconds for seconds in max_across_ranks(self.samples) if math.isfinite(seconds)
        ]
        self.samples.clear()
        return len(step_times), sum(step_times)
