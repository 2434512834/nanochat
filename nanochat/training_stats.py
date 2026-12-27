"""Utilities for measuring steady-state training steps."""

import math
import time


def report_phase_timings(step, phases, *, mode, reduce_max, print0, run, record):
    """Report the slowest rank for each phase in a single collective."""
    timings = dict(zip(phases, reduce_max(list(phases.values())), strict=True))
    details = " | ".join(f"{name}: {seconds:.3f}s" for name, seconds in timings.items())
    print0(f"Timing ({mode}, step {step}): {details}")
    metrics = {f"timing/{mode}/{name}_s": seconds for name, seconds in timings.items()}
    run.log({"step": step, **metrics})
    record("timing", step=step, phases_s=timings)


class CompileTimer:
    """Measure PyTorch's outer compile and graph capture events."""

    def __init__(self):
        self.seconds = 0.0
        self.started = 0.0

    def start(self, _=None):
        self.started = time.perf_counter()

    def stop(self, _=None):
        self.seconds += time.perf_counter() - self.started


class TrainingStepWindow:
    def __init__(self, warmup_steps):
        self.warmup_remaining = warmup_steps
        self.samples = []
        self.tokens = []
        self.all_samples = []
        self.all_seconds = 0.0
        self.all_steps = 0
        self.steps = 0
        self.seconds = 0.0
        self.input_tokens = self.supervised_tokens = 0

    def record_step(self, seconds, *, compiled=False, input_tokens=0, supervised_tokens=0):
        self.all_samples.append(seconds)
        if self.warmup_remaining:
            self.warmup_remaining -= 1
            return False
        else:
            # A compilation on any rank invalidates the step for throughput measurement.
            self.samples.append(math.inf if compiled else seconds)
            self.tokens.append((input_tokens, supervised_tokens))
            return not compiled

    def summarize(self, max_across_ranks):
        if not self.all_samples:
            return 0, 0.0
        all_count = len(self.all_samples)
        reduced = max_across_ranks(self.all_samples + self.samples)
        self.all_steps += all_count
        self.all_seconds += sum(reduced[:all_count])
        self.all_samples.clear()
        # Counts are already global. Filter them with exactly the same mask as time.
        accepted = [(dt, inputs, targets) for dt, (inputs, targets) in
                    zip(reduced[all_count:], self.tokens, strict=True)
                    if math.isfinite(dt) and dt > 0]
        self.samples.clear()
        self.tokens.clear()
        elapsed = sum(row[0] for row in accepted)
        self.steps += len(accepted)
        self.seconds += elapsed
        self.input_tokens += sum(row[1] for row in accepted)
        self.supervised_tokens += sum(row[2] for row in accepted)
        return len(accepted), elapsed

    def metrics(self):
        result = {"train/launch_update_steps": self.all_steps,
                  "train/launch_update_seconds": self.all_seconds}
        if not self.steps:
            return result | {"train/run_steady_steps": 0, "train/run_steady_seconds": None,
                             "train/run_steady_tok_per_sec": None,
                             "train/run_steady_supervised_tok_per_sec": None,
                             "train/run_steady_unavailable_reason": "no updates after warmup and compile filtering"}
        return result | {
            "train/run_steady_steps": self.steps,
            "train/run_steady_seconds": self.seconds,
            "train/run_steady_step_ms": 1000 * self.seconds / self.steps,
            "train/run_steady_tok_per_sec": self.input_tokens / self.seconds,
            "train/run_steady_supervised_tok_per_sec": self.supervised_tokens / self.seconds,
        }


def training_snapshot(window, device, max_across_ranks, wall_seconds):
    """Launch-local throughput and memory. Never reset other consumers' CUDA peaks."""
    stats = window.metrics()
    values = {"train/launch_wall_seconds": wall_seconds}
    if device.type == "cuda":
        import torch
        for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
            values[f"train/{name}_bytes"] = getattr(torch.cuda, name)(device)
    stats.update(zip(values, max_across_ranks(list(values.values())), strict=True))
    return stats
