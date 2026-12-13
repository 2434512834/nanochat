"""Bounded profiling and GPU-budget accounting for Base training.

Call ``TrainingStepProfiler.step`` once per *successful optimizer update*, after
all microbatches and the optimizer step. Start it after compilation/warmup so
the trace describes the live training loop rather than a synthetic surrogate.
The budget guard uses an absolute campaign allowance in GPU-seconds. Its
snapshot must be persisted with each run to account for resume and later runs.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Callable

import torch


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


class TrainingStepProfiler:
    """Capture complete live training steps to a Chrome trace and op summary."""

    def __init__(self, output_dir: str | Path, *, active_steps: int = 3,
                 use_cuda: bool | None = None) -> None:
        if active_steps < 1:
            raise ValueError("active_steps must be positive")
        self.output_dir = Path(output_dir)
        self.active_steps = active_steps
        self.use_cuda = torch.cuda.is_available() if use_cuda is None else use_cuda
        if self.use_cuda and not torch.cuda.is_available():
            raise ValueError("CUDA profiling requested but CUDA is unavailable")
        self.completed_steps = 0
        self._profiler = None
        self._trace_saved = False

    def _write_trace(self, profiler: torch.profiler.profile) -> None:
        profiler.export_chrome_trace(str(self.output_dir / "trace.json"))
        sort_by = "self_cuda_time_total" if self.use_cuda else "self_cpu_time_total"
        table = profiler.key_averages().table(sort_by=sort_by, row_limit=100)
        (self.output_dir / "operators.txt").write_text(table + "\n", encoding="utf-8")
        self._trace_saved = True

    def start(self) -> None:
        if self._profiler is not None:
            raise RuntimeError("profiler already started")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.use_cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self._profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(wait=0, warmup=1,
                                             active=self.active_steps, repeat=1),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
            on_trace_ready=self._write_trace,
        )
        self._profiler.__enter__()

    def step(self) -> None:
        if self._profiler is None:
            raise RuntimeError("profiler has not started")
        self._profiler.step()
        self.completed_steps += 1

    def close(self) -> None:
        if self._profiler is None:
            return
        profiler, self._profiler = self._profiler, None
        profiler.__exit__(None, None, None)
        summary = {
            "completed_steps": self.completed_steps,
            "warmup_steps": 1,
            "requested_active_steps": self.active_steps,
            "trace_saved": self._trace_saved,
            "cuda": self.use_cuda,
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


def summarize_training_events(paths, *, warmup_per_attempt=0) -> dict:
    """Summarize local JSONL updates and whole-attempt wall time.

    Step time excludes logging, validation and checkpointing; end-to-end time
    includes them. Profiled and unprofiled updates are never mixed.
    """
    if warmup_per_attempt < 0:
        raise ValueError("warmup_per_attempt must be nonnegative")
    attempts = []
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        attempt_ids = {row.get("attempt_id") for row in rows}
        if len(attempt_ids) != 1:
            raise ValueError(f"event file must contain exactly one attempt_id: {path}")
        updates = [row for row in rows if row.get("event") == "update"]
        finished = [row for row in rows if row.get("event") == "finished"]
        if len(finished) > 1:
            raise ValueError(f"event file has multiple finished events: {path}")
        attempts.append((updates[warmup_per_attempt:], finished[0] if finished else None))
    selected = [row for updates, _ in attempts for row in updates]
    if not selected:
        raise ValueError("no measured updates remain after warmup")
    profiled = {isinstance(row.get("loader_timing_s"), dict) for row in selected}
    if len(profiled) != 1:
        raise ValueError("profiled and unprofiled updates must be reported separately")
    seconds = [float(row["step_seconds"]) for row in selected]
    tokens = [int(row["nominal_tokens"]) for row in selected]
    valid = [int(row["valid_targets"]) for row in selected]
    if any(not math.isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("measured step seconds must be positive and finite")
    if any(value < 0 for value in tokens + valid):
        raise ValueError("token counts must be nonnegative")
    ordered = sorted(seconds)
    p95_position = 0.95 * (len(ordered) - 1)
    lower = math.floor(p95_position)
    upper = math.ceil(p95_position)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (p95_position - lower)
    finished_rows = [row for _, row in attempts if row is not None]
    complete_wall = len(finished_rows) == len(attempts) and all(
        isinstance(row.get("attempt_wall_seconds"), (int, float))
        and row["attempt_wall_seconds"] > 0
        and isinstance(row.get("nominal_tokens"), int)
        for row in finished_rows
    )
    end_to_end = (
        sum(row["nominal_tokens"] for row in finished_rows)
        / sum(row["attempt_wall_seconds"] for row in finished_rows)
        if complete_wall else None
    )
    phase_means = {}
    if True in profiled:
        names = set.intersection(*(set(row["loader_timing_s"]) for row in selected))
        phase_means = {name: statistics.mean(row["loader_timing_s"][name] for row in selected)
                       for name in sorted(names)}
    return {
        "attempts": len(attempts), "measured_updates": len(selected),
        "warmup_per_attempt": warmup_per_attempt, "profiled": True in profiled,
        "step_seconds_mean": statistics.mean(seconds),
        "step_seconds_stdev": statistics.stdev(seconds) if len(seconds) > 1 else 0.0,
        "step_seconds_p95": p95,
        "steady_nominal_tokens_per_second": sum(tokens) / sum(seconds),
        "steady_valid_tokens_per_second": sum(valid) / sum(seconds),
        "end_to_end_nominal_tokens_per_second": end_to_end,
        "finished_statuses": [row.get("status") for row in finished_rows],
        "loader_phase_seconds_mean": phase_means,
        "phase_timing_note": "CPU spans can overlap GPU compute; do not add phase means to infer total step time",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize Base training JSONL event files")
    parser.add_argument("events", nargs="+", type=Path)
    parser.add_argument("--warmup-per-attempt", type=int, default=11)
    options = parser.parse_args()
    print(json.dumps(summarize_training_events(
        options.events, warmup_per_attempt=options.warmup_per_attempt,
    ), indent=2))

