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


def add_stage_budget(parser):
    parser.add_argument("--gpu-budget-hours", type=float)
    parser.add_argument("--budget-spent-gpu-hours", type=float, default=0.)
    parser.add_argument("--budget-reserve-seconds", type=float, default=300.)
    parser.add_argument("--budget-expected-step-seconds", type=float, default=0.)


def stage_budget(args, world_size):
    if args.gpu_budget_hours is None:
        return None
    guard = BudgetGuard(args.gpu_budget_hours * 3600, gpu_count=world_size,
                        spent_gpu_seconds=args.budget_spent_gpu_hours * 3600,
                        reserve_seconds=args.budget_reserve_seconds)
    guard.can_start_step(args.budget_expected_step_seconds)
    return guard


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
        self._seconds = []
        self._targets = 0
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

    def step(self, *, seconds=None, valid_targets=None) -> None:
        if self._profiler is None:
            raise RuntimeError("profiler has not started")
        if seconds is not None and 1 <= self.completed_steps <= self.active_steps:
            self._seconds.append(seconds)
            self._targets += valid_targets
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
        if self._seconds:
            summary.update({
                "measured_updates": len(self._seconds),
                "step_seconds_p50": statistics.median(self._seconds),
                "step_seconds_p95": _p95(self._seconds),
                "global_valid_targets": self._targets,
                "global_targets_per_rank_second": self._targets / sum(self._seconds),
            })
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


def _p95(seconds):
    ordered = sorted(seconds)
    position = 0.95 * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_training_events(paths, *, warmup_per_attempt=0) -> dict:
    """Summarize local JSONL updates and whole-attempt wall time.

    Step time excludes logging, validation and checkpointing; end-to-end time
    includes them. Profiled and unprofiled updates are never mixed.
    """
    if warmup_per_attempt < 0:
        raise ValueError("warmup_per_attempt must be nonnegative")
    from datetime import datetime
    from nanochat.training_routes.admission import parse_training_row

    attempts = []
    seen_attempts = set()
    streams = set()
    modes = set()
    clocks = set()
    total_valid = 0
    for path in paths:
        rows = [parse_training_row(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        attempt_ids = {row.get("attempt_id") for row in rows}
        if len(attempt_ids) != 1 or not all(isinstance(value, str) and value.strip() for value in attempt_ids):
            raise ValueError(f"event file must contain exactly one attempt_id: {path}")
        if seen_attempts & attempt_ids:
            raise ValueError(f"duplicate attempt_id: {path}")
        seen_attempts.update(attempt_ids)
        streams.update((row.get("run_id"), row.get("phase"), row.get("rank")) for row in rows)
        updates = [row for row in rows if row.get("event") == "update"]
        clocks.update(row.get("timing_scope", "legacy_step_clock") for row in updates)
        steps = [row.get("step") for row in updates]
        if (any(type(step) is not int or step < 1 for step in steps)
                or any(right != left + 1 for left, right in zip(steps, steps[1:]))):
            raise ValueError(f"update steps must be consecutive and unique: {path}")
        for row in updates:
            tokens, valid, seconds = (row[key] for key in ("nominal_tokens", "valid_targets", "step_seconds"))
            if (type(tokens) is not int or type(valid) is not int or not 0 <= valid <= tokens
                    or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
                    or any(type(row.get(key, False)) is not bool for key in ("profiled", "compiled"))):
                raise ValueError(f"invalid update counts, timing or flags: {path}")
        modes.update(row.get("profiled", False) for row in updates)
        total_valid += sum(row["valid_targets"] for row in updates)
        finished = [row for row in rows if row.get("event") == "finished"]
        if finished:
            if len(finished) != 1 or rows[-1] is not finished[0]:
                raise ValueError(f"event file must have one terminal finished event: {path}")
            last = finished[0]
            counts = {"attempt_updates": len(updates),
                      "nominal_tokens": sum(row["nominal_tokens"] for row in updates),
                      "valid_targets": sum(row["valid_targets"] for row in updates)}
            if any(key in last and (type(last[key]) is not int or last[key] != value)
                   for key, value in counts.items()):
                raise ValueError(f"terminal event counters disagree with updates: {path}")
            if steps and "step" in last and last["step"] != steps[-1]:
                raise ValueError(f"terminal event step differs from the last update: {path}")
        attempts.append(([row for row in updates[warmup_per_attempt:] if not row.get("compiled")],
                         finished[0] if finished else None, steps))
    if len(streams) > 1:
        raise ValueError("different runs, phases or ranks must be reported separately")
    observed_steps = [step for _, _, steps in attempts for step in steps]
    if len(observed_steps) != len(set(observed_steps)):
        raise ValueError("attempts contain overlapping update steps")
    selected = [row for updates, _, _ in attempts for row in updates]
    if len(modes) > 1:
        raise ValueError("profiled and unprofiled updates must be reported separately")
    if len(clocks) > 1:
        raise ValueError("updates with different timing scopes must be reported separately")
    seconds = [float(row["step_seconds"]) for row in selected]
    tokens = [int(row["nominal_tokens"]) for row in selected]
    valid = [int(row["valid_targets"]) for row in selected]
    finished_rows = [row for _, row, _ in attempts if row is not None]
    complete_wall = len(finished_rows) == len(attempts) and all(
        type(row.get("attempt_wall_seconds")) in (int, float)
        and math.isfinite(row["attempt_wall_seconds"])
        and row["attempt_wall_seconds"] > 0
        and isinstance(row.get("nominal_tokens"), int)
        for row in finished_rows
    )
    if complete_wall and len(attempts) > 1:
        try:
            spans = sorted((datetime.fromisoformat(row["at_utc"]).timestamp() - row["attempt_wall_seconds"],
                            datetime.fromisoformat(row["at_utc"]).timestamp(), steps)
                           for _, row, steps in attempts)
            prior_steps = [step for _, _, steps in spans for step in steps]
            complete_wall = (all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
                             and all(right == left + 1
                                     for left, right in zip(prior_steps, prior_steps[1:])))
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            complete_wall = False
    end_to_end = (
        sum(row["nominal_tokens"] for row in finished_rows)
        / sum(row["attempt_wall_seconds"] for row in finished_rows)
        if complete_wall else None
    )
    return {
        "attempts": len(attempts), "measured_updates": len(selected),
        "steady_timing_scope": next(iter(clocks), None),
        "warmup_per_attempt": warmup_per_attempt, "profiled": True in modes,
        "step_seconds_mean": statistics.mean(seconds) if seconds else None,
        "step_seconds_stdev": statistics.stdev(seconds) if len(seconds) > 1 else (0.0 if seconds else None),
        "step_seconds_p50": statistics.median(seconds) if seconds else None,
        "step_seconds_p95": _p95(seconds) if seconds else None,
        "steady_nominal_tokens_per_second": sum(tokens) / sum(seconds) if seconds else None,
        "steady_valid_tokens_per_second": sum(valid) / sum(seconds) if seconds else None,
        "steady_unavailable_reason": None if seconds else "no measured updates remain after warmup",
        "end_to_end_nominal_tokens_per_second": end_to_end,
        "end_to_end_valid_tokens_per_second": (
            total_valid / sum(row["attempt_wall_seconds"] for row in finished_rows)
            if complete_wall else None),
        "finished_statuses": [row.get("status") for row in finished_rows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize Base or SFT training JSONL event files")
    parser.add_argument("events", nargs="+", type=Path)
    parser.add_argument("--warmup-per-attempt", type=int, default=11)
    options = parser.parse_args()
    print(json.dumps(summarize_training_events(
        options.events, warmup_per_attempt=options.warmup_per_attempt,
    ), indent=2))

