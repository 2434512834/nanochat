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
import os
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


class TrainingPhaseProfiler:
    """Record rank-local, synchronization-bounded phase spans when enabled.

    CUDA synchronization makes each span's completed device work visible in
    its wall time. This deliberately perturbs overlap, so these samples are
    diagnostic timings, never unprofiled throughput estimates.
    """

    def __init__(self, directory: str | Path, *, rank: int, attempt_id: str,
                 device: torch.device, max_train_step: int | None = None) -> None:
        if max_train_step is not None and (type(max_train_step) is not int or max_train_step < 0):
            raise ValueError("max_train_step must be nonnegative")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.attempt_id = attempt_id
        self.device = device
        self.max_train_step = max_train_step
        self.path = self.directory / f"phases-{attempt_id}.jsonl"
        if self.path.exists():
            raise FileExistsError(f"phase profile already exists: {self.path}")
        self.path.touch()

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def start(self, phase: str, step: int):
        if not phase or type(step) is not int or step < 0:
            raise ValueError("phase must be named and step must be nonnegative")
        if (self.max_train_step is not None and step > self.max_train_step
                and phase in {"data_pack_h2d", "train_forward", "train_backward",
                              "optimizer_and_communication"}):
            return None
        self._synchronize()
        started = time.perf_counter()
        trace = torch.profiler.record_function(f"nanochat.{phase}")
        trace.__enter__()
        return phase, step, started, trace

    def finish(self, span) -> None:
        phase, step, started, trace = span
        trace.__exit__(None, None, None)
        self._synchronize()
        finished = time.perf_counter()
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "attempt_id": self.attempt_id, "rank": self.rank,
                "step": step, "phase": phase,
                "started_s": started, "finished_s": finished,
                "duration_s": finished - started,
            }, sort_keys=True) + "\n")


def summarize_phase_profiles(paths) -> dict:
    """Summarize each phase and the slowest rank's observed step envelope."""
    by_rank = {}
    attempt_ids = set()
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        if not rows:
            raise ValueError(f"empty phase profile: {path}")
        rank = rows[0]["rank"]
        if type(rank) is not int or rank < 0 or rank in by_rank:
            raise ValueError("phase profiles need distinct nonnegative ranks")
        for row in rows:
            attempt_ids.add(row["attempt_id"])
            if (row["rank"] != rank or type(row["step"]) is not int or row["step"] < 0
                    or not isinstance(row["phase"], str) or not row["phase"]
                    or any(not isinstance(row[key], (int, float)) or not math.isfinite(row[key])
                           for key in ("started_s", "finished_s", "duration_s"))
                    or row["started_s"] > row["finished_s"] or row["duration_s"] < 0):
                raise ValueError(f"invalid phase profile row: {path}")
        by_rank[rank] = rows
    if not by_rank or len(attempt_ids) != 1:
        raise ValueError("phase profiles need one shared attempt")

    def distribution(values):
        ordered = sorted(values)
        def percentile(frac):
            position = frac * (len(ordered) - 1)
            low, high = math.floor(position), math.ceil(position)
            return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
        return {"count": len(ordered), "p50": percentile(0.5),
                "p95": percentile(0.95), "max": ordered[-1]}

    phase_rank_steps = {}
    rank_envelopes = {}
    for rank, rows in by_rank.items():
        for row in rows:
            key = (row["phase"], rank, row["step"])
            phase_rank_steps[key] = phase_rank_steps.get(key, 0.0) + row["duration_s"]
            envelope = rank_envelopes.setdefault((rank, row["step"]),
                                                 [row["started_s"], row["finished_s"]])
            envelope[0] = min(envelope[0], row["started_s"])
            envelope[1] = max(envelope[1], row["finished_s"])
    phase_steps = {}
    for (phase, rank, step), duration in phase_rank_steps.items():
        phase_steps.setdefault(phase, {}).setdefault(step, {})[rank] = duration
    phases = {}
    for phase, steps in sorted(phase_steps.items()):
        rank_values = {}
        critical = []
        for durations in steps.values():
            critical.append(max(durations.values()))
            for rank, duration in durations.items():
                rank_values.setdefault(str(rank), []).append(duration)
        phases[phase] = {
            "rank_seconds": {rank: distribution(values)
                             for rank, values in sorted(rank_values.items())},
            "slowest_rank_seconds": distribution(critical),
        }
    common_steps = set.intersection(*(
        {step for row_rank, step in rank_envelopes if row_rank == rank}
        for rank in by_rank
    ))
    critical_path = [max(rank_envelopes[(rank, step)][1] - rank_envelopes[(rank, step)][0]
                         for rank in by_rank) for step in common_steps]
    return {
        "attempt_id": next(iter(attempt_ids)), "ranks": sorted(by_rank),
        "phases": phases,
        "slowest_rank_step_envelope_seconds": distribution(critical_path)
        if critical_path else None,
        "incomplete_step_ids": sorted({step for _, step in rank_envelopes} - common_steps),
        "timing_note": (
            "CUDA was synchronized at phase boundaries. Profiling changes overlap; "
            "CPU/data and GPU work may otherwise overlap. Phase durations and per-rank "
            "maxima must not be added to infer unprofiled step time. The step envelope "
            "is the slowest rank's first-to-last measured phase, including gaps."
        ),
    }


def write_phase_summary(directory: str | Path, paths, *, attempt_id: str) -> Path:
    summary = summarize_phase_profiles(paths)
    if summary["attempt_id"] != attempt_id:
        raise ValueError("phase summary attempt does not match current training")
    destination = Path(directory) / f"phase-summary-{attempt_id}.json"
    staged = destination.with_suffix(".json.tmp")
    staged.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(staged, destination)
    return destination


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

