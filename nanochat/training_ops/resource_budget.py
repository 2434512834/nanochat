"""Opt-in, single-writer campaign ledger. The primary rank owns all mutations."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import errno
import json
import math
from pathlib import Path
import time
from uuid import uuid4

from filelock import FileLock

from nanochat.campaign import _atomic_json
from nanochat.disk_preflight import (
    check_free_space, checkpoint_policy, filesystem_report, require_persistent_storage,
)
from nanochat.training_routes.admission import parse_training_json
from scripts.optimization_profile import BudgetGuard


_COUNTERS = ("steps", "input_tokens", "supervised_tokens", "samples", "flops")
_TIMES = ("initialization", "data", "training", "validation", "checkpoint", "recovery")
_DEFAULTS = dict(save_reserve_seconds=0, validation_reserve_seconds=0, expected_step_seconds=1,
                 window_size=64, warmup_steps=3)


def _number(field, value, *, integer=False, positive=False):
    if (type(value) not in (int, float) or integer and type(value) is not int
            or not math.isfinite(value) or value < 0 or (positive and not value)):
        raise ValueError(f"invalid budget {field}: {value!r}")
    return value


def _timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("deadline_utc requires a UTC offset")
    return dt.timestamp()


def _utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def budget_config(values):
    if not isinstance(values, dict):
        raise ValueError("training_budget must be an object")
    keys = {"max_" + key for key in _COUNTERS}
    keys.update(("max_hours", "max_gpu_hours", "max_epoch", "deadline_utc",
                 "planned_steps", "planned_input_tokens"))
    if unknown := values.keys() - keys - _DEFAULTS.keys():
        raise ValueError(f"unknown training_budget fields: {sorted(unknown)}")
    result = _DEFAULTS | values
    for key, value in result.items():
        if key == "deadline_utc":
            if not isinstance(value, str):
                raise ValueError("deadline_utc requires a timestamp string")
            _timestamp(value)
        else:
            _number(key, value, integer=key in {"max_steps", "max_input_tokens", "max_supervised_tokens",
                                               "max_samples", "window_size", "warmup_steps",
                                               "planned_steps", "planned_input_tokens"},
                    positive=key not in {"save_reserve_seconds", "validation_reserve_seconds", "warmup_steps"})
    if result["window_size"] > 10000:
        raise ValueError("budget window_size exceeds 10000")
    return result


def _digest(state):
    return sha256(json.dumps(state, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _read_state(record):
    fields = {"version", "ledger_id", "config", "used", "seconds", "gpu_seconds",
              "timings", "window", "stage", "stage_updates", "interrupted_reservations",
              "epoch", "pending", "writer_gpus", "active", "recorded_at", "reason"}
    if not isinstance(record, dict) or "state" not in record or "sha256" not in record:
        raise ValueError("invalid budget ledger")
    state = record["state"]
    if (not isinstance(state, dict) or state.keys() != fields or state["version"] != 1
            or _digest(state) != record["sha256"]):
        raise ValueError("invalid budget ledger format or digest")
    if (not isinstance(state["used"], dict) or not isinstance(state["timings"], dict)
            or state["used"].keys() != set(_COUNTERS) or state["timings"].keys() != set(_TIMES)):
        raise ValueError("incomplete budget ledger counters")
    for key, value in state["used"].items():
        _number(key, value, integer=key != "flops")
    for key in ("recorded_at", "seconds", "gpu_seconds", "epoch", "writer_gpus"):
        _number(key, state[key], integer=key == "writer_gpus")
    return state


def _percentiles(values):
    if not values:
        return {}
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 90, 95)}


def forecast(config, *, used, seconds, gpu_seconds, gpu_count, window=(), now=None):
    now = time.time() if now is None else now
    reserve = config["save_reserve_seconds"] + config["validation_reserve_seconds"]
    limits = {}
    if "max_hours" in config:
        limits["max_hours"] = config["max_hours"] * 3600 - seconds
    if "max_gpu_hours" in config and gpu_count:
        limits["max_gpu_hours"] = (config["max_gpu_hours"] * 3600 - gpu_seconds) / gpu_count
    if "deadline_utc" in config:
        limits["deadline_utc"] = _timestamp(config["deadline_utc"]) - now
    earliest = min(limits, key=limits.get) if limits else None
    remaining = limits.get(earliest)
    stats = _percentiles(window)
    expected = max(config["expected_step_seconds"], stats.get("p95", 0))
    result = dict(remaining_wall_seconds=remaining, limiting_clock=earliest, reserve_seconds=reserve,
                  budget_exhausted_at=_utc(now + remaining) if remaining is not None else None,
                  expected_step_seconds=expected, observed_step_seconds=stats,
                  observation_count=len(window))
    for key in ("steps", "input_tokens"):
        target = config.get("planned_" + key, config.get("max_" + key))
        result["remaining_" + key] = max(0, target - used[key]) if target is not None else None
    if result["remaining_steps"] is not None:
        duration = result["remaining_steps"] * stats.get("p50", expected)
        result.update(estimated_training_seconds=duration, estimated_finish_at=_utc(now + duration + reserve))
    return result


def read_budget(path):
    """Read a consistent report without claiming the writer lock or releasing reservations."""
    record = parse_training_json(Path(path).read_bytes())
    state = _read_state(record)
    now = time.time()
    elapsed = max(0, now - state["recorded_at"]) if state["active"] else 0
    record["forecast"] = forecast(
        state["config"], used=state["used"], seconds=state["seconds"] + elapsed,
        gpu_seconds=state["gpu_seconds"] + elapsed * state["writer_gpus"],
        gpu_count=state["writer_gpus"], window=state["window"], now=now,
    )
    return record


class TrainingBudget:
    """Persist an upper bound before work. Only completed attempts may release unused units."""

    def __init__(self, config, ledger_path, *, gpu_count, stage, saved=None, initial_seconds=0.0,
                 checkpoint_dir=None, checkpoint=None):
        self.config = budget_config(config)
        self.gpu_count = _number("gpu_count", gpu_count, integer=True)
        _number("initial_seconds", initial_seconds)
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("a nonempty training stage is required")
        self.checkpoint_dir = Path(checkpoint_dir).resolve() if checkpoint_dir is not None else None
        self.checkpoint_policy = checkpoint_policy({} if checkpoint is None else checkpoint)
        self.checkpoint_bytes = self.checkpoint_policy["estimated_version_bytes"]
        if self.checkpoint_dir is not None and self.checkpoint_policy["persistent"]:
            require_persistent_storage(filesystem_report(self.checkpoint_dir))
        self._update_size_estimate()
        self.path = Path(ledger_path)
        if self.path.is_symlink():
            raise ValueError("budget ledger cannot be a symbolic link")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.path) + ".lock", timeout=0)
        self.lock.acquire()
        try:
            self._clock = time.monotonic()
            self.state = self._load(stage, saved, initial_seconds)
            self._charge(initial_seconds, gpu_count)
            self.add_timing("initialization", initial_seconds)
            self._persist()
        except BaseException:
            self.lock.release()
            raise

    def _load(self, stage, saved, initial_seconds):
        now = time.time()
        if not self.path.exists():
            if saved is not None:
                raise ValueError("resume requires the original budget ledger")
            return dict(version=1, ledger_id=uuid4().hex, config=self.config,
                        used=dict.fromkeys(_COUNTERS, 0), seconds=0., gpu_seconds=0.,
                        timings=dict.fromkeys(_TIMES, 0.), window=[], stage=stage, stage_updates=0,
                        interrupted_reservations=0, epoch=0, pending=None, writer_gpus=self.gpu_count,
                        active=True, recorded_at=now, reason=None)
        state = _read_state(parse_training_json(self.path.read_bytes()))
        if state["config"] != self.config:
            raise ValueError("budget policy differs from ledger")
        if saved is not None:
            old = _read_state(saved)
            if old["ledger_id"] != state["ledger_id"] or old["config"] != self.config:
                raise ValueError("checkpoint belongs to another budget ledger")
            if (any(old["used"][k] > state["used"][k] for k in _COUNTERS)
                    or old["seconds"] > state["seconds"] or old["gpu_seconds"] > state["gpu_seconds"]
                    or old["epoch"] > state["epoch"]):
                raise ValueError("budget ledger predates the selected checkpoint")
        if state["active"]:
            elapsed = now - state["recorded_at"]
            if elapsed < 0:
                raise ValueError("clock moved backwards since the previous budget reservation")
            # The current attempt's initialization is charged separately on its actual devices.
            elapsed = max(0, elapsed - initial_seconds)
            state["seconds"] += elapsed
            state["gpu_seconds"] += elapsed * state["writer_gpus"]
            state["timings"]["recovery"] += elapsed
        if state["pending"] is not None:
            # Keep the full charge. The failed worker may have finished its update.
            state["interrupted_reservations"] += 1
        if stage != state["stage"] or self.gpu_count != state["writer_gpus"]:
            state.update(stage_updates=0, window=[])
        state.update(pending=None, active=True, stage=stage, writer_gpus=self.gpu_count, reason=None)
        return state

    @property
    def reason(self):
        return self.state["reason"]

    def _charge(self, seconds, gpus):
        self.state["seconds"] += seconds
        self.state["gpu_seconds"] += seconds * gpus

    def _tick(self):
        if not self.lock.is_locked:
            raise RuntimeError("budget writer is closed")
        now = time.monotonic()
        self._charge(now - self._clock, self.gpu_count)
        self._clock = now

    def add_timing(self, phase, seconds):
        """Phase diagnostics do not debit wall/GPU time a second time."""
        self.state["timings"][phase] += _number(phase, seconds)
        if phase == "checkpoint":
            self._update_size_estimate()

    def _update_size_estimate(self):
        if self.checkpoint_dir is None:
            return
        # Read only the newest published version's file lengths. The actual
        # save still estimates every tensor and rank, including a first update.
        published = [path for path in self.checkpoint_dir.glob("meta_*.json")
                     if path.stem[5:].isdigit()]
        if not published:
            return
        meta = max(published, key=lambda path: int(path.stem[5:]))
        suffix = meta.stem[5:]
        shards = list(self.checkpoint_dir.glob(f"optim_{suffix}_rank*.pt"))
        members = [meta, self.checkpoint_dir / f"model_{suffix}.pt", *shards]
        size = sum(member.stat().st_size for member in members)
        self.checkpoint_bytes = max(self.checkpoint_bytes, math.ceil(size * 1.25)
                                    + 16 * 1024 * 1024 * max(1, len(shards)))

    def _forecast(self):
        return forecast(self.config, used=self.state["used"], seconds=self.state["seconds"],
                        gpu_seconds=self.state["gpu_seconds"], gpu_count=self.gpu_count,
                        window=self.state["window"])

    def _persist(self):
        self._tick()
        self.state["recorded_at"] = time.time()
        record = {"state": self.state, "sha256": _digest(self.state), "forecast": self._forecast()}
        _atomic_json(self.path, record)
        return record

    def snapshot(self):
        if self.state["pending"] is not None:
            raise RuntimeError("cannot checkpoint during a pending optimizer update")
        return deepcopy(self._persist())

    def _time_limit(self):
        projection = self._forecast()
        expected, reserve = projection["expected_step_seconds"], projection["reserve_seconds"]
        if "max_gpu_hours" in self.config and self.gpu_count:
            cap = self.config["max_gpu_hours"] * 3600
            spent = self.state["gpu_seconds"]
            if spent >= cap or not BudgetGuard(
                    cap, spent_gpu_seconds=spent, gpu_count=self.gpu_count, reserve_seconds=reserve,
            ).can_start_step(expected):
                return "max_gpu_hours"
        remaining = projection["remaining_wall_seconds"]
        if remaining is not None and remaining <= expected + reserve:
            return projection["limiting_clock"]
        return None

    def reserve(self, *, input_tokens=None, supervised_tokens=None, samples=None, flops=None, epoch=None):
        self._tick()
        state = self.state
        if state["pending"] is not None:
            raise RuntimeError("previous reservation was not settled")
        reason = self._time_limit()
        if self.checkpoint_dir is not None:
            try:
                check_free_space(self.checkpoint_dir, self.checkpoint_bytes,
                                 reserve_bytes=self.checkpoint_policy["reserve_bytes"],
                                 label="next checkpoint")
            except OSError as exc:
                if exc.errno != errno.ENOSPC:
                    raise
                reason = str(exc)
        bounds = dict(steps=1, input_tokens=input_tokens, supervised_tokens=supervised_tokens,
                      samples=samples, flops=flops)
        for key, value in bounds.items():
            limit = self.config.get("max_" + key)
            if value is None:
                if limit is not None:
                    reason = f"missing upper bound for {key}"
                continue
            _number(key, value, integer=key != "flops")
            if limit is not None and state["used"][key] + value > limit:
                reason = "max_" + key
        if epoch is not None:
            _number("epoch", epoch)
            if epoch < state["epoch"]:
                raise ValueError("epoch cannot move backwards")
        if "max_epoch" in self.config and (epoch is None or epoch > self.config["max_epoch"]):
            reason = "max_epoch" if epoch is not None else "missing upper bound for epoch"
        state["reason"] = reason
        if reason is None:
            state["pending"] = bounds
            state["epoch"] = epoch if epoch is not None else state["epoch"]
            for key, value in bounds.items():
                state["used"][key] += value or 0
        self._persist()
        return reason is None

    def complete(self, *, seconds, updated=True, input_tokens=None, supervised_tokens=None,
                 samples=None, flops=None):
        self._tick()
        _number("step duration", seconds)
        pending = self.state["pending"]
        if pending is None or type(updated) is not bool:
            raise RuntimeError("expected one reserved attempt and an explicit update status")
        actual = dict(steps=int(updated), input_tokens=input_tokens, supervised_tokens=supervised_tokens,
                      samples=samples, flops=flops)
        for key, value in actual.items():
            if value is None:
                continue
            _number(key, value, integer=key != "flops")
            if pending[key] is not None and value > pending[key]:
                raise ValueError(f"actual {key} exceeds reserved upper bound")
        for key, value in actual.items():
            if value is not None:
                self.state["used"][key] += value - (pending[key] or 0)
        self.state["pending"] = None
        self.add_timing("training", seconds)
        if updated:
            self.state["stage_updates"] += 1
            if self.state["stage_updates"] > self.config["warmup_steps"] and seconds > 0:
                self.state["window"].append(seconds)
                self.state["window"] = self.state["window"][-self.config["window_size"]:]

    def close(self):
        if self.lock.is_locked:
            try:
                self.state["active"] = False
                self._persist()
            finally:
                self.lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
