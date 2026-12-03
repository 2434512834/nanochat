"""
JSONL training profile writer.

The goal is to make training runs comparable without requiring wandb. Each line
is one event with stable scalar fields, suitable for plotting loss/tok-sec/MFU
curves or comparing recipes.
"""

import atexit
import datetime as dt
import json
import math
import os
import re
import warnings
from contextlib import nullcontext


def host_memory_snapshot():
    """Return Linux process RSS and system available RAM when `/proc` exists."""
    snapshot: dict[str, int | None] = {
        "host_process_rss_bytes": None,
        "host_available_memory_bytes": None,
    }
    try:
        with open("/proc/self/statm", encoding="utf-8") as handle:
            resident_pages = int(handle.read().split()[1])
        snapshot["host_process_rss_bytes"] = resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (FileNotFoundError, IndexError, OSError, ValueError) as exc:
        warnings.warn(f"Unable to read host RSS from /proc/self/statm: {exc}", stacklevel=2)
    try:
        fields = {}
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                key, value = line.split(":", 1)
                fields[key] = int(value.strip().split()[0]) * 1024
        snapshot["host_available_memory_bytes"] = fields.get("MemAvailable")
    except (FileNotFoundError, OSError, ValueError) as exc:
        warnings.warn(
            f"Unable to read host available memory from /proc/meminfo: {exc}", stacklevel=2
        )
    return snapshot


def utc_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def resolve_profile_path(raw_path, base_dir, phase, model_tag):
    if not raw_path:
        return ""
    if raw_path == "auto":
        filename = f"{phase}_{model_tag}.jsonl"
        return os.path.join(base_dir, "profiles", filename)
    return raw_path


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError) as exc:
            warnings.warn(
                f"_json_safe() failed to normalize object via .item(): {exc}", stacklevel=2
            )
    return str(value)


class JsonlProfileWriter:
    def __init__(self, path, rank=0, metadata=None):
        self.path = path
        self.rank = rank
        self.enabled = bool(path) and rank == 0
        self._fh = None
        self._atexit_callback = None
        if self.enabled:
            try:
                directory = os.path.dirname(path)
                if directory:
                    os.makedirs(directory, exist_ok=True)
                self._fh = open(path, "a", encoding="utf-8")
            except OSError as exc:
                raise OSError(
                    exc.errno,
                    f"cannot open training profile output {path!r}: {exc.strerror or exc}",
                    path,
                ) from exc
            try:
                self.write("run_start", **(metadata or {}))
            except BaseException:
                self._fh.close()
                self._fh = None
                raise
            self._atexit_callback = self._close_at_exit
            atexit.register(self._atexit_callback)

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        self.close()
        return False

    def _close_at_exit(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def should_log(self, step, every, last_step=False):
        if not self.enabled or self._fh is None:
            return False
        if last_step:
            return True
        try:
            every = int(every)
        except (TypeError, ValueError):
            return False
        return every > 0 and step % every == 0

    def write(self, event, **payload):
        if not self.enabled:
            return
        if self._fh is None:
            raise RuntimeError("training profile writer is closed")
        record = {
            "ts": utc_now(),
            "event": event,
            **{key: _json_safe(value) for key, value in payload.items()},
        }
        self._fh.write(
            json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        )
        self._fh.flush()

    def close(self, **payload):
        if not self.enabled or self._fh is None:
            return
        try:
            if payload:
                self.write("run_end", **payload)
        finally:
            self._fh.close()
            self._fh = None
            if self._atexit_callback is not None:
                atexit.unregister(self._atexit_callback)
                self._atexit_callback = None


class TorchTraceProfiler:
    """Short, opt-in operator trace for a bounded number of training steps.

    The profiler is deliberately disabled unless ``trace_dir`` is non-empty.
    Each rank writes an independent Chrome trace so distributed runs never
    contend for the same output file.
    """

    def __init__(
        self,
        trace_dir="",
        *,
        rank=0,
        start_step=0,
        warmup_steps=1,
        active_steps=3,
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
        use_cuda=False,
    ):
        for name, value in (
            ("rank", rank),
            ("start_step", start_step),
            ("warmup_steps", warmup_steps),
            ("active_steps", active_steps),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if rank < 0 or start_step < 0 or warmup_steps < 0 or active_steps < 1:
            raise ValueError(
                "rank/start_step/warmup_steps must be non-negative and active_steps positive"
            )
        for name, value in (
            ("record_shapes", record_shapes),
            ("profile_memory", profile_memory),
            ("with_stack", with_stack),
            ("use_cuda", use_cuda),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a bool")

        self.trace_dir = os.fspath(trace_dir) if trace_dir else ""
        self.rank = rank
        self.enabled = bool(self.trace_dir)
        self._profiler = None
        self._trace_index = 0
        self._closed = False
        self._atexit_callback = None
        if not self.enabled:
            return

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("operator tracing requires PyTorch") from exc

        rank_dir = os.path.join(self.trace_dir, f"rank{rank:04d}")
        os.makedirs(rank_dir, exist_ok=True)
        existing_trace_indices = [
            int(match.group(1))
            for name in os.listdir(rank_dir)
            if (match := re.fullmatch(r"trace_(\d+)\.json", name)) is not None
        ]
        self._trace_index = max(existing_trace_indices) + 1 if existing_trace_indices else 0
        activities = [torch.profiler.ProfilerActivity.CPU]
        if use_cuda and torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        def export_trace(profiler):
            while True:
                path = os.path.join(
                    rank_dir,
                    f"trace_{self._trace_index:03d}.json",
                )
                if not os.path.exists(path):
                    break
                self._trace_index += 1
            self._trace_index += 1
            profiler.export_chrome_trace(path)

        self._profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=start_step,
                warmup=warmup_steps,
                active=active_steps,
                repeat=1,
            ),
            on_trace_ready=export_trace,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
        )
        self._profiler.__enter__()
        self._atexit_callback = self.close
        atexit.register(self._atexit_callback)

    def record(self, name):
        if not self.enabled or self._profiler is None or self._closed:
            return nullcontext()
        import torch

        return torch.profiler.record_function(str(name))

    def step(self):
        if self.enabled and self._profiler is not None and not self._closed:
            self._profiler.step()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._profiler is not None:
            self._profiler.__exit__(None, None, None)
            self._profiler = None
        if self._atexit_callback is not None:
            atexit.unregister(self._atexit_callback)
            self._atexit_callback = None

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        self.close()
        return False
