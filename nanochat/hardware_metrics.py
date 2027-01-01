"""Nominal hardware rooflines used only where model and device dtype match."""

from contextlib import contextmanager
import math
import shutil
import subprocess
import threading
import time

import torch

from nanochat.common import get_peak_bandwidth, get_peak_flops


@contextmanager
def gpu_samples():
    """Sample whole-device utilization and memory on the first NVIDIA GPU."""
    rows = []
    if not shutil.which("nvidia-smi"):
        yield rows
        return
    line_buffer = ["stdbuf", "-oL"] if shutil.which("stdbuf") else []
    command = [*line_buffer, "nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
               "--format=csv,noheader,nounits", "--loop-ms=100"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as process:
        def read():
            for line in process.stdout:
                fields = [field.strip() for field in line.split(",")]
                if len(fields) == 2 and all(field.isdigit() for field in fields):
                    rows.append((time.perf_counter(), *map(int, fields)))

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        try:
            yield rows
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            thread.join()


def nominal_peaks(device_name: str, compute_dtype) -> dict:
    """Return known nominal roofs, or None rather than a misleading zero MFU.

    The existing project table contains BF16 dense-compute values only. These
    are specification-style ceilings, not measurements or hardware counters.
    """
    dtype = str(compute_dtype)
    if dtype not in {"torch.bfloat16", "torch.float32"}:
        raise ValueError(f"unsupported compute dtype: {dtype}")
    bandwidth = get_peak_bandwidth(device_name)
    bandwidth = bandwidth if math.isfinite(bandwidth) and bandwidth > 0 else None
    flops = get_peak_flops(device_name) if dtype == "torch.bfloat16" else None
    flops = flops if flops is not None and math.isfinite(flops) and flops > 0 else None
    return {
        "device_name": device_name,
        "compute_dtype": dtype,
        "peak_flops_per_sec": flops,
        "peak_bandwidth_bytes_per_sec": bandwidth,
        "compute_peak_source": (
            "nanochat.common nominal BF16 table; not measured" if flops is not None else None
        ),
        "bandwidth_peak_source": (
            "nanochat.common nominal bandwidth table; not measured"
            if bandwidth is not None else None
        ),
        "compute_peak_unavailable_reason": (
            "no nominal BF16 entry for this device" if dtype == "torch.bfloat16"
            else "project table has no peak for this compute dtype"
        ) if flops is None else None,
    }


def modeled_utilization_percent(work: float, seconds: float, peak_per_second: float | None) -> float | None:
    """Compute a roofline percentage only when a matching positive peak exists."""
    if peak_per_second is None:
        return None
    if (not all(math.isfinite(value) for value in (work, seconds, peak_per_second))
            or work < 0 or seconds <= 0 or peak_per_second <= 0):
        raise ValueError("work, duration and peak must be finite with positive duration and peak")
    return 100.0 * work / seconds / peak_per_second


def training_memory_components(model, optimizer, device) -> dict[str, int | None]:
    """Measure live tensor storage after an update; CUDA peak is reported separately.

    Storage is counted once per category, including tied parameters and views.
    The unassigned amount includes allocator and temporary tensors still live.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    seen = set()

    def storage_bytes(tensors):
        total = 0
        for tensor in tensors:
            if not isinstance(tensor, torch.Tensor) or tensor.device != device:
                continue
            try:
                storage = tensor.untyped_storage()
                key = (tensor.device, storage.data_ptr(), storage.nbytes())
                size = storage.nbytes()
            except (RuntimeError, NotImplementedError):
                key = (tensor.device, id(tensor))
                size = tensor.numel() * tensor.element_size()
            if key not in seen:
                seen.add(key)
                total += size
        return total

    def nested_tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from nested_tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from nested_tensors(item)
        elif hasattr(value, "tensor") and isinstance(value.tensor, torch.Tensor):
            yield value.tensor

    parameters = list(model.parameters())
    parameter_bytes = storage_bytes(parameters)
    gradient_bytes = storage_bytes(parameter.grad for parameter in parameters)
    optimizer_state_bytes = storage_bytes(nested_tensors(optimizer.state))
    allocated = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
    unassigned = (max(0, allocated - parameter_bytes - gradient_bytes - optimizer_state_bytes)
                  if allocated is not None else None)
    return {
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_state_bytes": optimizer_state_bytes,
        "live_allocated_bytes": allocated,
        "other_live_allocated_bytes": unassigned,
    }
