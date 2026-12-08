"""Operator regression and standalone CUDA/CPU microbenchmark for RoPE indices."""

import json
import statistics
import time

import pytest
import torch

from chat.kv_cache import KVPagePool, PagedKVBatchView


def make_batch(device, size, prepared, *, ragged_context=True):
    pool = KVPagePool(
        num_layers=1, num_pages=size * 2, page_size=4,
        num_kv_heads=1, head_dim=8, device=device,
    )
    handles = [pool.new_request() for _ in range(size)]
    batch = PagedKVBatchView(handles)
    batch.prepare_append([1 + row % 2 for row in range(size)] if ragged_context else 2)
    batch.mark_layer_written(0)
    batch.advance(2)
    if prepared:
        batch.prepare_append(1)
    return batch


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)])
@pytest.mark.parametrize("prepared", [False, True])
def test_single_token_positions_only_copy_for_index_dtype(device, prepared):
    batch = make_batch(device, 4, prepared)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        positions = batch.get_position_ids(1)
    counts = {event.key: event.count for event in trace.key_averages()}
    assert counts.get("aten::_to_copy") == 1
    assert counts.get("aten::arange", 0) == 0
    assert counts.get("aten::minimum", 0) == 0
    assert counts.get("aten::add", 0) == 0
    torch.testing.assert_close(positions, torch.tensor([[1], [2], [1], [2]], device=device))


def test_single_token_fast_path_still_validates_prepared_width():
    batch = make_batch("cpu", 4, False)
    batch.prepare_append([1, 2, 1, 2])
    with pytest.raises(ValueError, match="does not match prepared padded width"):
        batch.get_position_ids(1)
    torch.testing.assert_close(batch.get_position_ids(2), torch.tensor(
        [[1, 1], [2, 3], [1, 1], [2, 3]],
    ))


def benchmark():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = make_batch(device, 32, True, ragged_context=False)
    cuda = device == "cuda"
    for _ in range(200):
        batch.get_position_ids(1)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline_bytes = torch.cuda.memory_allocated()
    wall_samples, gpu_samples = [], []
    calls_per_sample = 500
    for _ in range(12):
        if cuda:
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
        began = time.perf_counter()
        for _ in range(calls_per_sample):
            batch.get_position_ids(1)
        submitted = time.perf_counter() - began
        if cuda:
            stop.record()
            stop.synchronize()
            gpu_samples.append(start.elapsed_time(stop) * 1000 / calls_per_sample)
        wall_samples.append(submitted * 1_000_000 / calls_per_sample)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as trace:
        batch.get_position_ids(1)
    print(json.dumps({
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if cuda else device,
        "cpu_submit_us": wall_samples,
        "cpu_submit_median_us": statistics.median(wall_samples),
        "gpu_stream_us": gpu_samples,
        "gpu_stream_median_us": statistics.median(gpu_samples) if cuda else None,
        "peak_extra_bytes": torch.cuda.max_memory_allocated() - baseline_bytes if cuda else None,
        "ops": {e.key: [e.count, e.self_cpu_time_total, e.self_device_time_total]
                for e in trace.key_averages()},
    }))


if __name__ == "__main__":
    benchmark()
