"""Run base_train with per-step CUDA allocation diagnostics in a separate process."""
import runpy
import sys

import torch


def trace_training(frame, event, arg):
    if event != "call" or frame.f_globals.get("__spec__") is None:
        return None
    if frame.f_globals["__spec__"].name != "scripts.base_train" or frame.f_code.co_name != "<module>":
        return None
    source = open(frame.f_code.co_filename, encoding="utf-8").read().splitlines()
    start = source.index("    t0 = time.perf_counter()") + 1
    end = source.index('    if device_type == "cuda" and memory_components is None:') + 1
    before = None

    def trace_step(frame, event, arg):
        nonlocal before
        if event == "line" and frame.f_lineno == start:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        elif event == "line" and frame.f_lineno == end and before is not None:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            print(f"P0_STEP_MEMORY step={frame.f_locals['step']} before={before} peak={peak} delta={peak-before}", flush=True)
            before = None
        return trace_step

    return trace_step


if __name__ == "__main__":
    sys.settrace(trace_training)
    try:
        runpy.run_module("scripts.base_train", run_name="__main__", alter_sys=True)
    finally:
        sys.settrace(None)
