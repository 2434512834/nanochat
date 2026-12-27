"""Segment one FA2 4K diagnostic step with explicit host-to-device copies."""

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
import flash_attn
import fla
from scripts.bench_kda_mha import build, optimizer_for
from scripts.audit_mha_step_tail import summarize


def run(out):
    cfg = SimpleNamespace(
        seed=217,
        arch="mha",
        backend="fa2",
        reference_backend=None,
        ffn=1408,
        loss_chunk_size=0,
        unfused_swiglu=False,
        fuse_qkv=False,
        fused_ce=False,
        recompute="off",
        projection=False,
        norm=False,
        compile_model=False,
        batch=1,
    )
    model, _, _, _ = build(cfg, 4096)
    opt = optimizer_for(model, 4096)
    cpu = torch.randint(13000, (1, 4097), generator=torch.Generator().manual_seed(218)).pin_memory()
    gpu = torch.empty_like(cpu, device="cuda")
    stamps = {}

    def stamp(name):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        stamps[name] = e

    def wrap(func, name):
        def measured(*args, **kwargs):
            stamp(name + "_start")
            val = func(*args, **kwargs)
            stamp(name + "_end")
            return val

        return measured

    model._training_loss = wrap(model._training_loss, "loss")
    opt._check_and_clip_reduced_gradients = wrap(opt._check_and_clip_reduced_gradients, "clip")

    def step():
        epoch_ns = time.time_ns()
        sched = Path("/proc/self/schedstat").read_text().split()
        retries = torch.cuda.memory_stats()["num_alloc_retries"]
        start = time.perf_counter_ns()
        x, y = gpu[:, :-1], gpu[:, 1:]
        ready = time.perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        stamp("copy")
        gpu.copy_(cpu, non_blocking=True)
        stamp("forward")
        loss = model(x, y, loss_reduction="sum") / 4096
        stamp("backward")
        loss.backward()
        stamp("optimizer")
        opt.step()
        stamp("end")
        dispatched = time.perf_counter_ns()
        stamps["end"].synchronize()
        end = time.perf_counter_ns()

        def span(a, b):
            return stamps[a].elapsed_time(stamps[b])

        return dict(
            epoch_ns=epoch_ns,
            runqueue_ms=(int(Path("/proc/self/schedstat").read_text().split()[1]) - int(sched[1])) / 1e6,
            alloc_retries=torch.cuda.memory_stats()["num_alloc_retries"] - retries,
            data_ms=(ready - start) / 1e6,
            copy_ms=span("copy", "forward"),
            forward_ms=span("forward", "loss_start"),
            loss_ms=span("loss_start", "loss_end"),
            backward_ms=span("backward", "optimizer"),
            clip_ms=span("clip_start", "clip_end"),
            optimizer_total_ms=span("optimizer", "end"),
            sync_ms=(end - dispatched) / 1e6,
            wall_ms=(end - start) / 1e6,
        )

    for _ in range(20):
        step()
    with out.with_suffix(".nvml.csv").open("x") as log:
        nvml = subprocess.Popen(
            [
                "/usr/lib/wsl/lib/nvidia-smi",
                "--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used",
                "--format=csv",
                "-lms",
                "100",
            ],
            stdout=log,
        )
        try:
            rows = [step() for _ in range(30)]
        finally:
            nvml.terminate()
            nvml.wait()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        step()
    prof.export_chrome_trace(str(out.with_suffix(".trace.json")))
    smi = subprocess.check_output(
        [
            "/usr/lib/wsl/lib/nvidia-smi",
            "--query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw",
            "--format=csv",
        ],
        text=True,
    )
    env = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        fa2=[flash_attn.__version__, flash_attn.__file__],
        fla=[fla.__version__, fla.__file__],
        gpu=smi,
        tf32=torch.backends.cuda.matmul.allow_tf32,
        autocast=torch.is_autocast_enabled(),
        dot=os.environ.get("TRITON_F32_DEFAULT"),
        tril=os.environ.get("FLA_TRIL_PRECISION"),
    )
    with out.open("x") as f:
        json.dump(
            dict(
                env=env,
                rows=rows,
                summary={k: summarize([r[k] for r in rows]) for k in rows[0] if k.endswith("_ms")},
                effective_tokens_s=30 * 4096 * 1000 / sum(r["wall_ms"] for r in rows),
            ),
            f,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args().output)
