"""Single-backend 4K diagnostic. Event spans and profiler kernel activity differ."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
from types import SimpleNamespace

import torch

from nanochat.gpu_profiles.graph import GraphedTrainStep
from scripts.bench_kda_mha import build, data, normalize_accumulated_gradients, optimizer_for


def summarize(values):
    if not values:
        return None
    mean = statistics.mean(values)
    return dict(n=len(values), mean=mean, sd=statistics.pstdev(values),
                cv=statistics.pstdev(values) / mean if mean else None,
                **dict(zip(("p50", "p95", "p99"), torch.tensor(values).quantile(
                    torch.tensor([.5, .95, .99])).tolist())))


def scheduler():
    return dict(schedstat=Path("/proc/self/schedstat").read_text().split(),
                cpu_pressure=Path("/proc/pressure/cpu").read_text(), loadavg=os.getloadavg())


def trace_rows(path):
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    kernels = [(x["ts"], x["ts"] + x["dur"]) for x in events if x.get("cat") == "kernel" and x["ph"] == "X"]
    rows = {}
    for event in events:
        if event.get("cat") != "user_annotation" or not event["name"].startswith("audit_step_"):
            continue
        start, end = event["ts"], event["ts"] + event["dur"]
        intervals = sorted((max(start, a), min(end, b)) for a, b in kernels if b > start and a < end)
        merged = []
        for a, b in intervals:
            if merged and merged[-1][1] >= a:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        rows[event["name"]] = dict(kernel_active_ms=sum(b - a for a, b in merged) / 1000,
                                   kernel_sum_ms=sum(b - a for a, b in intervals) / 1000,
                                   launches=len(intervals))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("resident", "graph", "loader", "profile"), required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if (args.mode == "loader") != bool(args.dataset and args.tokenizer):
        parser.error("Loader mode needs a local dataset and tokenizer")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Output already exists")
    args.seed, args.batch, args.documents = 217, 1, False
    torch.set_num_threads(1)
    length = 4096
    trial = SimpleNamespace(**vars(args), arch="mha", backend="fa2", reference_backend=None,
                            ffn=1408, loss_chunk_size=0, unfused_swiglu=False, fuse_qkv=False,
                            fused_ce=False, recompute="off", projection=False, norm=False,
                            compile_model=False)
    model, config, _, _ = build(trial, length)
    if model.attention_backend != "fa2":
        raise RuntimeError(f"Expected FA2, got {model.attention_backend}")
    optimizer = optimizer_for(model, length)
    graph = GraphedTrainStep(model, {}, single_backward=True, preserve_none=True) if args.mode == "graph" else None
    if graph:
        model.require_graph = True
    metadata = {}
    supply = data(trial, length, "cuda", metadata)

    def step(events=None):
        load0 = time.perf_counter_ns()
        x, y, _, valid = next(supply)
        load_ms = (time.perf_counter_ns() - load0) / 1e6
        optimizer.zero_grad(set_to_none=True)
        if graph:
            total = graph(x, y, length)
        else:
            total = model(x, y, loss_reduction="sum")
            if events:
                events[1].record()
            (total / length).backward()
        if events:
            events[2].record()
        normalize_accumulated_gradients(model, length, valid)
        optimizer.step()
        if events:
            events[3].record()
        return total.detach(), valid, load_ms

    warmup = []
    for _ in range(20):
        started = time.perf_counter()
        step()
        torch.cuda.synchronize()
        warmup.append((time.perf_counter() - started) * 1000)
    nvidia = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    query = ("timestamp,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,"
             "power.limit,pstate,utilization.gpu,utilization.memory,memory.used")
    with args.output.with_suffix(".nvml.csv").open("x", encoding="utf-8") as sample:
        monitor = subprocess.Popen([nvidia, f"--query-gpu={query}", "--format=csv", "-lms", "200"],
                                   stdout=sample, stderr=subprocess.STDOUT)
        try:
            host = subprocess.run(["ps", "-eo", "pid,comm,pcpu,psr", "--sort=-pcpu"],
                                  capture_output=True, text=True, check=False)
            metadata["host_processes"] = host.stdout.splitlines()[:20]
            if args.mode == "profile":
                profile = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            else:
                from contextlib import nullcontext
                profile = nullcontext()
            from torch._dynamo.utils import counters
            before = {name: dict(counters[name]) for name in ("frames", "stats", "graph_break")}
            rows = []
            torch.cuda.reset_peak_memory_stats()
            with profile:
                for i in range(30):
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    stats0 = scheduler()
                    retry0 = torch.cuda.memory_stats()["num_alloc_retries"]
                    epoch_ns = time.time_ns()
                    with torch.profiler.record_function(f"audit_step_{i:02}"):
                        start = time.perf_counter_ns()
                        events[0].record()
                        loss, valid, load = step(events)
                        issued = time.perf_counter_ns()
                        events[3].synchronize()
                        end = time.perf_counter_ns()
                    rows.append(dict(
                        step=i, epoch_ns=epoch_ns, wall_ms=(end-start)/1e6, host_dispatch_ms=(issued-start)/1e6,
                        post_dispatch_sync_ms=(end-issued)/1e6, data_ms=load, loss=float(loss)/valid,
                        effective_tokens=valid, stream_ms=events[0].elapsed_time(events[3]),
                        forward_including_input_stream_ms=events[0].elapsed_time(events[1]) if not graph else None,
                        graph_stream_ms=events[0].elapsed_time(events[2]) if graph else None,
                        backward_stream_ms=events[1].elapsed_time(events[2]) if not graph else None,
                        optimizer_stream_ms=events[2].elapsed_time(events[3]),
                        retries=torch.cuda.memory_stats()["num_alloc_retries"]-retry0,
                        allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                        scheduler_before=stats0, scheduler_after=scheduler(),
                        graph_replays=graph.replays if graph else 0, graph_fallbacks=graph.fallbacks if graph else 0))
            after = {name: dict(counters[name]) for name in before}
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
    if args.mode == "profile":
        trace = args.output.with_suffix(".trace.json")
        profile.export_chrome_trace(str(trace))
        kernel_rows = trace_rows(trace)
        for row in rows:
            row.update(kernel_rows.get(f"audit_step_{row['step']:02}", {}))
    if graph and (graph.fallbacks or graph.replays < 30):
        raise RuntimeError("CUDA Graph did not replay the measured steps")
    metadata.update(mode=args.mode, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    backend=model.attention_backend, length=length, batch=1, depth=config.n_layer,
                    width=config.n_embd, vocab_size=config.vocab_size, ffn=config.ffn_hidden_dim, seed=args.seed,
                    warmup_ms=warmup, compiler_before=before, compiler_after=after)
    metadata.update(wall=summarize([r["wall_ms"] for r in rows]), stream=summarize([r["stream_ms"] for r in rows]),
                    kernel_active=summarize([r["kernel_active_ms"] for r in rows if "kernel_active_ms" in r]),
                    effective_tokens_per_second=sum(r["effective_tokens"] for r in rows) /
                    (sum(r["wall_ms"] for r in rows) / 1000), rows=rows)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
