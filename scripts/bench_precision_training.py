"""Single-GPU full-update precision benchmark; no data loading or compilation in timing."""
import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles.fp8 import enable as enable_fp8

CASES = ("fp32_strict", "fp32_tf32", "bf16", "fp16", "fp8_tensorwise")


def build(case, attention_policy="best"):
    dtype = {"fp32_strict": "float32", "fp32_tf32": "float32", "bf16": "bfloat16",
             "fp16": "float16", "fp8_tensorwise": "bfloat16"}[case]
    policy = resolve_precision_policy("cuda", dtype, strict_fp32=case == "fp32_strict")
    apply_precision_policy(policy)
    torch.manual_seed(2026)
    cfg = GPTConfig(sequence_len=2048, vocab_size=8192, n_layer=4, n_embd=512,
                    n_head=8, n_kv_head=2, compute_dtype=dtype)
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa" if dtype == "float32" or attention_policy == "sdpa" else "fa2")
    if case == "fp8_tensorwise":
        enable_fp8(model, "cuda", "tensorwise", lambda _: None)
    optimizer = mixed_optimizer(model, lr=3e-4)
    scaler = torch.amp.GradScaler("cuda") if case == "fp16" else None
    return model.train(), optimizer, scaler, policy


def update(model, optimizer, scaler, tokens, events=None, *, graph=False):
    def mark(index):
        if events is not None:
            events[index].record()
    optimizer.zero_grad(set_to_none=not graph)
    mark(0)
    loss = model(tokens[:, :-1], targets=tokens[:, 1:])
    mark(1)
    if scaler:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    mark(2)
    # Single GPU: there is no distributed gradient collective.
    if scaler:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    mark(3)
    return loss.detach()


def eager(case, tokens, warmup, steps, *, attention_policy="best"):
    gc.collect(); torch.cuda.empty_cache()
    model, optimizer, scaler, policy = build(case, attention_policy)
    def measured(events=None):
        scale = scaler.get_scale() if scaler else None
        loss = update(model, optimizer, scaler, tokens, events, graph=True)
        return loss, scaler is None or scaler.get_scale() >= scale

    warmup_successes = 0
    for _ in range(warmup):
        _, success = measured()
        warmup_successes += int(success)
    event_rows = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(steps)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measured_losses = []
    successes = 0
    wall_start = time.perf_counter()
    for events in event_rows:
        loss, success = measured(events)
        successes += int(success)
        measured_losses.append(loss)
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter()-wall_start)*1000/steps
    timings = [[events[i].elapsed_time(events[i+1]) for i in range(3)] for events in event_rows]
    losses = [float(loss) for loss in measured_losses]
    columns = list(zip(*timings))
    stage = dict(forward_ms=statistics.median(columns[0]), backward_ms=statistics.median(columns[1]),
                 reduction_ms=0.0, optimizer_ms=statistics.median(columns[2]))
    gpu = [sum(row) for row in timings]
    row = dict(case=case, mode="eager", stage=stage, gpu_step_ms=statistics.median(gpu),
               wall_step_ms=wall_ms, tokens_s=4096000*successes/(steps*wall_ms),
               attempted_updates=steps, successful_updates=successes, warmup_successes=warmup_successes,
               measurement_mode="scale_checked_latency" if scaler else "window_throughput",
               backend=model.attention_backend,
               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               loss_first=losses[0], loss_last=losses[-1],
               loss_finite=all(math.isfinite(x) for x in losses),
               gradients_finite=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
               parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()),
               scaler_scale=scaler.get_scale() if scaler else None,
               policy=policy.as_dict(), samples_gpu_ms=gpu)
    del model, optimizer, scaler
    return row


def graphed(case, tokens, warmup, steps, *, attention_policy="best"):
    gc.collect(); torch.cuda.empty_cache()
    if case == "fp16":
        return dict(case=case, mode="graph", status="BLOCKED", reason="Dynamic GradScaler step/update is not captured by this isolated benchmark")
    model, optimizer, scaler, policy = build(case, attention_policy)
    for _ in range(warmup):
        update(model, optimizer, scaler, tokens, graph=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = update(model, optimizer, scaler, tokens, graph=True)
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(steps+1)]
    wall_start = time.perf_counter()
    events[0].record()
    for event in events[1:]:
        graph.replay()
        event.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter()-wall_start)*1000/steps
    samples = [a.elapsed_time(b) for a,b in zip(events,events[1:])]
    return dict(case=case, mode="graph", gpu_step_ms=statistics.median(samples),
                wall_step_ms=wall_ms, tokens_s=4096000/wall_ms,
                attempted_updates=steps, successful_updates=steps, warmup_successes=2*warmup,
                measurement_mode="window_throughput", backend=model.attention_backend,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                loss_last=float(loss),
                loss_finite=bool(torch.isfinite(loss)), loss_check_scope="final_replay",
                gradients_finite=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
                parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()),
                samples_gpu_ms=samples, policy=policy.as_dict())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--attention-policy", choices=("sdpa", "best"), default="best")
    parser.add_argument("--out", type=Path, default=Path("outputs/precision_performance_report.json"))
    args = parser.parse_args()
    if args.warmup < 10 or args.steps < 30:
        parser.error("At least 10 warmup and 30 measured steps are required")
    if args.out.exists():
        parser.error("Choose a fresh output path")
    from experiments.performance.report import capture_environment
    from nanochat.run_identity import _write_json_atomic

    torch.manual_seed(42026)
    tokens = torch.randint(8192, (2, 2049), device="cuda")
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  batch=2, sequence=2048, layers=4, width=512, vocab=8192,
                  warmup=args.warmup, steps=args.steps, rows=[],
                  measurement_environment=capture_environment(), attention_policy=args.attention_policy,
                  planned=[{"case": case, "mode": mode} for case in CASES for mode in ("eager", "graph")])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        for mode, runner in (("eager", eager), ("graph", graphed)):
            # CUDA Graph capture rolls back its recorded update. Only eager
            # warmup and replay warmup advance optimizer state.
            pre_measure_updates = 2 * args.warmup
            if case == "fp8_tensorwise" and torch.cuda.get_device_capability() < (8, 9):
                row = dict(case=case, mode=mode, status="UNSUPPORTED", reason="FP8 requires SM 8.9 or newer")
            else:
                try:
                    row = runner(case, tokens, pre_measure_updates if mode == "eager" else args.warmup,
                                 args.steps, attention_policy=args.attention_policy)
                except Exception as error:
                    category = "OOM" if isinstance(error, torch.cuda.OutOfMemoryError) else "CLEAN_PROCESS_REQUIRED"
                    report["rows"].append(dict(case=case, mode=mode, status="FAIL", category=category,
                                               reason=f"{type(error).__name__}: {error}"))
                    _write_json_atomic(args.out, report)
                    raise
            row["pre_measure_updates"] = row.get("warmup_successes")
            report["rows"].append(row)
            _write_json_atomic(args.out, report)
            print(case, mode, round(row.get("tokens_s", 0)), row.get("status", "OK"), flush=True)


if __name__ == "__main__":
    main()
