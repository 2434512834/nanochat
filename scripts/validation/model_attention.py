"""Isolated, profiled attention probes. Timing includes a masked synthetic CE and backward."""
from __future__ import annotations

import json
import math
import os
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.flash_attention import flash_attn_func, flash_attn_with_kvcache, resolve_attention_backend
from nanochat.gpt import _supervised_cross_entropy
from scripts.bench_dense_zh import BACKENDS, OPS
from .model import DTYPES, TOL, compare, require


BACKEND_NAMES = ("auto", *BACKENDS, "fa2", "fa2-torch", "fa3", "native-auto")


def distribution(samples):
    if not samples or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError("Expected positive finite latency observations")
    mean, sd = statistics.fmean(samples), statistics.pstdev(samples)
    return dict(n=len(samples), mean=mean, median=statistics.median(samples), std=sd,
                cv=sd / mean, p95=sorted(samples)[math.ceil(.95 * len(samples)) - 1])


def _reference(q, k, v):
    """Explicit causal mask and independent mapping from query heads to KV heads."""
    length, heads, width = q.shape[1:]
    index = torch.arange(heads, device=q.device) // (heads // k.size(2))
    keys = k.index_select(2, index).transpose(1, 2)
    values = v.index_select(2, index).transpose(1, 2)
    scores = q.transpose(1, 2) @ keys.transpose(-1, -2) / math.sqrt(width)
    future = torch.ones(length, length, device=q.device, dtype=torch.bool).triu(1)
    return (scores.masked_fill(future, -torch.inf).softmax(-1) @ values).transpose(1, 2)


def observed_backend(request, selected, ops, kernels, *, gpu):
    """Reject a conflicting dispatch even if its numerical result is identical."""
    observed = {name for name, token in OPS.items() if any(token in op for op in ops)}
    if selected in ("fa2", "fa3"):
        require(not observed, f"{selected} fell back to {observed}")
        require(any(any(word in kernel.lower() for word in ("flash", "fmha", "attn"))
                    for kernel in kernels), "No external attention kernel evidence")
        return selected
    require(len(observed) == 1, f"Missing or mixed SDPA evidence: {ops}")
    actual = observed.pop()
    expected = "flash" if selected == "fa2-torch" else request
    if expected in BACKENDS:
        require(actual == expected, f"Unexpected fallback {expected} -> {actual}")
    require(not gpu or kernels, "No CUDA activity captured")
    return actual


def _profile(call, ctx, backend):
    gpu = ctx.device == "cuda"
    activities = [torch.profiler.ProfilerActivity.CPU]
    if gpu:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profile:
        value = call()
        if gpu:
            torch.cuda.synchronize()
    events = profile.events()
    ops = sorted({e.name for e in events if "scaled_dot_product" in e.name or "flash_attn" in e.name})
    kernels = sorted({e.name[:200] for e in events if e.device_type == torch.autograd.DeviceType.CUDA})
    actual = observed_backend(ctx.backend, backend.name, ops, kernels, gpu=gpu)
    return value, dict(backend=actual, ops=ops, kernels=kernels)


def _measure(step, ctx):
    gpu = ctx.device == "cuda"
    for _ in range(ctx.warmup):
        step()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(ctx.steps):
        if gpu:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = step()
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end))
        else:
            start = time.perf_counter_ns()
            result = step()
            timings.append((time.perf_counter_ns() - start) / 1e6)
        require(all(t.isfinite().all() for t in result), "nonfinite timed forward/backward")
        del result
    return timings, torch.cuda.max_memory_allocated() if gpu else None


def _probe(ctx, row):
    gpu = ctx.device == "cuda"
    request = ctx.backend
    if not gpu and request not in ("auto", "math", "native-auto"):
        row.update(status="BLOCKED", reason="CUDA-only backend requested on CPU")
        return
    name = request
    if request in BACKENDS or request == "auto":
        name = "sdpa"
    elif request == "native-auto":
        name = "auto"
    torch.manual_seed(ctx.seed)
    dtype = getattr(torch, DTYPES[ctx.dtype])
    length = ctx.length
    selection = {}
    row.update(selection=selection)
    backend = resolve_attention_backend(ctx.device, dtype, 32, name, report=selection)
    row["selected"] = backend.name
    if name != "auto":
        require(backend.name == name, f"Unexpected selection {name} -> {backend.name}")
    if backend.implementation is not None:
        row["implementation"] = backend.implementation.__name__
    data = [torch.randn(1, length, h, 32, device=ctx.device, dtype=dtype, requires_grad=True)
            for h in (4, ctx.kv, ctx.kv)]
    targets = torch.randint(128, (1, length), device=ctx.device)
    targets[:, 3::4] = -1
    row.update(input_tokens=targets.numel(), supervised_tokens=targets.ne(-1).sum().item())

    def step():
        y = flash_attn_func(*data, causal=True, backend=backend)
        loss = _supervised_cross_entropy(y.flatten(2), targets, "mean")
        return y.detach(), loss.detach(), *torch.autograd.grad(loss, data)

    inputs = [tensor.detach().double().requires_grad_() for tensor in data]
    reference = _reference(*inputs)
    ref_loss = torch.nn.functional.cross_entropy(reference.reshape(-1, 128), targets.flatten(), ignore_index=-1)
    expected = (reference.detach(), ref_loss.detach(), *torch.autograd.grad(ref_loss, inputs))
    del reference, inputs, ref_loss
    forced = sdpa_kernel(getattr(SDPBackend, BACKENDS[request])) if request in BACKENDS else nullcontext()
    with forced:
        actual, row["train_trace"] = _profile(step, ctx, backend)
        errors = row["error"] = {}
        for label, got, truth in zip(("output", "loss", "dq", "dk", "dv"), actual, expected, strict=True):
            tol = TOL[ctx.dtype]
            if label.startswith("d"):
                require(got.count_nonzero(), f"{label}: all-zero gradient")
                # Gradients of a mean loss scale down with the token denominator.
                tol /= row["supervised_tokens"]
            errors[label] = compare(got, truth, tol, label, rtol=TOL[ctx.dtype])
        q, k, v = (tensor.detach() for tensor in data)
        keys, values = torch.full_like(k, torch.nan), torch.full_like(v, torch.inf)

        def cached(start, end):
            positions = torch.full((1,), start, dtype=torch.int32, device=ctx.device)
            return flash_attn_with_kvcache(q[:, start:end], keys, values, k[:, start:end], v[:, start:end],
                                           positions, backend=backend)

        prefix, row["prefill_trace"] = _profile(lambda: cached(0, length - 1), ctx, backend)
        last, row["decode_trace"] = _profile(lambda: cached(length - 1, length), ctx, backend)
        errors["cache"] = compare(torch.cat((prefix, last), 1), expected[0], TOL[ctx.dtype], "cached attention")
        require(torch.equal(keys, k) and torch.equal(values, v), "incorrect KV writes")
        del actual, expected, prefix, last
        keys = values = None
        samples, peak = _measure(step, ctx)
    stats = distribution(samples)
    row.update(status="PASS", samples_ms=samples, latency_ms=stats, peak_allocated_bytes=peak,
               input_tokens_per_second=1000 * row["input_tokens"] / stats["mean"],
               supervised_tokens_per_second=1000 * row["supervised_tokens"] / stats["mean"])


def _worker(ctx):
    if ctx.device == "cuda":
        limit = os.environ.get("NANOCHAT_VALIDATION_VRAM_GIB")
        if limit:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., float(limit) * 2**30 / total))
        torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for length in ctx.lengths:
        for kv in (4, 2):
            for backend in ctx.backends:
                ctx.length, ctx.kv, ctx.backend = length, kv, backend
                row = dict(request=backend, length=length, kv_heads=kv, query_heads=4, head_dim=32,
                           dtype=ctx.dtype, pid=os.getpid(), repeat=ctx.repeat, seed=ctx.seed,
                           device=ctx.device, warmup=ctx.warmup, steps=ctx.steps)
                try:
                    _probe(ctx, row)
                except (RuntimeError, AssertionError, ValueError, ImportError) as exc:
                    unavailable = ("no available kernel", "no viable backend", "unsupported dtype",
                                   "unsupported gpu", "内核不可用", "未编译 cuda flashattention")
                    blocked = isinstance(exc, (torch.cuda.OutOfMemoryError, ImportError)) or (
                        isinstance(exc, RuntimeError) and any(word in str(exc).lower() for word in unavailable))
                    row.update(status="BLOCKED" if blocked else "FAIL", reason=f"{type(exc).__name__}: {exc}")
                rows.append(row)
    with Path(ctx.result).open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, allow_nan=False, ensure_ascii=False)


def _summarize(rows, repeats):
    groups = {}
    for row in rows:
        name = f"{row['request']}_kv{row['kv_heads']}_t{row['length']}"
        groups.setdefault(name, []).append(row)
    metrics, summary = {}, {}
    for name, group in groups.items():
        require(sorted(r["repeat"] for r in group) == list(range(repeats)), "missing or duplicate repeat")
        if any(r["status"] != "PASS" for r in group):
            continue
        traces = {tuple(row[key]["backend"] for key in ("train_trace", "prefill_trace", "decode_trace"))
                  for row in group}
        require(len(traces) == 1, f"inconsistent observed backends across repetitions: {traces}")
        latency = distribution([ms for r in group for ms in r["samples_ms"]])
        process = distribution([r["latency_ms"]["mean"] for r in group])
        summary[name] = dict(latency_ms=latency, independent_means_ms=process)
        metrics[f"{name}_mean_ms"] = latency["mean"]
        metrics[f"{name}_p95_ms"] = latency["p95"]
        for kind in ("input_tokens", "supervised_tokens"):
            metrics[f"{name}_{kind}_per_second"] = group[0][kind] * 1000 / latency["mean"]
    statuses = {r["status"] for r in rows}
    if "FAIL" in statuses:
        status = "FAIL"
    elif statuses == {"PASS"}:
        status = "PASS"
    else:
        status = "PARTIAL" if summary else "BLOCKED"
    return dict(status=status, metrics=metrics, summary=summary, cases=rows,
                scope="attention + masked synthetic CE + backward, no optimizer",
                reason=" | ".join(dict.fromkeys(r["reason"] for r in rows if "reason" in r)))


def run(ctx):
    backends = [s.strip() for s in ctx.backends.split(",")]
    if len(set(backends)) != len(backends) or set(backends) - set(BACKEND_NAMES):
        raise ValueError(f"Choose unique backends from {BACKEND_NAMES}")
    if not ctx.lengths or len(set(ctx.lengths)) != len(ctx.lengths) or any(
            not 2 <= length <= (2048 if ctx.formal else 256) for length in ctx.lengths):
        raise ValueError("FP64 attention reference needs unique lengths in [2, 256] or [2, 2048] for formal runs")
    if min(ctx.steps, ctx.repeats) < 1 or ctx.warmup < 0:
        raise ValueError("steps and repeats must be positive and warmup nonnegative")
    rows = []
    for repeat in range(ctx.repeats):
        result = ctx.output / f"attention-{repeat}.json"
        options = dict(seed=ctx.seed, lengths=ctx.lengths, dtype=ctx.dtype, device=ctx.device,
                       steps=ctx.steps, warmup=ctx.warmup, backends=backends, repeat=repeat,
                       result=str(result))
        # The outer validation driver enforces timeouts on the entire process group.
        subprocess.run([sys.executable, "-m", "scripts.validation.model_attention", json.dumps(options)],
                       check=True)
        batch = json.loads(result.read_text(encoding="utf-8"))
        expected = {(b, k, t) for b in backends for k in (2, 4) for t in ctx.lengths}
        observed = {(r["request"], r["kv_heads"], r["length"]) for r in batch}
        require(observed == expected and len(batch) == len(expected), "missing or duplicate attention case")
        rows.extend(batch)
    return _summarize(rows, ctx.repeats)


if __name__ == "__main__":
    _worker(Namespace(**json.loads(sys.argv[1])))
