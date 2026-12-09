"""CUDA wrapper and sampling microbenchmarks with fixed inputs and no service scheduler."""

import argparse
import statistics
import time

import torch

from chat.engine import sample_next_token
from nanochat.model.flash_attention import (
    attention_backend,
    fa2_kvcache_ineligibility,
    flash_attn_with_kvcache,
    trace_attention_dispatch,
)
from tasks.eval_artifacts import atomic_write_json
from tasks.runtime_bench import package_version, parse_positive_int_list, percentile


def measure(call, *, warmup, iterations):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    started = time.perf_counter()
    result = None
    for i in range(iterations):
        start[i].record()
        result = call()
        end[i].record()
    torch.cuda.synchronize()
    host_ms = (time.perf_counter() - started) * 1000 / iterations
    elapsed_ms = [first.elapsed_time(last) for first, last in zip(start, end, strict=True)]
    return result, {
        "cuda_elapsed_ms": elapsed_ms,
        "cuda_p50_ms": statistics.median(elapsed_ms),
        "cuda_p95_ms": percentile(elapsed_ms, 0.95),
        "wall_ms_per_call": host_ms,
    }


def profile(call):
    from torch.profiler import ProfilerActivity, profile as torch_profile

    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(10):
            call()
    return [
        {"op": event.key, "calls": event.count, "self_cpu_us": event.self_cpu_time_total,
         "self_cuda_us": event.self_device_time_total}
        for event in trace.key_averages()
        if event.self_device_time_total or event.self_cpu_time_total >= 10
    ]


def decode_rows(args, device, dtype):
    for batch_size in args.batch_sizes:
        for context in args.contexts:
            pages_per_row = (context + 1 + args.page_size - 1) // args.page_size
            positions = torch.full((batch_size,), context, device=device, dtype=torch.int32)
            q = torch.randn(batch_size, 1, args.heads, args.head_dim, device=device, dtype=dtype)
            k, v = (torch.randn(batch_size, 1, args.kv_heads, args.head_dim, device=device, dtype=dtype)
                    for _ in range(2))
            for layout in args.layouts:
                rows, width = (batch_size, context + 1) if layout == "dense" else (
                    batch_size * pages_per_row, args.page_size
                )
                cache = tuple(torch.randn(rows, width, args.kv_heads, args.head_dim, device=device, dtype=dtype)
                              for _ in range(2))
                table = None if layout == "dense" else (
                    torch.arange(rows - 1, -1, -1, device=device, dtype=torch.int32).view(batch_size, pages_per_row)
                )
                kwargs = dict(k=k, v=v, cache_seqlens=positions, cache_position=context,
                              max_cache_length=context + 1, page_table=table, causal=True)

                def call():
                    return flash_attn_with_kvcache(q, *cache, **kwargs)

                reference = None
                for backend in ("sdpa", "fa2"):
                    labels = dict(layout=layout, batch_size=batch_size, context=context, backend=backend)
                    reason = None if backend == "sdpa" else fa2_kvcache_ineligibility(
                        device=device, dtype=dtype, head_dim=args.head_dim,
                        page_size=args.page_size if table is not None else None,
                    )
                    if reason:
                        yield {**labels, "status": "unavailable", "reason": reason}
                        continue
                    with attention_backend(backend), trace_attention_dispatch() as routes:
                        result, timing = measure(call, warmup=args.warmup, iterations=args.iterations)
                        operators = profile(call) if args.profile else None
                    if backend == "sdpa":
                        reference = result.float()
                    delta = (result.float() - reference).abs()
                    yield {
                        **labels, **timing, "status": "measured", "routes": sorted(routes), "operators": operators,
                        "max_abs_error": delta.max().item(),
                        "max_relative_error_floor_1e_2": (delta / reference.abs().clamp_min(0.01)).max().item(),
                    }


def sampling_rows(args, device, dtype):
    for batch_size in args.batch_sizes:
        logits = torch.randn(batch_size, args.vocab_size, device=device, dtype=dtype)
        generators = [torch.Generator(device=device).manual_seed(42 + i) for i in range(batch_size)]

        def rowwise(temperature, top_k=None, top_p=None):
            return torch.cat([
                sample_next_token(logits[i:i + 1], rng, temperature=temperature, top_k=top_k, top_p=top_p)
                for i, rng in enumerate(generators)
            ]).reshape(-1).tolist()

        def batched_greedy():
            return logits.argmax(dim=-1).tolist()

        if rowwise(0.0) != batched_greedy():
            raise RuntimeError("batched greedy changed output on identical logits")
        variants = {
            "rowwise_greedy": lambda: rowwise(0.0),
            "batched_greedy": batched_greedy,
            "temperature": lambda: rowwise(0.8),
            "top_k": lambda: rowwise(0.8, 40),
            "top_p": lambda: rowwise(0.8, top_p=0.9),
            "top_k_p": lambda: rowwise(0.8, 40, 0.9),
        }
        for name, call in variants.items():
            _, timing = measure(call, warmup=args.warmup, iterations=args.iterations)
            yield {"batch_size": batch_size, "sampling": name, **timing,
                   "operators": profile(call) if args.profile else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["decode", "sampling"], default="decode")
    parser.add_argument("--contexts", type=parse_positive_int_list, default="128,512,1024,2048,4096")
    parser.add_argument("--batch-sizes", type=parse_positive_int_list, default="1,4,8")
    parser.add_argument("--layouts", choices=["dense", "paged"], nargs="+", default=["paged"])
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--kv-heads", type=int, default=3)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=13000)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if min(args.heads, args.kv_heads, args.head_dim, args.page_size, args.vocab_size, args.iterations) < 1:
        parser.error("geometry and iterations must be positive")
    if args.heads % args.kv_heads or args.warmup < 0:
        parser.error("--kv-heads must divide --heads and --warmup cannot be negative")
    if not torch.cuda.is_available():
        parser.error("this microbenchmark requires CUDA")
    device, dtype = torch.device("cuda"), getattr(torch, args.dtype)
    torch.manual_seed(4318)
    with torch.inference_mode():
        rows = list(decode_rows(args, device, dtype) if args.mode == "decode" else sampling_rows(args, device, dtype))
    atomic_write_json(args.output, {
        "schema": "nanochat.kv_decode_microbench.v1",
        "environment": {"gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
                        "torch": torch.__version__, "cuda": torch.version.cuda, "fa2": package_version("flash-attn")},
        "config": vars(args), "rows": rows,
    }, pretty=True)


if __name__ == "__main__":
    main()
