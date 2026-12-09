"""Benchmark loaded checkpoints across batch sizes.

Runtime reports default to ``NANOCHAT_BASE_DIR/benchmarks`` so benchmark
artifacts stay outside the source tree.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import os
import statistics
import sys
import time
from contextlib import nullcontext

import torch

from chat.continuous_batching import ContinuousBatchingEngine
from chat.engine import Engine
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init, print0
from nanochat.model.flash_attention import (
    attention_backend,
    available_attention_backends,
    can_use_fa3_for,
    fa2_kvcache_ineligibility,
    trace_attention_dispatch,
)
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from nanochat.runtime.paths import get_base_dir
from tasks.eval_artifacts import (
    atomic_write_json,
    checkpoint_report_filename,
    resolved_checkpoint_from_meta,
)


def close_runtime_engine(engine):
    close = getattr(engine, "close", None)
    if callable(close):
        close()


def runtime_engine_stats(engine):
    stats = getattr(engine, "stats", None)
    if not callable(stats):
        raise RuntimeError("runtime benchmark engine does not expose stats()")
    return stats()


SCHEMA = "nanochat.runtime_bench.v4"
SUPPORTED_BENCHMARK_BACKENDS = frozenset({"auto", "fa2", "fa3", "sdpa", "flashinfer", "triton"})


def parse_positive_int_list(raw: str) -> list[int]:
    values = []
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = int(item)
        except ValueError as exc:
            raise ValueError(f"invalid integer in list: {item!r}") from exc
        if value < 1:
            raise ValueError(f"list values must be positive: {value}")
        values.append(value)
    if not values:
        raise ValueError("list must contain at least one positive integer")
    return sorted(set(values))


def parse_backend_list(raw: str) -> list[str]:
    values = []
    for item in str(raw).split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item not in SUPPORTED_BENCHMARK_BACKENDS:
            supported = ", ".join(sorted(SUPPORTED_BENCHMARK_BACKENDS))
            raise ValueError(f"unknown attention backend {item!r}; choose from {supported}")
        if item not in values:
            values.append(item)
    if not values:
        raise ValueError("attention backend list must contain at least one backend")
    return values


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory_bytes(device):
    if torch.device(device).type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def build_prompt_tokens(tokenizer, prompt_text: str, target_tokens: int | None):
    conversation = {"messages": [{"role": "user", "content": prompt_text}]}
    tokens = tokenizer.render_for_completion(conversation)
    if target_tokens is None or len(tokens) >= target_tokens:
        return tokens if target_tokens is None else tokens[:target_tokens]
    repeated = prompt_text
    while len(tokens) < target_tokens:
        repeated += "\n\n请继续基于上下文给出准确、简洁、可验证的回答。"
        conversation["messages"][0]["content"] = repeated
        tokens = tokenizer.render_for_completion(conversation)
    return tokens[:target_tokens]


def make_engine(
    model,
    tokenizer,
    args,
    batch_size,
    *,
    force_continuous=False,
):
    use_continuous = args.continuous_batching or force_continuous
    if not use_continuous:
        return Engine(model, tokenizer)
    return ContinuousBatchingEngine(
        model,
        tokenizer,
        max_batch_size=max(batch_size, args.max_batch_size),
        max_pending_requests=args.max_pending_requests,
        page_size=args.kv_page_size,
        num_pages=args.kv_cache_pages,
        prefill_chunk_size=args.prefill_chunk_size,
        batch_token_budget=getattr(args, "batch_token_budget", None),
        hybrid_batching=getattr(args, "hybrid_batching", False),
        prefix_cache_entries=0 if getattr(args, "prefix_cache", "off") == "off" else args.prefix_cache_entries,
        record_kv_usage=getattr(args, "profile_kv_usage", False),
    )


def completion_digest(results, prompt_lengths):
    digest = hashlib.sha256()
    for row, prompt_length in zip(results, prompt_lengths, strict=True):
        generated = row[prompt_length:]
        digest.update(len(generated).to_bytes(8, "little"))
        for token in generated:
            digest.update(int(token).to_bytes(8, "little", signed=False))
    return digest.hexdigest()


def run_call(
    engine, prompt_tokens, *, batch_size, max_new_tokens, seed, device,
    on_stream_event=None, on_queue_time=None, short_prompt_tokens=None,
    request_interval_sec=0.0, temperature=0.0, top_k=None, top_p=1.0,
):
    stream_options = {"on_stream_event": on_stream_event} if on_stream_event is not None else {}
    if on_queue_time is not None:
        stream_options["on_queue_time"] = on_queue_time
    if request_interval_sec:
        stream_options["request_interval_sec"] = request_interval_sec
    if temperature == 0.0 and top_k is None:
        top_k = 1
    generation = dict(max_tokens=max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)
    prompt_lengths = [len(prompt_tokens)] * batch_size
    sync(device)
    started = time.perf_counter()
    with torch.inference_mode():
        if short_prompt_tokens is None:
            results, _masks = engine.generate_batch(
                prompt_tokens, num_samples=batch_size, **generation, **stream_options
            )
        else:
            short_prompt = prompt_tokens[:short_prompt_tokens]
            rows = [short_prompt if index % 2 == 0 else prompt_tokens for index in range(batch_size)]
            prompt_lengths = [len(row) for row in rows]
            results, _masks = engine.generate_batch_rows(rows, **generation, **stream_options)
    sync(device)
    elapsed = time.perf_counter() - started
    generated_tokens = sum(
        len(row) - length for row, length in zip(results, prompt_lengths, strict=True)
    )
    return elapsed, generated_tokens, completion_digest(results, prompt_lengths)


def benchmark_variant(engine, prompt_tokens, *, batch_size, args, device, routes=None):
    short_prompt_tokens = getattr(args, "short_prompt_tokens", None)
    request_count = getattr(args, "requests_per_iteration", None) or batch_size
    prefix_cache = getattr(args, "prefix_cache", "off")
    generation = dict(
        batch_size=request_count,
        max_new_tokens=args.max_new_tokens,
        device=device,
        short_prompt_tokens=short_prompt_tokens,
        request_interval_sec=getattr(args, "request_interval_ms", 0.0) / 1000,
        temperature=getattr(args, "temperature", 0.0),
        top_k=getattr(args, "top_k", None),
        top_p=getattr(args, "top_p", 1.0),
    )

    def prepare_prefix():
        if prefix_cache in {"cold", "partial"}:
            engine.clear_prefix_cache()
        if prefix_cache == "partial":
            engine.generate_batch(prompt_tokens[:args.prefix_prime_tokens], max_tokens=1, temperature=0.0)

    if prefix_cache == "warm":
        engine.generate_batch(prompt_tokens, max_tokens=1, temperature=0.0)
        if short_prompt_tokens is not None:
            engine.generate_batch(prompt_tokens[:short_prompt_tokens], max_tokens=1, temperature=0.0)
    for warmup_index in range(args.warmup):
        prepare_prefix()
        run_call(engine, prompt_tokens, seed=args.seed + warmup_index, **generation)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    generated = []
    completion_digests = []
    continuous = isinstance(engine, ContinuousBatchingEngine)
    ttft = []
    itl = []
    request_latencies = []
    queue_time = []
    previous_emitted = [None] * request_count
    prefix_exact = prefix_longest = 0

    def on_stream_event(index, submitted_at, event_at, finished):
        if finished:
            request_latencies.append(event_at - submitted_at)
            return
        previous = previous_emitted[index]
        if previous is None:
            ttft.append(event_at - submitted_at)
        else:
            itl.append(event_at - previous)
        previous_emitted[index] = event_at

    for iteration in range(args.iterations):
        prepare_prefix()
        previous_emitted[:] = [None] * request_count
        before = engine.stats() if continuous else None
        with (trace_attention_dispatch() if routes is not None else nullcontext()) as call_routes:
            elapsed, generated_tokens, completion_sha256 = run_call(
                engine,
                prompt_tokens,
                seed=args.seed + args.warmup + iteration,
                on_stream_event=on_stream_event if continuous else None,
                on_queue_time=(lambda _row, latency: queue_time.append(latency)) if continuous else None,
                **generation,
            )
        if routes is not None:
            routes.update(call_routes)
        if continuous:
            after = engine.stats()
            prefix_exact += after["prefix_exact_hits"] - before["prefix_exact_hits"]
            prefix_longest += after["prefix_longest_hits"] - before["prefix_longest_hits"]
        samples.append(elapsed)
        generated.append(generated_tokens)
        completion_digests.append(completion_sha256)
    total_time = sum(samples)
    total_generated = sum(generated)
    row = {
        "batch_size": batch_size,
        "iterations": args.iterations,
        "prompt_tokens": len(prompt_tokens),
        "max_new_tokens": args.max_new_tokens,
        "batch_latency_mean_sec": statistics.fmean(samples),
        "generated_tokens": total_generated,
        "tok_per_sec": total_generated / total_time if total_time > 0 else 0.0,
        "requests": request_count * args.iterations,
        "requests_per_sec": request_count * args.iterations / total_time if total_time > 0 else 0.0,
        "peak_vram_bytes": peak_memory_bytes(device),
        # Same prompt/seed/decoding settings produce a comparable digest across
        # backend and batch-size runs; it is evidence for consistency, not a
        # substitute for task-level quality evaluation.
        "completion_sha256": hashlib.sha256(
            "".join(completion_digests).encode("ascii")
        ).hexdigest(),
    }
    if short_prompt_tokens is not None:
        row["short_prompt_tokens"] = short_prompt_tokens
    timings = {"batch_latency": samples}
    if continuous:
        timings.update(ttft=ttft, itl=itl, stream_request_latency=request_latencies, queue_time=queue_time)
        row.update(prefix_exact_hits=prefix_exact, prefix_longest_hits=prefix_longest,
                   prefix_hit_rate=(prefix_exact + prefix_longest) / row["requests"])
        row["runtime_stats"] = engine.stats()
    for name, values in timings.items():
        row[f"{name}_samples"] = len(values)
        for percentile_point in (50, 95, 99):
            row[f"{name}_p{percentile_point}_sec"] = percentile(values, percentile_point / 100)
    if getattr(args, "raw_samples", False):
        row["raw_seconds"] = timings
    return row


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-i", "--source", required=True, choices=["base", "mid", "sft", "dpo", "rl"]
    )
    parser.add_argument("-g", "--model-tag", default=None)
    parser.add_argument("-s", "--step", type=parse_checkpoint_step, default=None)
    parser.add_argument("--device-type", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument(
        "--batch-sizes", default="1,4,8", help="comma-separated positive batch sizes"
    )
    parser.add_argument(
        "--prompt", default="请阅读下面的中文材料，提炼三条结论，并指出仍需核实的信息。"
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=None,
        help="truncate or extend the prompt to this rendered-token length",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--attention-backends",
        default="auto",
        help="comma-separated backend sweep: auto,sdpa,fa2,fa3,flashinfer,triton",
    )
    parser.add_argument("--continuous-batching", action="store_true")
    parser.add_argument(
        "--benchmark-preset",
        choices=["off", "serving_balanced", "serving_high_qps"],
        default="off",
        help="apply opt-in continuous-batching sweep defaults without overriding explicitly provided CLI flags",
    )
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--max-pending-requests", type=int, default=256)
    parser.add_argument("--kv-page-size", type=int, default=256)
    parser.add_argument("--kv-cache-pages", type=int, default=64)
    parser.add_argument("--kv-token-budget", type=int, help="derive page count from this capacity in tokens")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--prefix-cache", choices=["off", "cold", "warm", "partial"], default="off")
    parser.add_argument("--prefix-cache-entries", type=int, default=64)
    parser.add_argument("--prefix-prime-tokens", type=int, help="prefix length to prime in partial mode")
    parser.add_argument("--request-interval-ms", type=float, default=0.0)
    parser.add_argument("--requests-per-iteration", type=int, help="arrival stream length for staggered mode")
    parser.add_argument("--raw-samples", action="store_true")
    parser.add_argument("--profile-kv-usage", action="store_true",
                        help="sample paged pool occupancy and active-page fragmentation inside the worker")
    parser.add_argument("--prefill-chunk-size", type=int, default=256)
    parser.add_argument(
        "--short-prompt-tokens",
        type=int,
        help="alternate this shorter prompt length with the full prompt in continuous batches",
    )
    parser.add_argument(
        "--hybrid-batching",
        action="store_true",
        help="opt in to mixed Prefill and Decode model forwards with continuous batching",
    )
    parser.add_argument(
        "--batch-token-budget",
        type=int,
        help=(
            "continuous batching input tokens per tick; "
            "defaults to chunk size plus active request cap"
        ),
    )
    parser.add_argument(
        "--output",
        default="auto",
        help="JSON output path; auto writes under NANOCHAT_BASE_DIR/benchmarks",
    )
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def apply_benchmark_preset(args, cli_flags):
    def not_provided(*names):
        return not any(name in cli_flags for name in names)

    if args.benchmark_preset == "off":
        return
    if not_provided("--continuous-batching"):
        args.continuous_batching = True
    if not_provided("--batch-sizes"):
        args.batch_sizes = "1,2,4,8,16,24"
    if not_provided("--max-batch-size"):
        args.max_batch_size = 24
    if not_provided("--max-pending-requests"):
        args.max_pending_requests = 256
    if not_provided("--kv-cache-pages"):
        args.kv_cache_pages = 320
    if not_provided("--prefill-chunk-size"):
        args.prefill_chunk_size = 192
    if not_provided("--warmup"):
        args.warmup = 4
    if not_provided("--iterations"):
        args.iterations = 30
    if not_provided("--max-new-tokens"):
        args.max_new_tokens = 128
    if args.benchmark_preset == "serving_high_qps":
        if not_provided("--batch-sizes"):
            args.batch_sizes = "1,2,4,8,16,24,32"
        if not_provided("--max-batch-size"):
            args.max_batch_size = 32


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    cli_flags = {
        token.split("=", 1)[0]
        for token in (sys.argv[1:] if argv is None else argv)
        if token.startswith("--")
    }
    apply_benchmark_preset(args, cli_flags)
    try:
        batch_sizes = parse_positive_int_list(args.batch_sizes)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        attention_backends = parse_backend_list(args.attention_backends)
    except ValueError as exc:
        parser.error(str(exc))
    if args.prompt_tokens is not None and args.prompt_tokens < 1:
        parser.error("--prompt-tokens must be positive")
    if args.max_new_tokens < 1 or args.warmup < 0 or args.iterations < 1:
        parser.error(
            "--max-new-tokens and --iterations must be positive; --warmup must be non-negative"
        )
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and non-negative")
    if not 0 < args.top_p <= 1 or (args.top_k is not None and args.top_k < 1):
        parser.error("--top-p must be in (0, 1] and --top-k must be positive")
    if not math.isfinite(args.request_interval_ms) or args.request_interval_ms < 0:
        parser.error("--request-interval-ms must be finite and non-negative")
    if args.requests_per_iteration is not None and (
        args.requests_per_iteration < 1 or not args.request_interval_ms
    ):
        parser.error("--requests-per-iteration must be positive and requires a positive --request-interval-ms")
    if (args.request_interval_ms or args.prefix_cache != "off" or args.kv_token_budget is not None
            or args.profile_kv_usage) and not args.continuous_batching:
        parser.error("arrival, prefix cache and paged capacity options require continuous batching")
    if args.prefix_cache_entries < 1:
        parser.error("--prefix-cache-entries must be positive")
    if (args.prefix_cache == "partial") != (args.prefix_prime_tokens is not None):
        parser.error("--prefix-prime-tokens and --prefix-cache partial must be used together")
    for name in (
        "max_batch_size",
        "max_pending_requests",
        "kv_page_size",
        "kv_cache_pages",
        "prefill_chunk_size",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.kv_token_budget is not None:
        if "--kv-cache-pages" in cli_flags or args.kv_token_budget < args.kv_page_size:
            parser.error("--kv-token-budget must fit a page and cannot be combined with --kv-cache-pages")
        args.kv_cache_pages = args.kv_token_budget // args.kv_page_size
    if args.short_prompt_tokens is not None:
        if not args.continuous_batching or args.short_prompt_tokens < 1:
            parser.error("--short-prompt-tokens must be positive and requires continuous batching")
        if (args.requests_per_iteration or min(batch_sizes)) < 2:
            parser.error("--short-prompt-tokens requires batch sizes of at least 2")
    if args.hybrid_batching and not args.continuous_batching:
        parser.error("--hybrid-batching requires continuous batching")
    if args.batch_token_budget is not None:
        minimum = max(args.max_batch_size, *batch_sizes) if args.continuous_batching else 1
        if args.batch_token_budget < minimum:
            parser.error(f"--batch-token-budget must be >= {minimum} for this sweep")
    device_type = autodetect_device_type() if args.device_type == "auto" else args.device_type
    _ddp, _ddp_rank, _ddp_local_rank, ddp_world_size, device = compute_init(
        device_type, seed=args.seed
    )
    if ddp_world_size != 1:
        parser.error("runtime_bench is single-process; launch it without torchrun")
    model, tokenizer, meta = load_model(
        args.source,
        device,
        phase="eval",
        model_tag=args.model_tag,
        step=args.step,
        optimize_for_inference=True,
    )
    resolved_checkpoint = resolved_checkpoint_from_meta(meta)
    prompt_tokens = build_prompt_tokens(tokenizer, args.prompt, args.prompt_tokens)
    if len(prompt_tokens) + args.max_new_tokens > model.config.sequence_len:
        parser.error(f"prompt plus generation exceeds the checkpoint context ({model.config.sequence_len} tokens)")
    if args.prefix_prime_tokens is not None and not 0 < args.prefix_prime_tokens < (
        args.short_prompt_tokens or len(prompt_tokens)
    ):
        parser.error("--prefix-prime-tokens must be positive and shorter than all prompts")
    if args.short_prompt_tokens is not None and args.short_prompt_tokens >= len(prompt_tokens):
        parser.error("--short-prompt-tokens must be less than the full prompt length")

    sweep = []
    active_engine = None
    try:
        available_backends = set(available_attention_backends())
        for backend in attention_backends:
            unavailable = None
            if backend == "triton":
                unavailable = "no Triton attention kernel is shipped"
            elif backend == "flashinfer":
                unavailable = "no FlashInfer attention adapter is shipped"
            elif backend == "fa2":
                unavailable = fa2_kvcache_ineligibility(
                    device=device, dtype=model.compute_dtype,
                    head_dim=model.config.n_embd // model.config.n_head,
                    page_size=args.kv_page_size if args.continuous_batching else None,
                    global_tokens=getattr(model.config, "global_attention_tokens", 0),
                )
            elif backend != "auto" and backend not in available_backends:
                unavailable = f"backend is not available; available={sorted(available_backends)}"
            elif backend == "fa3" and (
                getattr(model.config, "global_attention_tokens", 0)
                or not can_use_fa3_for(
                    device=device, dtype=model.compute_dtype,
                    head_dim=model.config.n_embd // model.config.n_head,
                )
                or (args.continuous_batching and args.kv_page_size % 256)
            ):
                unavailable = "the device, dtype, attention mask or KV page size is ineligible for FA3"
            if unavailable:
                print0(f"Attention backend {backend}: unavailable ({unavailable})")
                sweep.extend(
                    dict(attention_backend=backend, status="unavailable", reason=unavailable, batch_size=size)
                    for size in batch_sizes
                )
                continue
            with attention_backend(backend):
                for batch_size in batch_sizes:
                    active_engine = make_engine(model, tokenizer, args, batch_size)
                    print0(
                        f"Benchmark backend={backend} batch={batch_size} | continuous={args.continuous_batching} "
                        f"| kv=compute | prompt_tokens={len(prompt_tokens)}"
                    )
                    routes = set()
                    row = benchmark_variant(
                        active_engine,
                        prompt_tokens,
                        batch_size=batch_size,
                        args=args,
                        device=device,
                        routes=routes,
                    )
                    row["attention_backend"] = backend
                    row["attention_routes"] = sorted(routes)
                    used_sdpa = any(route.endswith("_sdpa") for route in routes)
                    row["attention_sdpa_fallback"] = backend == "auto" and used_sdpa
                    row["attention_kernel_observed"] = bool(routes)
                    row["status"] = "measured"
                    if not routes:
                        row["route_note"] = "no attention calls were observed during timed requests"
                    row["kv_cache_dtype"] = "compute"
                    row["continuous_batching"] = args.continuous_batching
                    if args.continuous_batching:
                        row["kv_capacity_tokens"] = args.kv_page_size * args.kv_cache_pages
                    if args.profile_kv_usage:
                        row["kv_peak_page_utilization"] = (
                            row["runtime_stats"]["kv_peak_allocated_pages"] / args.kv_cache_pages
                        )
                    sweep.append(row)
                    print0(
                        f"  {row['tok_per_sec']:.2f} generated tok/s | "
                        f"batch_p50={row['batch_latency_p50_sec']:.4f}s | "
                        f"batch_p95={row['batch_latency_p95_sec']:.4f}s"
                    )
                    close_runtime_engine(active_engine)
                    active_engine = None
    finally:
        if active_engine is not None:
            close_runtime_engine(active_engine)
        compute_cleanup()

    payload = {
        "schema": SCHEMA,
        "report_kind": "inference_sweep",
        "resolved_checkpoint": resolved_checkpoint,
        "model_config": meta.get("model_config"),
        "device_type": device_type,
        "runtime": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device_type == "cuda" else None,
            "gpu_capability": torch.cuda.get_device_capability(device) if device_type == "cuda" else None,
            "compute_dtype": str(model.compute_dtype),
            "flash_attn": package_version("flash-attn"),
            "fa2_kvcache_auto_opt_in": os.environ.get("NANOCHAT_ENABLE_FA2_KVCACHE") == "1",
            "batched_greedy_opt_in": os.environ.get("NANOCHAT_ENABLE_BATCHED_GREEDY") == "1",
        },
        "config": vars(args),
        "sweep": sweep,
    }
    if args.output:
        output_path = args.output
        if output_path == "auto":
            output_path = os.path.join(
                get_base_dir(),
                "benchmarks",
                checkpoint_report_filename("runtime_bench", resolved_checkpoint),
            )
        atomic_write_json(output_path, payload, pretty=args.pretty, overwrite=args.overwrite)
        print0(f"Runtime benchmark written to: {output_path}")
    return 0


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
