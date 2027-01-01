"""
Inference benchmark: measure latency, throughput, memory and bandwidth
utilization of a trained checkpoint, sweeping over the decode batch size.

This is an "eval" in its own right: intelligence metrics (CORE etc.) say
nothing about what a model costs to run. Architecture choices (GQA, sliding
windows, ...) show up here, so improvements can be judged on both axes.

Background: inference has two very different regimes.
- Prefill processes the whole prompt in parallel: big matmuls, compute-bound.
- Decode generates one token at a time: every step re-reads all weights and
  the KV cache to do a tiny amount of math, so it is memory-bandwidth-bound
  and batching is nearly free until compute saturates.
Sweeping the batch size traces out the latency <-> throughput tradeoff curve
between these regimes. MBU (model bandwidth utilization) is the decode
counterpart of training MFU: achieved bytes/sec over the peak bandwidth of
the GPU. It measures how far the implementation is from the physical ceiling.

Output: a human-readable card and table, and then the very last line of stdout
is a single compact JSON document with all of the same data, so that scripts
can consume the benchmark without parsing the pretty formatting:

    result = json.loads(subprocess.run([...], capture_output=True, text=True).stdout.splitlines()[-1])

Examples:

    # benchmark a base model checkpoint on one GPU
    python -m eval.infer_bench -i base -g d12

    # benchmark the SFT model, custom sweep
    python -m eval.infer_bench -i sft --batch-sizes 1,4,16,64 --decode-tokens 512

    # machine-readable: grab the last line
    python -m eval.infer_bench -i base -g d12 | tail -1 | jq .sweep
"""

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import platform
import json
import math
import subprocess
import time
from uuid import uuid4
import torch

from nanochat.attention_report import package_version
from nanochat.common import compute_init, compute_cleanup, autodetect_device_type
from nanochat.hardware_metrics import nominal_peaks, modeled_utilization_percent
from nanochat.inference import add_inference_weight_arguments, load_inference_model, qsa_inference_overrides
from nanochat.engine import Engine
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.fp8 import Float8Linear
from nanochat.gpt import Linear
from eval.infer_regression import compare_reports, distribution, markdown_report, workload_samples

# -----------------------------------------------------------------------------
# Measurement
# (the architecture-side cost accounting - FLOPs, KV cache bytes - lives on the
# GPT model itself: estimate_decode_flops, estimate_prefill_flops, kv_bytes_per_token, kv_read_bytes)

def weight_bytes(model):
    """Bytes of parameters as stored (each decode step reads all of them)."""
    return sum(p.numel() * p.element_size() for p in model.parameters())


def kv_row_upper_bound(total_vram, weight_size, kv_store, context_limit):
    """Pure recurrence has no per-token KV from which to infer a row limit."""
    if kv_store == 0:
        return None
    return max(0, (total_vram - weight_size) // (kv_store * context_limit))


def estimate_temporary_weight_bytes(model):
    """Model-based traffic estimate; these are not hardware counters."""
    compute_dtype = getattr(model, "compute_dtype", None)
    cast_read = cast_temporary = quantized_weight = 0
    for layer in model.modules():
        if isinstance(layer, Float8Linear):
            quantized_weight += layer.weight.numel()  # one byte per FP8 weight
        elif isinstance(layer, Linear) and compute_dtype is not None and layer.weight.dtype != compute_dtype:
            cast_read += layer.weight.numel() * layer.weight.element_size()
            cast_temporary += layer.weight.numel() * compute_dtype.itemsize
    return {
        "weight_cast_source_read_bytes_per_forward": cast_read,
        "weight_cast_temporary_bytes_per_forward": cast_temporary,
        "fp8_quantized_weight_bytes_per_forward": quantized_weight,
    }

def percentile(values, fraction):
    """Linearly interpolated percentile, or None when no decode step exists."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def compare_sweeps(previous, current):
    """Pair matching workloads; allow the model, dtype, backend and GPU to vary."""
    for key in ("timing_version", "prompt_sha256", "temperature", "decode_tokens", "seed"):
        if key not in previous or previous[key] != current[key]:
            raise ValueError(f"Incompatible benchmark field: {key}")
    before = {(r["mode"], r["batch_size"]): r for r in previous["sweep"]}
    if len(before) != len(previous["sweep"]):
        raise ValueError("Duplicate baseline workloads")
    changes = []
    for row in current["sweep"]:
        key = row["mode"], row["batch_size"]
        if key not in before:
            raise ValueError(f"Missing baseline for {key}")
        old = before[key]
        metrics = ("ttft_sec", "decode_step_p50_sec", "request_tpot_p50_sec",
                   "request_tpot_p95_sec", "valid_output_tok_per_sec", "peak_vram_allocated_bytes")
        delta = {k: 100 * (row[k] / old[k] - 1) if old[k] and row[k] is not None else None
                 for k in metrics}
        changes.append({"mode": key[0], "batch_size": key[1], "change_percent": delta})
    return changes


def _count_step(step, counts, rows, elapsed):
    for row, active in enumerate(step.active_mask):
        if not active:
            continue
        item = rows[row]
        if item["first_token_sec"] is None:
            item["first_token_sec"] = elapsed
        item["completion_sec"] = elapsed
        reason = step.finish_reason[row]
        item["finish_reason"] = reason
        for key in ("valid_output_tokens",
                    "sampled_tokens" if step.token_masks[row] == 1 else "forced_tokens",
                    "terminal_tokens" if reason in ("eos", "bos") else "visible_output_tokens"):
            counts[key] += 1
            item[key] += 1


def latency_summary(requests):
    """Pool steps per batch iteration and TPOT once per eligible sequence."""
    steps = [t for batch in requests for t in batch["step_times"]]
    rows = [row for batch in requests for row in batch["rows"]]
    tpots = [row["tpot_sec"] for row in rows if row["tpot_sec"] is not None]
    intervals = [dt for batch in requests for dt in batch["emission_intervals_sec"]]
    return {
        "decode_step_p50_sec": percentile(steps, 0.50),
        "decode_step_p95_sec": percentile(steps, 0.95),
        "decode_step_p99_sec": percentile(steps, 0.99),
        "request_tpot_p50_sec": percentile(tpots, 0.50),
        "request_tpot_p95_sec": percentile(tpots, 0.95),
        "request_tpot_p99_sec": percentile(tpots, 0.99),
        "decode_step_count": len(steps),
        "request_count": len(rows),
        "request_tpot_count": len(tpots),
        "frame_itl_p50_sec": percentile(intervals, 0.50),
        "frame_itl_p95_sec": percentile(intervals, 0.95),
        "completion_p50_sec": percentile([r["completion_sec"] for r in rows], 0.50),
        "completion_p95_sec": percentile([r["completion_sec"] for r in rows], 0.95),
        "completion_p99_sec": percentile([r["completion_sec"] for r in rows], 0.99),
    }


def bench_generate(engine, prompt_tokens, batch_size, decode_tokens, temperature,
                   *, mode="natural", diagnostic=False, cache_scope=None, prefix_length=None):
    """Measure one full request, including the first token and early exits."""
    if decode_tokens < 1:
        raise ValueError("decode_tokens must be positive for an inference benchmark")
    if mode not in ("natural", "fixed"):
        raise ValueError("mode must be natural or fixed")
    device = engine.model.get_device()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    phase_times = {}

    def observe_phase(name, run):
        nonlocal decode_start
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = run()
        torch.cuda.synchronize(device)
        end = time.perf_counter()
        phase_times[name] = end - start
        if name == "cache_replication":
            # Replication precedes the first decode forward, after TTFT.
            decode_start = end
        return result

    generator = engine.generate_steps(
        prompt_tokens, num_samples=batch_size, max_tokens=decode_tokens,
        temperature=temperature, stop_on_terminal=(mode == "natural"),
        enable_tools=(mode == "natural"),
        **({"phase_observer": observe_phase} if diagnostic else {}),
        **({"cache_scope": cache_scope, "prefix_length": prefix_length} if cache_scope is not None else {}),
    )
    counts = dict(valid_output_tokens=0, visible_output_tokens=0,
                  terminal_tokens=0, sampled_tokens=0, forced_tokens=0)
    rows = [dict(counts, request_id=i, first_token_sec=None, completion_sec=None,
                 finish_reason=None) for i in range(batch_size)]
    # The first next() includes prefill and first sampling.
    t_start = time.perf_counter()
    first_step = next(generator)
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t_start
    _count_step(first_step, counts, rows, ttft)

    # Time each later frame; completed rows are excluded from the useful token count.
    step_times = []
    intervals = []
    previous = ttft
    decode_valid_tokens = 0
    frames = 1
    while True:
        decode_start = time.perf_counter()
        try:
            step = next(generator)
        except StopIteration:
            break
        torch.cuda.synchronize(device)
        end = time.perf_counter()
        step_times.append(end - decode_start)
        elapsed = end - t_start
        intervals.append(elapsed - previous)
        previous = elapsed
        decode_valid_tokens += sum(step.active_mask)
        frames += 1
        _count_step(step, counts, rows, elapsed)

    torch.cuda.synchronize(device)
    request_time = time.perf_counter() - t_start
    if diagnostic:
        return {"phase_sec": phase_times, "decode_step_excluding_replication_sec": step_times}
    for row in rows:
        interval_count = row["valid_output_tokens"] - 1
        duration = row["completion_sec"] - row["first_token_sec"]
        row["decode_time_sec"] = duration
        row["tpot_sec"] = duration / interval_count if interval_count > 0 else None
    return dict(
        mode=mode, ttft=ttft, request_time=request_time,
        rows=rows, emission_intervals_sec=intervals,
        step_times=step_times, frames=frames,
        decode_valid_tokens=decode_valid_tokens,
        finish_reasons=[row["finish_reason"] for row in rows], **counts,
        peak_vram_allocated=torch.cuda.max_memory_allocated(device),
        peak_vram_reserved=torch.cuda.max_memory_reserved(device),
        peak_vram_scope="cuda_process_allocator_for_request_batch",
    )


def bench_prefill_forward(engine, prompt_tokens):
    """Time the actual Engine prefill model.forward with CUDA events."""
    device = engine.model.get_device()
    recorded = []

    def observe(run_forward):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        logits = run_forward()
        end.record()
        recorded.append((start, end))
        return logits

    generator = engine.generate_steps(
        prompt_tokens, num_samples=1, max_tokens=1, temperature=0.0,
        prefill_observer=observe,
    )
    next(generator)
    generator.close()
    torch.cuda.synchronize(device)
    if len(recorded) != 1:
        raise RuntimeError("Engine must execute exactly one measured prefill forward")
    return recorded[0][0].elapsed_time(recorded[0][1]) / 1000

def build_prompt(tokenizer, num_tokens):
    """A natural-language prompt of exactly num_tokens tokens (random ids would
    do for speed, but a real prompt keeps argmax decoding from degenerating)."""
    if type(num_tokens) is not int or num_tokens < 1:
        raise ValueError("prompt length must be a positive integer")
    paragraph = ("The history of science is the study of the development of science, "
                 "including both the natural and social sciences. Science is a body of "
                 "empirical, theoretical, and practical knowledge about the natural world. ")
    repetitions = max(1, num_tokens // 10)
    while True:
        tokens = tokenizer.encode(paragraph * repetitions, prepend=tokenizer.get_bos_token_id())
        if len(tokens) >= num_tokens:
            return tokens[:num_tokens]
        # Token counts depend on the tokenizer; grow using the observed result
        # rather than assuming a minimum number of tokens per paragraph.
        repetitions *= 2

# -----------------------------------------------------------------------------

def bench_prefix_cache(engine, prompt, decode_tokens, capacity, trials, warmup):
    """A/B latency with the same model and interleaved identical request shapes."""
    cached = Engine(engine.model, engine.tokenizer, engine.context_policy,
                    prefix_cache_bytes=capacity, qsa_paged_cache=engine.qsa_paged_cache)
    cache = cached.prefix_cache
    def variant(token):
        return (token + 1) % engine.model.config.vocab_size

    short = max(1, (len(prompt) - 1) // 2)
    cases = {
        "identical": (prompt, len(prompt) - 1),
        "shared_long": (prompt[:-1] + [variant(prompt[-1])], len(prompt) - 1),
        "shared_short": (prompt[:short] + [variant(prompt[short]), *prompt[short + 1:]], short),
        "unrelated": ([variant(prompt[0]), *prompt[1:]], len(prompt) - 1),
    }
    generation = dict(max_tokens=decode_tokens, temperature=0., stop_on_terminal=False, enable_tools=False)

    def measure(target, tokens, **kwargs):
        return bench_generate(target, tokens, 1, decode_tokens, 0., mode="fixed", **kwargs)

    results = {}
    for name, (tokens, prefix_length) in cases.items():
        scope = dict(cache_scope="infer-bench", prefix_length=prefix_length)
        pairs = []
        for trial in range(-warmup, trials):
            cache.clear()
            measure(cached, prompt, **scope)
            if trial % 2:
                on = measure(cached, tokens, **scope)
                off = measure(engine, tokens)
            else:
                off = measure(engine, tokens)
                on = measure(cached, tokens, **scope)
            if trial >= 0:
                pairs.append({"off": off, "on": on})
        cache.clear()
        measure(cached, prompt, **scope)
        before = cache.stats()
        diagnostic = measure(cached, tokens, diagnostic=True, **scope)
        after = cache.stats()
        matched_output = (cached.generate_batch(tokens, **generation, **scope)
                          == engine.generate_batch(tokens, **generation))
        if not matched_output:
            raise RuntimeError(f"Greedy output differs with prefix cache in {name}")
        results[name] = {
            "prefix_length": prefix_length,
            "probe_hit": after["hits"] > before["hits"],
            "reused_tokens": after["reused_tokens"] - before["reused_tokens"],
            "greedy_output_matches": matched_output,
            "net_ttft_saved_sec": distribution([p["off"]["ttft"] - p["on"]["ttft"] for p in pairs]),
            "net_request_saved_sec": distribution([p["off"]["request_time"] - p["on"]["request_time"]
                                                   for p in pairs]),
            "phase_diagnostic": diagnostic,
            "uncached_phase_diagnostic": measure(engine, tokens, diagnostic=True),
            "pairs": pairs,
        }
    stats = cache.stats()
    cache.clear()
    return {"workloads": results, "cache": stats,
            "note": "Paired off minus on includes copy overhead. Phase diagnostics are timed separately."}


def main():
    parser = argparse.ArgumentParser(description="Inference benchmark")
    parser.add_argument("--output", type=Path, help="Save a new JSON report")
    parser.add_argument("--compare-with", type=Path, help="Compare with a matching JSON report")
    parser.add_argument("--comparison-markdown", type=Path, help="Save the comparison table as Markdown")
    parser.add_argument("--max-regression-percent", type=float, default=5.)
    parser.add_argument("--max-memory-growth-percent", type=float, default=5.)
    parser.add_argument("--min-throughput", type=float, default=0., help="Minimum aggregate output tokens/s")
    parser.add_argument("--min-improvement-percent", type=float, default=0., help="Optional improvement target")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup passes per workload")
    parser.add_argument("--prefix-bench-mib", type=int, default=0, help="Run a paired prefix cache experiment")
    parser.add_argument("--scheduler-bench", action="store_true", help="Run continuous batching policy comparisons")
    parser.add_argument("--diagnostic-trace", action="store_true",
                        help="After the timed sweep, run one instrumented trace per configuration")
    add_attention_backend_argument(parser)
    add_inference_weight_arguments(parser)
    parser.add_argument("-i", "--source", type=str, default="base", help="Checkpoint source: base|mid|sft")
    parser.add_argument("-g", "--model-tag", type=str, default=None, help="Model tag to load")
    parser.add_argument("-s", "--step", type=int, default=None, help="Step to load (default = last)")
    parser.add_argument("--prompt-tokens", type=int, default=2048, help="Prompt length for prefill")
    parser.add_argument("--decode-tokens", type=int, default=256, help="Tokens to generate per row")
    parser.add_argument("--batch-sizes", type=str, default="1,8,32,128", help="Comma-separated decode batch sizes")
    parser.add_argument("--mode", choices=("natural", "fixed", "both"), default="both",
                        help="Natural completion, synthetic fixed-step decode, or both")
    parser.add_argument("--trials", type=int, default=3,
                        help="Complete warmed requests per configuration (default: 3)")
    parser.add_argument("-t", "--temperature", type=float, default=0.0)
    args = parser.parse_args()
    thresholds = dict(regression_percent=args.max_regression_percent,
                      memory_percent=args.max_memory_growth_percent, min_throughput=args.min_throughput,
                      min_improvement_percent=args.min_improvement_percent)
    if any(not math.isfinite(value) or value < 0 for value in thresholds.values()):
        parser.error("regression thresholds must be finite and non-negative")
    if args.comparison_markdown and (not args.compare_with or args.comparison_markdown.exists()
                                     or args.comparison_markdown.resolve() == (args.output and args.output.resolve())):
        parser.error("comparison-markdown requires a baseline and a separate new file")
    if args.warmup < 1 or (args.output and args.output.exists()):
        parser.error("warmup must be positive and output must be a new file")
    if args.prefix_bench_mib < 0 or (args.prefix_bench_mib and args.prompt_tokens < 2):
        parser.error("prefix benchmark requires nonnegative capacity and at least two prompt tokens")
    baseline = json.loads(args.compare_with.read_text(encoding="utf-8")) if args.compare_with else None
    if (args.prompt_tokens < 1 or args.decode_tokens < 1 or args.trials < 2
            or not math.isfinite(args.temperature) or args.temperature < 0):
        parser.error("prompt/decode tokens must be positive, trials >= 2, and temperature finite and non-negative")
    try:
        batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    except ValueError:
        parser.error("batch-sizes must be a comma-separated list of positive integers")
    if len(set(batch_sizes)) != len(batch_sizes):
        parser.error("batch sizes must be unique")
    if not batch_sizes or any(batch_size < 1 for batch_size in batch_sizes):
        parser.error("batch-sizes must be a comma-separated list of positive integers")

    device_type = autodetect_device_type()
    assert device_type == "cuda", "infer_bench currently assumes a CUDA GPU (for timing and VRAM measurement)"
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    assert ddp_world_size == 1, "infer_bench is a single GPU benchmark, run without torchrun"

    runtime_options = {"qsa_overrides": qsa_inference_overrides(args) or {},
                       "resident_weights": args.resident_weights}
    model, tokenizer, meta = load_inference_model(
        args.source, device, resident_weights=args.resident_weights, model_tag=args.model_tag, step=args.step,
        diagnostic_checkpoint=args.diagnostic_checkpoint, checkpoint_id=args.checkpoint_id,
        inference_context_len=args.inference_context_len, inference_dtype=args.inference_dtype,
        context_validation_report=args.context_validation_report,
        attention_backend=args.attention_backend,
        qsa_overrides=runtime_options["qsa_overrides"] or None,
    )
    config = model.config
    engine = Engine(model, tokenizer)
    runtime_options["qsa_paged_cache"] = engine.qsa_paged_cache

    # Respect the checkpoint's selected runtime context policy.
    context_limit = engine.context_policy.runtime_max_len
    max_prompt = context_limit - args.decode_tokens
    if max_prompt < 1:
        parser.error(f"decode-tokens must leave room for a prompt within context limit {context_limit}")
    prompt_len = min(args.prompt_tokens, max_prompt)
    if prompt_len < args.prompt_tokens:
        print(f"note: clamping prompt to {prompt_len} tokens so prompt+decode fits context limit {context_limit}")
    prompt_tokens = build_prompt(tokenizer, prompt_len)

    # ------------------------------------------------------------------------
    # Static card: inference cost implied by the architecture, before measuring
    device_name = torch.cuda.get_device_name(device)
    peaks = nominal_peaks(device_name, model.compute_dtype)
    peak_bw = peaks["peak_bandwidth_bytes_per_sec"]
    peak_flops = peaks["peak_flops_per_sec"]
    total_vram = torch.cuda.get_device_properties(device).total_memory
    w_bytes = weight_bytes(model)
    temporary_weight_bytes = estimate_temporary_weight_bytes(model)
    num_params = sum(p.numel() for p in model.parameters())
    kv_store = model.kv_bytes_per_token()
    context_mid = prompt_len + args.decode_tokens // 2 # representative decode context
    kv_read = model.kv_read_bytes(context_mid)
    # tokens/sec ceiling at batch 1: every step must at least re-read weights + KV
    ceiling_bs1 = peak_bw / (w_bytes + kv_read) if peak_bw is not None else None
    # how many rows of full-context KV fit next to the weights
    max_rows = kv_row_upper_bound(total_vram, w_bytes, kv_store, context_limit)

    print("=" * 100)
    print(f"Model: {args.source} {meta.get('model_tag', '')} (step {meta['step']}) | "
          f"depth {config.n_layer}, dim {config.n_embd}, heads {config.n_head}, kv heads {config.n_kv_head} (GQA)")
    bandwidth_text = "n/a" if peak_bw is None else f"{peak_bw/1e12:.2f} TB/s"
    compute_text = "n/a" if peak_flops is None else f"{peak_flops/1e12:.0f} TFLOPS"
    print(f"GPU: {device_name} | nominal bandwidth {bandwidth_text} | nominal {model.compute_dtype} compute {compute_text} | VRAM {total_vram/2**30:.0f} GiB")
    print("-" * 100)
    dtype_counts = {}
    for p in model.parameters():
        dtype_name = str(p.dtype).replace("torch.", "")
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + p.numel()
    param_dtypes = ", ".join(f"{n:,} {dtype_name}" for dtype_name, n in sorted(dtype_counts.items()))
    print(f"Parameters: {num_params:,} ({param_dtypes}) | weight bytes as stored: {w_bytes/2**20:.0f} MiB")
    print(f"KV cache: {kv_store:,} bytes/token stored | {kv_read:,} bytes read/step at context {context_mid} "
          f"(window pattern {config.window_pattern})")
    ceiling_text = "n/a" if ceiling_bs1 is None else f"{ceiling_bs1:,.0f} tok/s"
    row_text = ("n/a (no per-token KV)" if max_rows is None else
                f"~{max_rows:,} full-context rows (excludes runtime overhead)")
    print(f"Theoretical decode ceiling at batch 1: {ceiling_text} | KV-only upper bound {row_text}")
    print("=" * 100)

    # Everything printed above also goes into the final JSON line for scripts
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    payload = {
        "benchmark_id": uuid4().hex,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "runtime_options": runtime_options,
        "source": args.source,
        "checkpoint_id": meta.get("checkpoint_id"),
        "model_tag": args.model_tag,
        "prompt_sha256": hashlib.sha256(json.dumps(prompt_tokens).encode()).hexdigest(),
        "seed": 42, "warmup": args.warmup, "runtime_context_len": context_limit,
        "step": meta["step"],
        "model_config": meta["model_config"],
        "gpu": device_name,
        "device": str(device),
        "compute_dtype": str(getattr(model, "compute_dtype", model.cos.dtype)),
        "kv_dtype": str(model.cos.dtype),
        "attention_backend": model.attention_backend,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "flash_attn": package_version("flash-attn"),
            "kernels": package_version("kernels"),
        },
        "cuda_capability": list(torch.cuda.get_device_capability(device)),
        "compiled": hasattr(model, "_orig_mod"),
        # None (not Infinity) for unknown GPUs, so the last line stays valid JSON
        "peak_bandwidth_bytes_per_sec": peak_bw,
        "hardware_peaks": peaks,
        "total_vram_bytes": total_vram,
        "num_params": num_params,
        "param_dtypes": dtype_counts,
        "inference_weights": meta["inference_weights"],
        "weight_bytes": w_bytes,
        "temporary_weight_estimate": temporary_weight_bytes,
        "kv_bytes_per_token": kv_store,
        "kv_read_bytes_per_step": kv_read,
        "context_mid": context_mid,
        "peak_flops_per_sec": peak_flops,
        "decode_flops_per_token": model.estimate_decode_flops(context_mid),
        "ceiling_bs1_tok_per_sec": round(ceiling_bs1, 1) if ceiling_bs1 is not None else None,
        "max_full_context_rows": max_rows,
        "prompt_tokens": prompt_len,
        "decode_tokens": args.decode_tokens,
        "temperature": args.temperature,
        "mode": args.mode,
        "trials": args.trials,
        "measurement_note": (
            "Bandwidth traffic and utilization are model estimates, not hardware counters. "
            "KV estimates exclude recurrent and QSA block state. The KV-only row limit is null without token KV."
        ),
        "timing_version": 2,
        "timing_note": (
            "Synchronized Engine wall times. Decode steps include any first-step cache replication. "
            "Each row shares the batch prompt. TPOT uses (last - first emission) / (active outputs - 1), "
            "including terminal and forced outputs. Single-output rows have null TPOT. "
            "Frame ITL counts each gap between batch emissions once, including host bookkeeping. "
            "Row times are relative to trial start. Fixed mode is synthetic."
        ),
        "sweep": [],
    }

    # ------------------------------------------------------------------------
    # The one genuinely cold request is measured before any benchmark warmup.
    # Later per-configuration first runs are already globally warmed.
    modes = ("natural", "fixed") if args.mode == "both" else (args.mode,)
    cold = bench_generate(engine, prompt_tokens, batch_sizes[0], args.decode_tokens,
                          args.temperature, mode=modes[0])
    payload["cold_request"] = {
        "scope": "first request after checkpoint load",
        "mode": modes[0], "batch_size": batch_sizes[0],
        "ttft_sec": cold["ttft"], "request_sec": cold["request_time"],
        "rows": cold["rows"], "step_times_sec": cold["step_times"],
    }

    # ------------------------------------------------------------------------
    # Pure prefill: CUDA events bracket only the Engine's actual prompt forward.
    # TTFT is measured separately below, without an observer or its event overhead.
    for _ in range(args.warmup):
        bench_prefill_forward(engine, prompt_tokens)
    prefill_samples = [bench_prefill_forward(engine, prompt_tokens) for _ in range(args.trials)]
    prefill_time = percentile(prefill_samples, 0.5)
    prefill_flops = model.estimate_prefill_flops(prompt_len, logits_mode="last")
    prefill_mfu = modeled_utilization_percent(prefill_flops, prefill_time, peak_flops)
    prefill_tok_per_sec = prompt_len / prefill_time
    mfu_text = "n/a" if prefill_mfu is None else f"{prefill_mfu:.1f}%"
    print(f"Pure prefill forward GPU time (batch 1, {prompt_len} tokens): "
          f"{prefill_time*1e3:.2f} ms | {prefill_tok_per_sec:,.0f} tok/s | MFU {mfu_text}")
    payload["prefill"] = {
        "tok_per_sec": round(prefill_tok_per_sec, 1),
        "mfu_percent": round(prefill_mfu, 2) if prefill_mfu is not None else None,
        "gpu_forward_sec": round(prefill_time, 6),
        "gpu_forward_p95_sec": percentile(prefill_samples, .95),
        "gpu_forward_samples_sec": prefill_samples,
        "distribution": distribution(prefill_samples),
        "tokens_per_second_distribution": distribution([prompt_len / seconds for seconds in prefill_samples]),
        "estimated_flops": prefill_flops,
    }

    # ------------------------------------------------------------------------
    # Measured sweep over batch sizes. Decode reads all weights + KV every step:
    # MBU is the distance from the bandwidth roofline (binds at small batch),
    # MFU the distance from the compute roofline (binds at large batch).
    if "fixed" in modes:
        print("note: fixed mode ignores terminal tokens and tools; its throughput is synthetic, not user-visible output")
    header = (f"{'mode':>7} {'batch':>6} {'TTFT ms':>9} "
              "Step50 ms Step95 ms TPOT50 ms TPOT95 ms "
              f"{'full ms':>9} {'valid/s':>9} {'decode/s':>9} {'VRAM GiB':>9} {'frames':>6}")
    print(header)
    print("-" * len(header))
    for batch_size in batch_sizes:
        for mode in modes:
            # Warm up each mode independently before timing its full request.
            for _ in range(args.warmup):
                bench_generate(engine, prompt_tokens, batch_size, min(8, args.decode_tokens),
                               args.temperature, mode=mode)
            requests = [
                bench_generate(engine, prompt_tokens, batch_size, args.decode_tokens,
                               args.temperature, mode=mode)
                for _ in range(args.trials)
            ]
            result = requests[-1]
            latency = latency_summary(requests)
            p50 = latency["decode_step_p50_sec"]
            ttft_p50 = percentile([request["ttft"] for request in requests], 0.5)
            ttft_p95 = percentile([request["ttft"] for request in requests], 0.95)
            request_p50 = percentile([request["request_time"] for request in requests], 0.5)
            request_p95 = percentile([request["request_time"] for request in requests], 0.95)
            valid_tps = percentile([
                request["valid_output_tokens"] / request["request_time"] for request in requests
            ], 0.5)
            decode_rates = [
                request["decode_valid_tokens"] / sum(request["step_times"])
                for request in requests if request["step_times"]
            ]
            decode_tps = percentile(decode_rates, 0.5)
            bytes_per_step = (w_bytes + batch_size * kv_read
                              + temporary_weight_bytes["weight_cast_temporary_bytes_per_forward"]
                              + temporary_weight_bytes["fp8_quantized_weight_bytes_per_forward"])
            mbu = modeled_utilization_percent(bytes_per_step, p50, peak_bw) if p50 else None
            flops_per_step = batch_size * model.estimate_decode_flops(context_mid)
            mfu = modeled_utilization_percent(flops_per_step, p50, peak_flops) if p50 else None
            latency_text = " ".join(
                f"{value*1e3:9.2f}" if value is not None else f"{'n/a':>9}"
                for value in (p50, latency["decode_step_p95_sec"],
                              latency["request_tpot_p50_sec"], latency["request_tpot_p95_sec"])
            )
            decode_text = "n/a" if decode_tps is None else f"{decode_tps:,.0f}"
            peak_allocated = max(request["peak_vram_allocated"] for request in requests)
            peak_reserved = max(request["peak_vram_reserved"] for request in requests)
            vram_gib = peak_allocated / 2**30
            note = "" if result["frames"] == args.decode_tokens else " (early stop)"
            print(f"{mode:>7} {batch_size:>6} {ttft_p50*1e3:>9.1f} "
                  f"{latency_text} {request_p50*1e3:>9.1f} "
                  f"{valid_tps:>9,.0f} {decode_text:>9} {vram_gib:>9.2f} "
                  f"{result['frames']:>6}{note}")
            payload["sweep"].append({
                "mode": mode,
                "batch_size": batch_size,
                "ttft_sec": round(ttft_p50, 6),
                "ttft_p95_sec": round(ttft_p95, 6),
                "request_sec": round(request_p50, 6),
                "request_p95_sec": round(request_p95, 6),
                **latency,
                "valid_output_tokens": result["valid_output_tokens"],
                "visible_output_tokens": (result["visible_output_tokens"]
                                          if mode == "natural" else None),
                "terminal_tokens": result["terminal_tokens"],
                "sampled_tokens": result["sampled_tokens"],
                "forced_tokens": result["forced_tokens"],
                "finish_reasons": result["finish_reasons"],
                "valid_output_tok_per_sec": round(valid_tps, 1),
                "visible_output_tok_per_sec": (round(percentile([
                    request["visible_output_tokens"] / request["request_time"]
                    for request in requests
                ], 0.5), 1)
                    if mode == "natural" else None),
                "decode_valid_tok_per_sec": round(decode_tps, 1) if decode_tps is not None else None,
                "mbu_percent": round(mbu, 2) if mbu is not None else None,
                "mfu_percent": round(mfu, 4) if mfu is not None else None,
                "peak_vram_allocated_bytes": peak_allocated,
                "peak_vram_reserved_bytes": peak_reserved,
                "peak_vram_scope": "cuda_process_allocator_for_request_batch",
                "frames": result["frames"],
                "decode_steps": len(result["step_times"]),
                "estimated_read_bytes_per_decode_step": bytes_per_step,
                "raw_requests": requests,
                "synthetic": mode == "fixed",
            })
            payload["sweep"][-1]["distributions"] = {
                name: distribution(samples) for name, samples in workload_samples(payload["sweep"][-1]).items()
            }
            payload["sweep"][-1]["per_request_output_distribution"] = distribution([
                row["valid_output_tokens"] / row["completion_sec"]
                for request in requests for row in request["rows"]
            ])

    if args.diagnostic_trace:
        payload["diagnostic_traces"] = [
            {"batch_size": batch_size, "mode": mode,
             **bench_generate(engine, prompt_tokens, batch_size, args.decode_tokens,
                              args.temperature, mode=mode, diagnostic=True)}
            for batch_size in batch_sizes for mode in modes
        ]
    if args.prefix_bench_mib:
        if len(prompt_tokens) < 2:
            parser.error("prefix benchmark needs at least two prompt tokens after context clamping")
        payload["prefix_cache"] = bench_prefix_cache(engine, prompt_tokens, args.decode_tokens,
                                                    args.prefix_bench_mib << 20, args.trials, args.warmup)
    if args.scheduler_bench:
        if args.decode_tokens < 2:
            parser.error("scheduler benchmark needs at least two decode tokens")
        from eval.scheduler_bench import benchmark_scheduler
        payload["scheduler"] = benchmark_scheduler(engine, prompt_tokens, args.decode_tokens, args.trials, args.warmup)

    # The last line of stdout is the machine-readable version of the whole run
    print("-" * len(header))
    if baseline is not None:
        comparison = compare_reports(baseline, payload, **thresholds)
        payload["comparison"] = {
            "baseline": str(args.compare_with), **comparison,
            "workloads": compare_sweeps(baseline, payload) if not comparison["mismatches"] else [],
        }
        markdown = markdown_report(comparison)
        print(markdown)
        if args.comparison_markdown:
            args.comparison_markdown.parent.mkdir(parents=True, exist_ok=True)
            with args.comparison_markdown.open("x", encoding="utf-8") as stream:
                stream.write(markdown)
    encoded = json.dumps(payload, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    print(encoded)

    compute_cleanup()
    return 1 if payload.get("comparison", {}).get("status") == "FAIL" else 0

if __name__ == "__main__":
    raise SystemExit(main())
