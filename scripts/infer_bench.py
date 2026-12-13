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
    python -m scripts.infer_bench -i base -g d12

    # benchmark the SFT model, custom sweep
    python -m scripts.infer_bench -i sft --batch-sizes 1,4,16,64 --decode-tokens 512

    # machine-readable: grab the last line
    python -m scripts.infer_bench -i base -g d12 | tail -1 | jq .sweep
"""

import argparse
import json
import math
import time
import torch

from nanochat.common import compute_init, compute_cleanup, autodetect_device_type, get_peak_bandwidth, get_peak_flops
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine
from nanochat.flash_attention import add_attention_backend_argument

# -----------------------------------------------------------------------------
# Measurement
# (the architecture-side cost accounting - FLOPs, KV cache bytes - lives on the
# GPT model itself: estimate_decode_flops, estimate_prefill_flops, kv_bytes_per_token, kv_read_bytes)

def weight_bytes(model):
    """Bytes of parameters as stored (each decode step reads all of them)."""
    return sum(p.numel() * p.element_size() for p in model.parameters())

def percentile(values, fraction):
    """Linearly interpolated percentile, or None when no decode step exists."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _count_step(step, counts, finish_reasons):
    for row, active in enumerate(step.active_mask):
        if not active:
            continue
        counts["valid_output_tokens"] += 1
        counts["sampled_tokens" if step.token_masks[row] == 1 else "forced_tokens"] += 1
        reason = step.finish_reason[row]
        if reason in ("eos", "bos"):
            # The terminal token is a valid model output but not displayed text.
            counts["terminal_tokens"] += 1
        else:
            counts["visible_output_tokens"] += 1
        if reason is not None:
            finish_reasons[row] = reason


def bench_generate(engine, prompt_tokens, batch_size, decode_tokens, temperature,
                   *, mode="natural"):
    """Measure one full request, including the first token and early exits."""
    if decode_tokens < 1:
        raise ValueError("decode_tokens must be positive for an inference benchmark")
    if mode not in ("natural", "fixed"):
        raise ValueError("mode must be natural or fixed")
    device = engine.model.get_device()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    generator = engine.generate_steps(
        prompt_tokens, num_samples=batch_size, max_tokens=decode_tokens,
        temperature=temperature, stop_on_terminal=(mode == "natural"),
        enable_tools=(mode == "natural"),
    )
    counts = dict(valid_output_tokens=0, visible_output_tokens=0,
                  terminal_tokens=0, sampled_tokens=0, forced_tokens=0)
    finish_reasons = [None] * batch_size
    # The first next() includes prefill, any cache replication, and sampling.
    t_start = time.perf_counter()
    first_step = next(generator)
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t_start
    _count_step(first_step, counts, finish_reasons)

    # Time each later frame; completed rows are excluded from the useful token count.
    step_times = []
    decode_valid_tokens = 0
    frames = 1
    while True:
        t0 = time.perf_counter()
        try:
            step = next(generator)
        except StopIteration:
            break
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - t0)
        decode_valid_tokens += sum(step.active_mask)
        frames += 1
        _count_step(step, counts, finish_reasons)

    torch.cuda.synchronize(device)
    request_time = time.perf_counter() - t_start
    return dict(
        mode=mode, ttft=ttft, request_time=request_time,
        step_times=step_times, frames=frames,
        decode_valid_tokens=decode_valid_tokens,
        finish_reasons=finish_reasons, **counts,
        peak_vram_allocated=torch.cuda.max_memory_allocated(device),
        peak_vram_reserved=torch.cuda.max_memory_reserved(device),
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
    paragraph = ("The history of science is the study of the development of science, "
                 "including both the natural and social sciences. Science is a body of "
                 "empirical, theoretical, and practical knowledge about the natural world. ")
    text = paragraph * (num_tokens // 10) # more than enough tokens
    tokens = tokenizer.encode(text, prepend=tokenizer.get_bos_token_id())
    assert len(tokens) >= num_tokens, "prompt text too short, increase the repetition"
    return tokens[:num_tokens]

# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Inference benchmark")
    add_attention_backend_argument(parser)
    parser.add_argument("-i", "--source", type=str, default="base", help="Checkpoint source: base|mid|sft")
    parser.add_argument("-g", "--model-tag", type=str, default=None, help="Model tag to load")
    parser.add_argument("-s", "--step", type=int, default=None, help="Step to load (default = last)")
    parser.add_argument("--allow-unverified-tokenizer", action="store_true", help="Allow a legacy checkpoint with no verified tokenizer binding")
    parser.add_argument("--prompt-tokens", type=int, default=2048, help="Prompt length for prefill")
    parser.add_argument("--decode-tokens", type=int, default=256, help="Tokens to generate per row")
    parser.add_argument("--batch-sizes", type=str, default="1,8,32,128", help="Comma-separated decode batch sizes")
    parser.add_argument("--mode", choices=("natural", "fixed", "both"), default="both",
                        help="Natural completion, synthetic fixed-step decode, or both")
    parser.add_argument("-t", "--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if args.prompt_tokens < 1 or args.decode_tokens < 1 or args.temperature < 0:
        parser.error("prompt-tokens and decode-tokens must be positive; temperature must be non-negative")
    try:
        batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    except ValueError:
        parser.error("batch-sizes must be a comma-separated list of positive integers")
    if not batch_sizes or any(batch_size < 1 for batch_size in batch_sizes):
        parser.error("batch-sizes must be a comma-separated list of positive integers")

    device_type = autodetect_device_type()
    assert device_type == "cuda", "infer_bench currently assumes a CUDA GPU (for timing and VRAM measurement)"
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    assert ddp_world_size == 1, "infer_bench is a single GPU benchmark, run without torchrun"

    model, tokenizer, meta = load_model(
        args.source, device, phase="eval", model_tag=args.model_tag, step=args.step,
        attention_backend=args.attention_backend,
        allow_unverified_tokenizer=args.allow_unverified_tokenizer,
    )
    config = model.config
    engine = Engine(model, tokenizer)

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
    peak_bw = get_peak_bandwidth(device_name)
    peak_flops = get_peak_flops(device_name)
    total_vram = torch.cuda.get_device_properties(device).total_memory
    w_bytes = weight_bytes(model)
    num_params = sum(p.numel() for p in model.parameters())
    kv_store = model.kv_bytes_per_token()
    context_mid = prompt_len + args.decode_tokens // 2 # representative decode context
    kv_read = model.kv_read_bytes(context_mid)
    # tokens/sec ceiling at batch 1: every step must at least re-read weights + KV
    ceiling_bs1 = peak_bw / (w_bytes + kv_read)
    # how many rows of full-context KV fit next to the weights
    max_rows = int((total_vram - w_bytes) / (kv_store * config.sequence_len))

    print("=" * 100)
    print(f"Model: {args.source} {meta.get('model_tag', '')} (step {meta['step']}) | "
          f"depth {config.n_layer}, dim {config.n_embd}, heads {config.n_head}, kv heads {config.n_kv_head} (GQA)")
    print(f"GPU: {device_name} | peak bandwidth {peak_bw/1e12:.2f} TB/s | peak compute {peak_flops/1e12:.0f} TFLOPS | VRAM {total_vram/2**30:.0f} GiB")
    print("-" * 100)
    dtype_counts = {}
    for p in model.parameters():
        dtype_name = str(p.dtype).replace("torch.", "")
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + p.numel()
    param_dtypes = ", ".join(f"{n:,} {dtype_name}" for dtype_name, n in sorted(dtype_counts.items()))
    print(f"Parameters: {num_params:,} ({param_dtypes}) | weight bytes as stored: {w_bytes/2**20:.0f} MiB")
    print(f"KV cache: {kv_store:,} bytes/token stored | {kv_read:,} bytes read/step at context {context_mid} "
          f"(window pattern {config.window_pattern})")
    print(f"Theoretical decode ceiling at batch 1: {ceiling_bs1:,.0f} tok/s | "
          f"KV-only upper bound ~{max_rows:,} full-context rows (excludes runtime overhead)")
    print("=" * 100)

    # Everything printed above also goes into the final JSON line for scripts
    payload = {
        "source": args.source,
        "step": meta["step"],
        "model_config": meta["model_config"],
        "gpu": device_name,
        # None (not Infinity) for unknown GPUs, so the last line stays valid JSON
        "peak_bandwidth_bytes_per_sec": peak_bw if peak_bw != float("inf") else None,
        "total_vram_bytes": total_vram,
        "num_params": num_params,
        "param_dtypes": dtype_counts,
        "weight_bytes": w_bytes,
        "kv_bytes_per_token": kv_store,
        "kv_read_bytes_per_step": kv_read,
        "context_mid": context_mid,
        "peak_flops_per_sec": peak_flops if peak_flops != float("inf") else None,
        "decode_flops_per_token": model.estimate_decode_flops(context_mid),
        "ceiling_bs1_tok_per_sec": round(ceiling_bs1, 1) if ceiling_bs1 != float("inf") else None,
        "max_full_context_rows": max_rows,
        "prompt_tokens": prompt_len,
        "decode_tokens": args.decode_tokens,
        "temperature": args.temperature,
        "mode": args.mode,
        "sweep": [],
    }

    # ------------------------------------------------------------------------
    # Pure prefill: CUDA events bracket only the Engine's actual prompt forward.
    # TTFT is measured separately below, without an observer or its event overhead.
    bench_prefill_forward(engine, prompt_tokens) # warmup
    prefill_time = bench_prefill_forward(engine, prompt_tokens)
    prefill_flops = model.estimate_prefill_flops(prompt_len, logits_mode="last")
    prefill_mfu = (100 * prefill_flops / prefill_time / peak_flops
                   if peak_flops != float("inf") else None)
    prefill_tok_per_sec = prompt_len / prefill_time
    mfu_text = "n/a" if prefill_mfu is None else f"{prefill_mfu:.1f}%"
    print(f"Pure prefill forward GPU time (batch 1, {prompt_len} tokens): "
          f"{prefill_time*1e3:.2f} ms | {prefill_tok_per_sec:,.0f} tok/s | MFU {mfu_text}")
    payload["prefill"] = {
        "tok_per_sec": round(prefill_tok_per_sec, 1),
        "mfu_percent": round(prefill_mfu, 2) if prefill_mfu is not None else None,
        "gpu_forward_sec": round(prefill_time, 6),
        "estimated_flops": prefill_flops,
    }

    # ------------------------------------------------------------------------
    # Measured sweep over batch sizes. Decode reads all weights + KV every step:
    # MBU is the distance from the bandwidth roofline (binds at small batch),
    # MFU the distance from the compute roofline (binds at large batch).
    modes = ("natural", "fixed") if args.mode == "both" else (args.mode,)
    if "fixed" in modes:
        print("note: fixed mode ignores terminal tokens and tools; its throughput is synthetic, not user-visible output")
    header = (f"{'mode':>7} {'batch':>6} {'TTFT ms':>9} {'P50 ms':>8} {'P95 ms':>8} "
              f"{'full ms':>9} {'valid/s':>9} {'decode/s':>9} {'VRAM GiB':>9} {'frames':>6}")
    print(header)
    print("-" * len(header))
    for batch_size in batch_sizes:
        for mode in modes:
            # Warm up each mode independently before timing its full request.
            bench_generate(engine, prompt_tokens, batch_size, min(8, args.decode_tokens),
                           args.temperature, mode=mode)
            result = bench_generate(engine, prompt_tokens, batch_size, args.decode_tokens,
                                    args.temperature, mode=mode)
            step_times = result["step_times"]
            p50 = percentile(step_times, 0.50)
            p95 = percentile(step_times, 0.95)
            valid_tps = result["valid_output_tokens"] / result["request_time"]
            decode_tps = (result["decode_valid_tokens"] / sum(step_times)
                          if step_times else None)
            bytes_per_step = w_bytes + batch_size * kv_read
            mbu = (100 * (bytes_per_step / p50) / peak_bw
                   if p50 and peak_bw != float("inf") else None)
            flops_per_step = batch_size * model.estimate_decode_flops(context_mid)
            mfu = (100 * (flops_per_step / p50) / peak_flops
                   if p50 and peak_flops != float("inf") else None)
            p50_text = "n/a" if p50 is None else f"{p50*1e3:.2f}"
            p95_text = "n/a" if p95 is None else f"{p95*1e3:.2f}"
            decode_text = "n/a" if decode_tps is None else f"{decode_tps:,.0f}"
            vram_gib = result["peak_vram_allocated"] / 2**30
            note = "" if result["frames"] == args.decode_tokens else " (early stop)"
            print(f"{mode:>7} {batch_size:>6} {result['ttft']*1e3:>9.1f} "
                  f"{p50_text:>8} {p95_text:>8} {result['request_time']*1e3:>9.1f} "
                  f"{valid_tps:>9,.0f} {decode_text:>9} {vram_gib:>9.2f} "
                  f"{result['frames']:>6}{note}")
            payload["sweep"].append({
                "mode": mode,
                "batch_size": batch_size,
                "ttft_sec": round(result["ttft"], 6),
                "request_sec": round(result["request_time"], 6),
                "tpot_p50_sec": round(p50, 6) if p50 is not None else None,
                "tpot_p95_sec": round(p95, 6) if p95 is not None else None,
                "valid_output_tokens": result["valid_output_tokens"],
                "visible_output_tokens": (result["visible_output_tokens"]
                                          if mode == "natural" else None),
                "terminal_tokens": result["terminal_tokens"],
                "sampled_tokens": result["sampled_tokens"],
                "forced_tokens": result["forced_tokens"],
                "finish_reasons": result["finish_reasons"],
                "valid_output_tok_per_sec": round(valid_tps, 1),
                "visible_output_tok_per_sec": (round(
                    result["visible_output_tokens"] / result["request_time"], 1)
                    if mode == "natural" else None),
                "decode_valid_tok_per_sec": round(decode_tps, 1) if decode_tps is not None else None,
                "mbu_percent": round(mbu, 2) if mbu is not None else None,
                "mfu_percent": round(mfu, 4) if mfu is not None else None,
                "peak_vram_allocated_bytes": result["peak_vram_allocated"],
                "peak_vram_reserved_bytes": result["peak_vram_reserved"],
                "frames": result["frames"],
                "decode_steps": len(step_times),
                "synthetic": mode == "fixed",
            })

    # The last line of stdout is the machine-readable version of the whole run
    print("-" * len(header))
    print(json.dumps(payload))

    compute_cleanup()

if __name__ == "__main__":
    main()
