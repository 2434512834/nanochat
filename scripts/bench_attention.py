"""CUDA forward/backward (no optimizer), cached prefill and teacher-forced decode."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from nanochat.attention.config import (
    ATTENTION_CHOICES, ATTENTION_KV_HEADS, ATTENTION_STATUS, BLOCKS, BUDGETED, VARIANTS, VENDORS,
)
from nanochat.engine import KVCache
from nanochat.attention_report import profile_attention_call
from nanochat.model_stats import LOGICAL_FLOPS_ESTIMATE
from nanochat.gpt import GPT, GPTConfig


EXTRA_CASES = ("dsa-mla", "swa-full-gqa", "gated-full-gqa", "mla+gated-dsa+indexcache")
PINNED_SDPA = {"sdpa-math": "sdpa-math", "sdpa-flash": "sdpa-flash",
               "sdpa-fa2": "sdpa-flash", "sdpa-efficient": "sdpa-efficient"}


def measure(fn, repeats, *, prepare=None, units=1):
    """Report synchronized wall and CUDA times per unit, excluding any setup."""
    if repeats < 1 or units < 1:
        raise ValueError("repeats and units must be positive")
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples, device_ms = [], []
    peak = 0
    for i in range(repeats + 2):
        if prepare is not None:
            prepare()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        begin.record()
        result = fn()
        end.record()
        torch.cuda.synchronize()
        if i >= 2:
            samples.append((time.perf_counter() - start) * 1000 / units)
            device_ms.append(begin.elapsed_time(end) / units)
            peak = max(peak, torch.cuda.max_memory_allocated())
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite output")
        del result
    return dict(ms=statistics.median(samples), samples_ms=samples,
                gpu_ms=statistics.median(device_ms), peak_MiB=peak / 2**20)


def kv_heads(name):
    name = name.lower()
    if name == "gqa-1":
        return 1
    if name in ("swa-full-gqa", "gated-full-gqa"):
        return ATTENTION_KV_HEADS["gqa-2"]
    if name in ATTENTION_KV_HEADS:
        return ATTENTION_KV_HEADS[name]
    if name in ("mha", "mla", "gqa-8", *EXTRA_CASES, *VENDORS):
        return 8
    raise ValueError(f"Unknown attention benchmark case: {name!r}")


def build_case(name, length, dtype="bfloat16"):
    name = name.lower()
    kv = kv_heads(name)
    torch.manual_seed(2026)
    variant = "gated-dsa+indexcache" if name == "mla+gated-dsa+indexcache" else name
    budget = 4 if variant in BLOCKS else 64
    cfg = GPTConfig(sequence_len=length + 16, vocab_size=8192, n_layer=4, n_embd=512,
                    n_head=8, n_kv_head=kv, compute_dtype=dtype, use_mla=name == "mla",
                    dsa_top_k=64 if name in ("dsa", "dsa-mla") else None,
                    dsa_mla=name in ("dsa-mla", "mla+gated-dsa+indexcache"),
                    qsa_budget=64 if name == "gdn+qsa" else None,
                    window_pattern="SSSL" if name == "swa-full-gqa" else "L",
                    short_window=max(1, length // 4) if name in ("swa-gqa", "swa-full-gqa", "gdn+swa") else None,
                    attention_output_gate=name == "gated-full-gqa",
                    attention_variant=variant if variant in VARIANTS else None,
                    sparse_budget=budget if variant in BUDGETED else 128)
    tokens = torch.randint(cfg.vocab_size, (2, length + 16), device="cuda")
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
    row = dict(name=name, architecture_status=ATTENTION_STATUS.get(name, "pending_acceptance"),
               length=length, query_heads=cfg.n_head, configured_kv_heads=cfg.n_kv_head,
               windows=model.window_sizes, block_size=cfg.attention_block_size, model_seed=2026,
               sparse_budget=cfg.sparse_budget if variant in BUDGETED else None,
               attention_layers=[type(block.attn).__name__ for block in model.transformer.h],
               compute_estimate=model.compute_estimate_report(length),
               logical_compute_estimate=model.compute_estimate_report(
                   length, formula=LOGICAL_FLOPS_ESTIMATE, batch_size=tokens.size(0)),
               params=sum(p.numel() for p in model.parameters()))

    def train():
        model.zero_grad(set_to_none=True)
        loss = model(tokens[:, :length], targets=tokens[:, 1:length+1])
        loss.backward()
        return loss.detach()

    return model, tokens, train, row


def _profile(model, call, requested, **kwargs):
    execution = profile_attention_call(model, call, requested=requested, **kwargs)
    expected = PINNED_SDPA.get(requested)
    if expected and execution["observed_backends"] != [expected]:
        raise RuntimeError(f"Requested {requested}, observed {execution['observed_backends']}")
    return execution


def run(name, length, repeats, *, prefill_chunk_size=None, inference_batch_size=1,
        dtype="bfloat16", inference_only=False, attention_backend="sdpa", profile_inference=False):
    batch = inference_batch_size
    chunk = length if prefill_chunk_size is None else prefill_chunk_size
    if any(type(x) is not int or x < 1 for x in (batch, chunk, length, repeats)):
        raise ValueError("length, repeats, prefill_chunk_size and inference_batch_size must be positive integers")
    model, tokens, train, row = build_case(name, length, dtype)
    if attention_backend != "sdpa":
        model.configure_attention_backend(model.get_device(), attention_backend)
    row.update(inference_batch_size=batch, prefill_chunk_size=min(length, chunk), dtype=dtype,
               training_batch_size=2, training_timing_scope="synthetic_forward_backward",
               attention_backend=model.attention_backend,
               decode_compute_estimate=model.compute_estimate_report(length, decode=True))
    if not inference_only:
        logical_flops = row["logical_compute_estimate"]["estimated_flops"]
        row["training_execution"] = _profile(
            model, train, attention_backend, logical_forward_flops=None if logical_flops is None else logical_flops // 3,
        )
        model.zero_grad(set_to_none=True)
        row["train"] = measure(train, repeats)
        row["train_tps"] = 2000 * length / row["train"]["ms"]
        model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        cfg = model.config
        if batch > tokens.size(0):
            tokens = torch.randint(cfg.vocab_size, (batch, length + 16), device=tokens.device)
        tokens = tokens[:batch]
        chunks = tokens[:, :length].split(chunk, dim=1)
        cache = KVCache(batch_size=batch, num_heads=cfg.n_kv_head, seq_len=length + 16,
                        head_dim=cfg.attention_head_dim, num_layers=cfg.n_layer,
                        device=model.get_device(), dtype=model.compute_dtype, **model.kv_cache_options())
        # Only preallocated token KV. Recurrent state contributes to the measured peak.
        row["kv_buffer_bytes"] = cache.k_cache.nbytes + cache.v_cache.nbytes

        def prefill():
            cache.reset()
            for part in chunks[:-1]:
                model(part, kv_cache=cache, logits_mode="none")
            return model(chunks[-1], kv_cache=cache, logits_mode="last")

        def decode():
            for j in range(length, length + 16):
                logits = model(tokens[:, j:j+1], kv_cache=cache, logits_mode="last")
            return logits

        row["prefill"] = measure(prefill, repeats)
        # Rebuild the prompt outside decode timing instead of keeping a second cache.
        row["decode"] = measure(decode, repeats, prepare=prefill, units=16)
        if profile_inference:
            row["prefill_execution"] = _profile(model, prefill, attention_backend)
            row["decode_execution"] = _profile(model, decode, attention_backend)
        row["prefill_tps"] = 1000 * batch * length / row["prefill"]["ms"]
        row["decode_tps"] = 1000 * batch / row["decode"]["ms"]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--names", nargs="+", default=[*ATTENTION_CHOICES, *EXTRA_CASES])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prefill-chunk-size", type=int, help="Tokens per prefill call (default: whole prompt)")
    parser.add_argument("--inference-batch-size", type=int, default=1, help="Requests per batch, training stays at 2")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--inference-only", action="store_true", help="Skip full-sequence forward/backward")
    parser.add_argument("--attention-backend", choices=("sdpa", "sdpa-auto", *PINNED_SDPA), default="sdpa",
                        help="PyTorch attention backend for dense layers (default: legacy sdpa)")
    parser.add_argument("--profile-inference", action="store_true", help="Trace prefill and decode independently")
    parser.add_argument("--out", type=Path, default=Path("attention_gpu.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  repeats=args.repeats, rows=[])
    for length in args.lengths:
        for name in args.names:
            gc.collect()
            torch.cuda.empty_cache()
            row = run(name, length, args.repeats, prefill_chunk_size=args.prefill_chunk_size,
                      inference_batch_size=args.inference_batch_size, dtype=args.dtype,
                      inference_only=args.inference_only, attention_backend=args.attention_backend,
                      profile_inference=args.profile_inference)
            report["rows"].append(row)
            args.out.write_text(json.dumps(report, indent=2))
            if args.inference_only:
                print(length, name, "prefill tok/s", round(row["prefill_tps"]), "decode tok/s",
                      round(row["decode_tps"], 2), "prefill MiB", round(row["prefill"]["peak_MiB"], 2), flush=True)
            else:
                print(length, name, round(row["train_tps"]), round(row["train"]["peak_MiB"]),
                      round(row["prefill"]["ms"], 2), round(row["decode"]["ms"], 2), flush=True)


if __name__ == "__main__":
    main()
