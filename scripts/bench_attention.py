"""Run with python -m scripts.bench_attention on a CUDA device."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from nanochat.attention import BUDGETED, VARIANTS, VENDORS
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig


def measure(fn, repeats):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite output")
        del result
    return dict(ms=statistics.median(samples), samples_ms=samples,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20)


def build_case(name, length):
    torch.manual_seed(2026)
    kv = int(name[-1]) if name.startswith("gqa-") else 8
    cfg = GPTConfig(sequence_len=length + 16, vocab_size=8192, n_layer=4, n_embd=512,
                    n_head=8, n_kv_head=kv, compute_dtype="bfloat16", use_mla=name == "mla",
                    dsa_top_k=64 if name == "dsa" else None, qsa_budget=64 if name == "gdn+qsa" else None,
                    attention_variant=name if name in VARIANTS else None,
                    sparse_budget=64 if name in BUDGETED else 128)
    tokens = torch.randint(cfg.vocab_size, (2, length + 16), device="cuda")
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
    row = dict(name=name, length=length, params=sum(p.numel() for p in model.parameters()))

    def train():
        model.zero_grad(set_to_none=True)
        loss = model(tokens[:, :length], targets=tokens[:, 1:length+1])
        loss.backward()
        return loss.detach()

    return model, tokens, train, row


def run(name, length, repeats):
    model, tokens, train, row = build_case(name, length)
    kv = model.config.n_kv_head
    row["train"] = measure(train, repeats)
    row["train_tps"] = 2000 * length / row["train"]["ms"]
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        cache = KVCache(1, kv, length + 16, 64, 4, "cuda", torch.bfloat16)

        def prefill():
            cache.reset()
            return model(tokens[:1, :length], kv_cache=cache, logits_mode="last")

        row["prefill"] = measure(prefill, repeats)
        initial = KVCache(1, kv, length + 16, 64, 4, "cuda", torch.bfloat16)
        initial.prefill(cache)
        times = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(repeats + 2):
            cache.reset()
            cache.prefill(initial)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for j in range(length, length + 16):
                logits = model(tokens[:1, j:j+1], kv_cache=cache, logits_mode="last")
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000 / 16
            if not logits.isfinite().all().item():
                raise ValueError("nonfinite decode")
            if i >= 2:
                times.append(elapsed)
        row["decode"] = dict(ms=statistics.median(times), samples_ms=times,
                             peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--names", nargs="+", default=["mha", "gqa-2", "gqa-4", "mla", *VENDORS])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("attention_gpu.json"))
    args = parser.parse_args()
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  repeats=args.repeats, rows=[])
    for length in args.lengths:
        for name in args.names:
            gc.collect()
            torch.cuda.empty_cache()
            row = run(name, length, args.repeats)
            report["rows"].append(row)
            args.out.write_text(json.dumps(report, indent=2))
            print(length, name, round(row["train_tps"]), round(row["train"]["peak_MiB"]),
                  round(row["prefill"]["ms"], 2), round(row["decode"]["ms"], 2), flush=True)


if __name__ == "__main__":
    main()
