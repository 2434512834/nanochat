"""Compare optimized attention training steps on one CUDA GPU."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.attention import RECURRENT, VENDORS
from scripts.bench_attention import build_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("outputs/attention_optimized_current.json"))
    args = parser.parse_args()
    names = ("mha", "gqa-2", "gqa-4", "mla", *VENDORS)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  length=args.length, batch=2, repeats=args.repeats, rows=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        gc.collect()
        torch.cuda.empty_cache()
        model, _, train, row = build_case(name, args.length)
        backend = "fla" if name in (*RECURRENT, "gdn+qsa") else "torch"
        if name in ("mha", "gqa-2", "gqa-4", "mla"):
            model.configure_attention_backend("cuda", "fa2")
            backend = "fa2"
        else:
            for block in model.transformer.h:
                block.attn.full_sequence_backend = backend
                block.attn.fast_full = True
                block.attn.local_4060_kernels = True
        optimizer = mixed_optimizer(model, lr=0.0003)

        def step(train=train, optimizer=optimizer):
            loss = train()
            optimizer.step()
            return loss

        for _ in range(2):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        losses = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            loss = step()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
            losses.append(float(loss))
        row.update(backend=backend, samples_ms=samples, median_ms=statistics.median(samples),
                   train_tps=2000 * args.length / statistics.median(samples),
                   peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                   finite=all(torch.isfinite(torch.tensor(losses)).tolist()))
        report["rows"].append(row)
        args.out.write_text(json.dumps(report, indent=2))
        print(name, round(row["train_tps"]), round(row["median_ms"], 2), flush=True)
        del step, train, optimizer, model


if __name__ == "__main__":
    main()
