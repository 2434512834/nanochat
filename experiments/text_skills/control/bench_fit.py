"""Verify cached vs. uncached training with the same model and data order on CUDA."""
import argparse
from argparse import Namespace
import json
from pathlib import Path
import statistics
import tempfile
import time

import torch
from .text_control import fit, load_base


def compare(source):
    base = load_base(source)
    results = {0: [], 16: []}
    with tempfile.TemporaryDirectory() as temp:
        for i, capacity in enumerate([0, 16, 0, 16, 16, 0, 0, 16]):
            args = Namespace(device="cuda", seed=42, rank=32, steps=36, aux=.1, lr=.001,
                             adapter=Path(temp)/f"adapter-{i}.pt", feature_cache_mib=capacity,
                             train=Path(__file__).with_name("control.jsonl"))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            metrics = fit(args, *base)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated()/2**20
            weights = torch.load(args.adapter, map_location="cpu", weights_only=True)["weights"]
            if i == 0:
                reference = weights
                losses = metrics["mean_ce_move_state"]
            torch.testing.assert_close(reference, weights, rtol=0, atol=0)
            if losses != metrics["mean_ce_move_state"]:
                raise ValueError("Loss mismatch")
            if i >= 2:
                results[capacity].append(dict(seconds=elapsed, peak_mib=peak, **metrics))
    for runs in results.values():
        print(json.dumps(dict(median_seconds=statistics.median(r["seconds"] for r in runs),
                              median_peak=statistics.median(r["peak_mib"] for r in runs),
                              weights_equal=True, trials=runs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.set_defaults(device="cuda")
    compare(p.parse_args())
