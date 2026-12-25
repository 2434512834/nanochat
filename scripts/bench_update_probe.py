"""Compare only the sampled BASE parameter diagnostics, including device readback."""
import argparse
import statistics
import time

import torch
from nanochat.update_diagnostics import summarize_update_probe


def reference(probe):
    out = []
    for _, _, p, before in probe:
        after = p.detach().reshape(-1)[:before.numel()].float()
        finite = bool((torch.isfinite(before).all() & torch.isfinite(after).all()).item())
        ratio = (torch.linalg.vector_norm(after - before) /
                 torch.linalg.vector_norm(before).clamp_min(1e-12)).item() if finite else None
        out.append(ratio)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.manual_seed(23)
    probe = [(i, "probe", torch.randn(1024, device=args.device), torch.randn(1024, device=args.device))
             for i in range(16)]
    expected = reference(probe)
    assert expected == [r["update_ratio"] for r in summarize_update_probe(probe)["groups"]]
    times = {"reference":[], "summarize_update_probe":[]}
    for fn in [reference, summarize_update_probe, summarize_update_probe, reference] * 5:
        for _ in range(5):
            fn(probe)
        if args.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(40):
            fn(probe)
        if args.device == "cuda":
            torch.cuda.synchronize()
        times[fn.__name__].append(1000 * (time.perf_counter() - start) / 40)
    for name, samples in times.items():
        print(args.device, name, "median_ms", statistics.median(samples))


if __name__ == "__main__":
    main()
