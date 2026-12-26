"""Packed causal MHA probe. Dense BF16 SDPA, compiled FlexAttention and graph replay."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .operators import benchmark, relative, sample


def run():
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    length = 512
    torch.manual_seed(42)
    qkv = [sample(2, 4, length, 64) for _ in range(3)]
    pos = torch.arange(length, device="cuda")
    docs = torch.stack([pos//137, pos//271])

    def allowed(b, h, i, j):
        return (j <= i) & (docs[b, i] == docs[b, j])

    mask = (pos[:, None] >= pos) & (docs[:, :, None] == docs[:, None, :])
    blocks = create_block_mask(allowed, 2, None, length, length, device="cuda")
    compiled = torch.compile(flex_attention, dynamic=False, fullgraph=True)

    def dense(*xs):
        return F.scaled_dot_product_attention(*xs, attn_mask=mask[:, None])

    def flex(*xs):
        return compiled(*xs, block_mask=blocks)

    seed = torch.randn_like(qkv[0])
    out = dense(*qkv)
    ref = (out.detach(), *torch.autograd.grad(out, qkv, seed))
    args = argparse.Namespace(repeat=3, warmup=20, steps=30)
    results = {}
    for name, fn in (("sdpa", dense), ("compiled_flex", flex)):
        stats = benchmark(fn, qkv, ref, seed, args)
        if max(stats["relative_l2"]) >= .02:
            raise ArithmeticError(f"{name} drift {stats['relative_l2']}")
        results[name] = stats
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = fn(*qkv)
            buffers = (y, *torch.autograd.grad(y, qkv, seed))
        # Mutate graph inputs between replays, retaining the same segment pattern.
        x0 = qkv[0].detach().clone()
        with torch.no_grad():
            qkv[0].mul_(-1)
        graph.replay()
        check = dense(*qkv)
        expected = (check, *torch.autograd.grad(check, qkv, seed))
        errors = [relative(a, b) for a, b in zip(buffers, expected, strict=True)]
        if not max(errors) < .02:
            raise ArithmeticError(f"{name} replay drift {errors}")
        with torch.no_grad():
            qkv[0].copy_(x0)
        samples = []
        for _ in range(args.repeat):
            for _ in range(args.warmup):
                graph.replay()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.steps):
                graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) / args.steps)
        results[name]["replay"] = dict(ms=samples, relative_l2=errors)
        print(name, stats["median_ms"], samples, errors)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run()
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
