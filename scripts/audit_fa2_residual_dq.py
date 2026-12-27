"""Evaluate bounded packed-attention backward tiles on the Phase 3 tensors."""

import argparse
import csv
import json
from pathlib import Path

import torch

from nanochat.attention.fa2_train import packed_fa2
from scripts.audit_fa2_precision_stages import compare, vjp


def tiles(tensors, offsets, saved, *, rounded_dv=False, rounded_ds=False, reverse=False):
    """Causal MHA audit prototype with FP32 accumulation and 64x64 tiles."""
    q, k, v, dy = [x[0].transpose(0, 1).float() for x in tensors]
    dq, dk, dv = (torch.zeros_like(x) for x in (q, k, v))
    scale = q.shape[-1] ** -0.5
    for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
        for left in range(start, stop, 64):
            right = min(left + 64, stop)
            rows = torch.arange(left, right, device=q.device)
            query, upstream = q[:, left:right], dy[:, left:right]
            keys = list(range(start, right, 64))
            if reverse:
                keys.reverse()
            logsumexp = torch.full_like(query[..., :1], -torch.inf)
            value = torch.zeros_like(query)
            for begin in keys:
                end = min(begin + 64, right)
                cols = torch.arange(begin, end, device=q.device)
                score = ((query @ k[:, begin:end].mT) * scale).masked_fill(rows[:, None] < cols, -torch.inf)
                total = torch.logaddexp(logsumexp, score.logsumexp(-1, keepdim=True))
                # Reverse traversal can encounter a fully masked tile first.
                finite = total.isfinite()
                safe = torch.where(finite, total, 0)
                value = value * (logsumexp - safe).exp() + (score - safe).exp() @ v[:, begin:end]
                logsumexp = total
            correction_output = value if saved is None else saved[0, left:right].transpose(0, 1).float()
            correction = (upstream * correction_output).sum(-1, keepdim=True)
            for begin in keys:
                end = min(begin + 64, right)
                cols = torch.arange(begin, end, device=q.device)
                score = ((query @ k[:, begin:end].mT) * scale).masked_fill(rows[:, None] < cols, -torch.inf)
                p = (score - logsumexp).exp()
                ds = p * (upstream @ v[:, begin:end].mT - correction)
                if rounded_ds:
                    ds = ds.bfloat16().float()
                dq[:, left:right] += (ds @ k[:, begin:end]) * scale
                dk[:, begin:end] += (ds.mT @ query) * scale
                pv = p.bfloat16().float() if rounded_dv else p
                dv[:, begin:end] += pv.mT @ upstream
    return torch.stack([x.transpose(0, 1).unsqueeze(0) for x in (dq, dk, dv)]).bfloat16().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(exist_ok=True)
    results = []
    with (args.output / "residuals.csv").open("x", newline="") as csv_file, torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as profiler:
        writer = csv.writer(csv_file)
        writer.writerow(["layout", "batch", "query", "head", "channel", "fa2", "saved_o_vjp",
                         "fp64", "blockwise_fp32", "blockwise_reversed"])
        for path in sorted(args.source.glob("layout-*.pt")):
            data = torch.load(path, weights_only=True)
            original = data["gradients"]["deterministic"][0]
            inputs = [x.cuda() for x in data["inputs"]]
            qkv = [x.requires_grad_() for x in inputs[:3]]
            offsets = data["offsets"]
            saved = packed_fa2(*qkv, torch.tensor(offsets, dtype=torch.int32, device="cuda"),
                               (-1, -1), deterministic=True)
            actual = torch.stack(torch.autograd.grad(saved, qkv, inputs[-1])).cpu()
            assert torch.equal(actual, original)
            with torch.no_grad():
                arms = dict(
                    fp64=vjp(inputs, offsets, None, torch.float64),
                    saved_o_vjp=vjp(inputs, offsets, saved, torch.float64),
                    blockwise_fp32=tiles(inputs, offsets, None),
                    blockwise_saved_o=tiles(inputs, offsets, saved),
                    blockwise_saved_o_rounded_ds=tiles(inputs, offsets, saved, rounded_ds=True),
                    blockwise_rounded_dv=tiles(inputs, offsets, None, rounded_dv=True),
                    blockwise_reversed=tiles(inputs, offsets, None, reverse=True),
                )
            math = data["gradients"]["math"][0]
            stats = {name: dict(
                math=[compare(a, b) for a, b in zip(gradient, math, strict=True)],
                fa2=[compare(a, b) for a, b in zip(gradient, original, strict=True)],
            ) for name, gradient in arms.items()}
            for coord in stats["saved_o_vjp"]["fa2"][0]["coordinates"]:
                index = (0, *coord)
                writer.writerow([path.stem, *coord, float(actual[index]),
                                 *(float(arms[name][index]) for name in
                                   ("saved_o_vjp", "fp64", "blockwise_fp32", "blockwise_reversed"))])
            torch.save(dict(forward=saved.detach().cpu(), original=actual, math=math, arms=arms),
                       args.output / path.name)
            results.append(dict(offsets=offsets, comparisons=stats))
    profiler.export_chrome_trace(str(args.output / "gpu-trace.json"))
    with (args.output / "tiles.json").open("x") as dest:
        json.dump(results, dest, allow_nan=False)


if __name__ == "__main__":
    main()
