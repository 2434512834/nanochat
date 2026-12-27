"""Convolution and Q/K normalization comparisons with independent FP64 formulas."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.attention.delta_chunk import normalize_key
from nanochat.attention.recurrent import causal_depthwise
from scripts.audit_attention_consistency import errors


def fla_norm_saved_fp32(x):
    from fla.modules.norm.l2norm import l2norm

    return l2norm(x, output_dtype=torch.float32).to(x.dtype)


def conv(inputs, backend):
    x, w, b, h = inputs
    width = w.size(1)
    frames = torch.cat([h.transpose(1, 2), x], 1)
    final = frames[:, -width:].transpose(1, 2)
    if backend == "fla":
        from fla.modules.causal_conv1d import causal_conv1d

        return causal_conv1d(
            x, weight=w, bias=b, initial_state=h.contiguous(), output_final_state=True, activation="silu"
        )
    if backend == "conv1d":
        y = F.conv1d(frames[:, 1:].transpose(1, 2), w.unsqueeze(1), b, groups=w.size(0)).transpose(1, 2)
    elif backend == "project":
        y, tail = causal_depthwise(x, h[:, :, 1:].transpose(1, 2), w, None)
        final = torch.cat([frames[:, -width : -width + 1].transpose(1, 2), tail.transpose(1, 2)], -1)
        y = y + b
    else:
        y = sum(frames[:, 1 + i : 1 + i + x.size(1)] * w[:, i] for i in range(width)) + b
    return F.silu(y), final


def conv_cases():
    for length in (3, 4, 5, 31, 32, 33, 64, 65):
        source = [
            torch.randn(shape, device="cuda").bfloat16()
            for shape in ((2, length, 32), (32, 4), (32,), (2, 32, 4))
        ]
        seeds = [torch.randn_like(source[0]), torch.randn_like(source[-1])]
        for dtype in (torch.float64, torch.float32, torch.bfloat16):
            for name in ("oracle",) if dtype == torch.float64 else ("conv1d", "project", "fla"):
                leaves = [x.to(dtype).detach().requires_grad_() for x in source]
                values = conv(leaves, name)
                grads = torch.autograd.grad(values, leaves, [x.to(dtype) for x in seeds], allow_unused=True)
                combined = (*values, *grads)
                if name == "oracle":
                    ref = combined
                    continue
                yield dict(
                    module="conv",
                    length=length,
                    dtype=str(dtype),
                    backend=name,
                    metrics={
                        label: errors(a, b, 0.03 if i < 2 else 0.001, 0.02 if i < 2 else 0.05)
                        if b is not None
                        else {"missing": True}
                        for i, (label, a, b) in enumerate(
                            zip(("out", "final", "dx", "dw", "db", "dh"), ref, combined)
                        )
                    },
                )


def norm_cases():
    from fla.modules.norm.l2norm import l2norm

    for dim in (32, 64, 96):
        base = torch.randn(2, 9, 2, dim * 2, device="cuda").bfloat16()[..., ::2]
        for label, x in (
            ("zero", base * 0),
            ("tiny", base * 1e-5),
            ("random", base),
            ("large", base * 1e3),
            ("one", base * (torch.arange(dim, device="cuda") == 0)),
            ("sparse", base * (base > 1.5)),
            ("correlated", base.mean(-1, keepdim=True) + base * 0.001),
        ):
            upstream = torch.randn_like(x)
            for name in ("scan", "fla", "fla_fp32_saved"):
                for dtype in (torch.float64, torch.float32, torch.bfloat16):
                    value = x.to(dtype).detach().requires_grad_()
                    if dtype == torch.float64:
                        length_sq = value.square().sum(-1, keepdim=True)
                        denominator = (
                            length_sq.clamp_min(1e-24).sqrt() if name == "scan" else (length_sq + 1e-6).sqrt()
                        )
                        y = value / denominator
                    else:
                        if name == "scan":
                            y = normalize_key(value.float())
                        elif name == "fla_fp32_saved":
                            y = fla_norm_saved_fp32(value)
                        else:
                            y = l2norm(value)
                    (grad,) = torch.autograd.grad(y, value, upstream.to(y.dtype))
                    if dtype == torch.float64:
                        ref = (y, grad)
                    else:
                        yield dict(
                            module="norm",
                            input=label,
                            dim=dim,
                            dtype=str(dtype),
                            backend=name,
                            out=errors(ref[0], y, 0.03, 0.02),
                            grad=errors(ref[1], grad, 0.001, 0.05),
                        )


@torch.no_grad()
def prefill_cases():
    from fla.modules.causal_conv1d import causal_conv1d_update

    for width in (2, 3, 4):
        for length in (width - 1, width, width + 1, 65):
            for dtype in (torch.float32, torch.bfloat16):
                sources = tuple(torch.randn(shape, device="cuda").bfloat16().to(dtype) for shape in
                                ((2, length, 32), (32, width), (32,), (2, 32, width)))
                x, w, bias, cache = sources
                expect, final = conv(tuple(t.double() for t in sources), "oracle")
                out, stored = conv(sources, "fla")
                live = cache.clone()
                step = []
                for token in x.unbind(dim=1):
                    y, live = causal_conv1d_update(token, live, weight=w, bias=bias, activation="silu")
                    step.append(y)
                decoded = torch.stack(step, 1)
                yield dict(width=width, length=length, dtype=str(dtype), prefill=errors(expect, out, 0.03, 0.02),
                           decode=errors(expect, decoded, 0.03, 0.02), paths=errors(out, decoded, 0.03, 0.02),
                           prefill_state=errors(final, stored, 0, 0), decode_state=errors(final, live, 0, 0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--normalization-only", action="store_true")
    subset.add_argument("--prefill", action="store_true")
    args = p.parse_args()
    torch.manual_seed(241)
    torch.backends.cudnn.allow_tf32 = False
    with args.output.open("x") as f:
        generators = (conv_cases, norm_cases)
        if args.normalization_only:
            generators = (norm_cases,)
        if args.prefill:
            generators = (prefill_cases,)
        for generate in generators:
            for row in generate():
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
