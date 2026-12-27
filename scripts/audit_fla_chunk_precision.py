"""Check installed FLA KDA kernels against an independent FP64 recurrence."""
import argparse
import json
from pathlib import Path

import torch

from scripts.audit_attention_consistency import errors


def scan(q, k, v, decay, beta, state):
    outputs = []
    for query, key, value, gate, rate in zip(*(t.unbind(1) for t in (q, k, v, decay, beta)), strict=True):
        state = state * gate.exp().unsqueeze(-1)
        residual = value - (key.unsqueeze(-2) @ state).squeeze(-2)
        state = state + key.unsqueeze(-1) * (rate.unsqueeze(-1) * residual).unsqueeze(-2)
        outputs.append((query.unsqueeze(-2) @ state).squeeze(-2) * q.shape[-1] ** -.5)
    return torch.stack(outputs, dim=1), state


def inspect(length, *, packed, update_dtype, rounding=False):
    from fla.ops.kda import chunk_kda

    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(211)
    batch, heads, dim = (1 if packed else 2), 2, 32
    shape = batch, length, heads, dim
    q, k = (torch.nn.functional.normalize(torch.randn(shape, generator=rng, device=device), dim=-1)
            .bfloat16().to(update_dtype) for _ in range(2))
    v = torch.randn(shape, generator=rng, device=device).bfloat16().to(update_dtype)
    # Keep one slow and one fast head in every arm.
    speed = torch.tensor([.002, .8], device=device).view(1, 1, heads, 1)
    gate = -torch.rand(shape, generator=rng, device=device) * speed
    beta = torch.rand(shape[:-1], generator=rng, device=device)
    state = .03 * torch.randn((2, heads, dim, dim), generator=rng, device=device)
    split = length // 2
    offsets = torch.tensor([0, split, length], device=device, dtype=torch.long) if packed else None
    upstream = torch.randn(shape, generator=rng, device=device).bfloat16().to(update_dtype)
    upstream[:, :length * 3 // 4].zero_()
    state_gradient = .01 * torch.randn(state.shape, generator=rng, device=device)
    source = (q, k, v, gate, beta, state)
    names = ("q", "k", "v", "decay", "beta", "initial_state")

    def reference(dtype):
        leaves = tuple(value.to(dtype).detach().requires_grad_() for value in source)
        if packed:
            outputs, states = zip(*(scan(*(value[:, start:end] for value in leaves[:-1]), leaves[-1][i:i+1])
                                    for i, (start, end) in enumerate(((0, split), (split, length)))))
            expected, final = torch.cat(outputs, dim=1), torch.cat(states)
        else:
            expected, final = scan(*leaves)
        return expected, final, leaves

    def gradient_errors(expected, actual):
        return {name: errors(a, b, .001, .05) for name, a, b in zip(names, expected, actual, strict=True)}

    expected, final, leaves = reference(torch.float64)
    output_loss, state_loss = (expected * upstream).sum(), (final * state_gradient).sum()
    expected_grads = torch.autograd.grad(output_loss + state_loss, leaves, retain_graph=rounding)
    if rounding:
        first = torch.autograd.grad(output_loss, leaves, retain_graph=True)
        second = torch.autograd.grad(state_loss, leaves, allow_unused=True)
        rounded = tuple(a.to(t.dtype) + (b.to(t.dtype) if b is not None else 0)
                        for a, b, t in zip(first, second, source, strict=True))
        out32, state32, leaves32 = reference(torch.float32)
        grads32 = torch.autograd.grad((out32 * upstream).sum() + (state32 * state_gradient).sum(), leaves32)
        rounded_vs_fp64 = gradient_errors(expected_grads, rounded)
        fp32_vs_fp64 = gradient_errors(expected_grads, grads32)

    def evaluate(chunk, recompute):
        tensors = tuple(t.detach().requires_grad_() for t in source)
        output, last = chunk_kda(*tensors[:-1], initial_state=tensors[-1], output_final_state=True,
                                 cu_seqlens=offsets, chunk_size=chunk, disable_recompute=not recompute)
        # Two objectives exercise accumulation at the leaf tensors.
        (output.float() * upstream).sum().backward(retain_graph=True)
        (last * state_gradient).sum().backward()
        grads = [t.grad for t in tensors]
        row = dict(chunk=chunk, recompute=recompute, output=errors(expected, output, .03, .02),
                   final_state=errors(final, last, .03, .02),
                   gradient=gradient_errors(expected_grads, grads),
                   prefix_norm={name: float(g[:, :split, 0].float().norm())
                                for name, g in zip(("k", "v"), grads[1:3])})
        row["passed"] = not any(r["outside"] for r in (row["output"], row["final_state"],
                                                        *row["gradient"].values()))
        if rounding:
            row.update(rounded_leaf_vs_fp64=rounded_vs_fp64, scan_fp32_vs_fp64=fp32_vs_fp64,
                       fla_vs_rounded_leaf=gradient_errors(rounded, grads))
        return row

    return [dict(length=length, batch=batch, heads=heads, packed=packed, dtype=str(update_dtype), **evaluate(c, r))
            for c in (32, 64) for r in ((True, False) if length in (65, 129) else (True,))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=(31, 32, 33, 63, 64, 65, 127, 128, 129, 512, 1024, 4096))
    parser.add_argument("--rounding", action="store_true", help="Compare with FP32 Scan and separately rounded leaf gradients")
    parser.add_argument("--fla-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--continuous-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for length in args.lengths:
            document_modes = (False, True) if not args.continuous_only and length in (65, 129, 4096) else (False,)
            for packed in document_modes:
                for row in inspect(length, packed=packed, update_dtype=getattr(torch, args.fla_dtype), rounding=args.rounding):
                    print(json.dumps(row, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()
