"""Substitute only the WY value projection u in a saved-state FLA training pass."""

import argparse
from contextlib import ExitStack
from functools import wraps
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import pad

from scripts.audit_fla_chunk_precision import scan
from scripts.audit_attention_consistency import errors


def corrected(func):
    @wraps(func)
    def inner(**kw):
        w, u, qg, kg, aqk, inv = func(**kw)
        v, beta = kw["v"], kw["beta"]
        assert kw["cu_seqlens"] is None
        b, t, h, d = v.shape
        c = inv.size(-1)
        add = (-t) % c
        a = pad(inv, (0, 0, 0, 0, 0, add)).transpose(1, 2).reshape(-1, c, c).tril().to(v.dtype)
        rhs = pad(v.float() * beta[..., None], (0, 0, 0, 0, 0, add)).transpose(1, 2).reshape(-1, c, d)
        hi = rhs.to(v.dtype)
        lo = (rhs - hi.float()).to(v.dtype)
        new = torch.bmm(a, hi, out_dtype=torch.float32) + torch.bmm(a, lo, out_dtype=torch.float32)
        new = new.to(v.dtype).reshape(b, h, -1, d).transpose(1, 2)[:, :t].contiguous()
        return w, new, qg, kg, aqk, inv

    return inner


def case(t, c):
    from fla.ops.kda import chunk_kda

    torch.manual_seed(211)

    def rand(*s):
        return torch.randn(s, device="cuda")

    q, k = (torch.nn.functional.normalize(rand(1, t, 2, 32), dim=-1).bfloat16() for _ in range(2))
    source = (
        q,
        k,
        rand(*q.shape).bfloat16(),
        -rand(*q.shape).sigmoid() * torch.tensor([0.002, 0.8], device="cuda")[None, None, :, None],
        rand(1, t, 2).sigmoid(),
        rand(1, 2, 32, 32) * 0.03,
    )
    seeds = (rand(*q.shape).bfloat16(), rand(*source[-1].shape) * 0.01)
    seeds[0][:, : t // 2] = 0
    module = import_module("fla.ops.kda.chunk_fwd")
    for mode in ("reference", "original", "corrected_u"):
        leaves = tuple((x.double() if mode == "reference" else x).detach().requires_grad_() for x in source)
        with ExitStack() as stack:
            if mode == "corrected_u":
                for name in ("chunk_kda_fwd_intra_wy", "chunk_kda_fwd_intra"):
                    stack.enter_context(patch.object(module, name, corrected(getattr(module, name))))
            out = (
                scan(*leaves)
                if mode == "reference"
                else chunk_kda(
                    *leaves[:-1],
                    initial_state=leaves[-1],
                    chunk_size=c,
                    output_final_state=True,
                    disable_recompute=True,
                )
            )
            grads = torch.autograd.grad(out, leaves, tuple(s.to(y.dtype) for s, y in zip(seeds, out)))
        values = (*out, *grads)
        if mode == "reference":
            ref = values
        else:
            yield dict(
                length=t,
                chunk=c,
                mode=mode,
                metrics={
                    n: errors(a, b, 0.03 if i < 2 else 0.001, 0.02 if i < 2 else 0.05)
                    for i, (n, a, b) in enumerate(
                        zip(("out", "final", "dq", "dk", "dv", "dg", "db", "dh"), ref, values)
                    )
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    with args.output.open("x") as f:
        for t in (31, 65, 129, 513):
            for c in (32, 64):
                for row in case(t, c):
                    print(json.dumps(row), file=f, flush=True)
