"""Compare saved FLA intermediates and three independent vector-Jacobian products."""

import argparse
import json
import math
from pathlib import Path

import torch

from scripts.audit_attention_consistency import errors
from scripts.audit_fla_chunk_precision import scan


def intermediates(q, k, v, g, beta, state, chunk):
    from fla.ops.kda.chunk_fwd import chunk_kda_fwd

    scale = q.size(-1) ** -0.5
    result = chunk_kda_fwd(q, k, v, g, beta, scale, state, True, disable_recompute=True, chunk_size=chunk)
    names = "output final g Aqk Akk w u qg kg v_new h initial".split()
    saved = dict(zip(names, result, strict=True))
    rows = []
    incoming = state.double()
    for start in range(0, q.size(1), chunk):
        sl = slice(start, start + chunk)
        query, key, val, gate, rate = (t[:, sl].double().transpose(1, 2) for t in (q, k, v, g, beta))
        n = query.size(-2)
        prefix = gate.cumsum(-2)
        # Cap future pairs before exponentiating. They are excluded by the triangle.
        decay = (prefix.unsqueeze(-2) - prefix.unsqueeze(-3)).clamp(max=0).exp()
        weighted = key.unsqueeze(-3) * decay
        aqk = ((query.unsqueeze(-2) * weighted).sum(-1) * scale).tril()
        lower = ((key.unsqueeze(-2) * weighted).sum(-1) * rate.unsqueeze(-1)).tril(-1)
        eye = torch.eye(n, device=q.device, dtype=torch.float64).expand_as(lower)
        inverse = torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True)
        ref = dict(
            g=prefix / math.log(2),
            Aqk=aqk,
            Akk=inverse,
            w=inverse @ (rate[..., None] * key * prefix.exp()),
            u=inverse @ (rate[..., None] * val),
            qg=query * prefix.exp(),
            kg=key * (prefix[..., -1:, :] - prefix).exp(),
        )
        record = {}
        ref["v_new"] = ref["u"] - ref["w"] @ incoming
        record["incoming_state"] = errors(incoming, saved["h"][:, start // chunk], 0.001, 0.05)
        incoming = prefix[..., -1, :].exp().unsqueeze(-1) * incoming + ref["kg"].transpose(-1, -2) @ ref["v_new"]
        for name, value in ref.items():
            actual = saved[name][:, sl].transpose(1, 2)
            if name in ("Aqk", "Akk"):
                # Storage above the diagonal has no semantic value.
                actual = actual[..., :n].tril()
            record[name] = dict(dtype=str(actual.dtype), **errors(value, actual, 0.001, 0.05))
        rows.append(record)
    return rows, {k: v.detach().cpu() for k, v in saved.items() if v is not None}


def case(length, chunk, dtype, directory):
    from fla.ops.kda import chunk_kda

    rng = torch.Generator(device="cuda").manual_seed(211)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=rng)

    shape = (1, length, 2, 32)
    q, k = (torch.nn.functional.normalize(rand(*shape), dim=-1).bfloat16().to(dtype) for _ in range(2))
    v = rand(*shape).bfloat16().to(dtype)
    g = -rand(*shape).sigmoid() * torch.tensor([0.002, 0.8], device="cuda")[None, None, :, None]
    beta = rand(*shape[:-1]).sigmoid()
    state = rand(1, 2, 32, 32) * 0.03
    source = (q, k, v, g, beta, state)
    exact = tuple(t.double().requires_grad_() for t in source)
    actual = tuple(t.detach().requires_grad_() for t in source)
    ref = scan(*exact)
    out = chunk_kda(*actual[:-1], initial_state=actual[-1], output_final_state=True, chunk_size=chunk)
    dy, dh = rand(*shape).bfloat16().to(dtype), 0.01 * rand(*state.shape)
    dy[:, : length // 2] = 0
    metrics = {}
    for mode, seeds in (("output", (dy, dh * 0)), ("state", (dy * 0, dh)), ("both", (dy, dh))):
        grads = [
            torch.autograd.grad(
                values, leaves, grad_outputs=tuple(t.to(o) for t, o in zip(seeds, values)), retain_graph=True
            )
            for values, leaves in ((ref, exact), (out, actual))
        ]
        metrics[mode] = {
            name: [
                errors(
                    a.select(2 if name != "initial" else 1, h),
                    b.select(2 if name != "initial" else 1, h),
                    0.001,
                    0.05,
                )
                for h in range(2)
            ]
            for name, a, b in zip(("q", "k", "v", "log_decay", "beta", "initial"), *grads)
        }
    inter, saved = intermediates(*source, chunk)
    if length == 65:
        torch.save(saved, directory / f"{dtype}-{chunk}-saved.pt")
    return dict(
        length=length,
        chunk=chunk,
        dtype=str(dtype),
        intermediates=inter,
        forward=errors(ref[0], out[0], 0.03, 0.02),
        final=errors(ref[1], out[1], 0.03, 0.02),
        gradients=metrics,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513],
    )
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.output.open("x") as f:
        for length in args.lengths:
            for chunk in (32, 64):
                print(
                    json.dumps(
                        case(length, chunk, getattr(torch, args.dtype), args.output.parent), allow_nan=False
                    ),
                    file=f,
                    flush=True,
                )
