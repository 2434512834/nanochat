"""Deterministic positive controls and eight modelled faults for the operator gates."""

import torch
import json
from scripts.audit_dense_oracle import dense
from scripts.audit_fla_chunk_precision import scan
from scripts.audit_attention_consistency import errors


def cases():
    torch.manual_seed(217)
    torch.set_default_dtype(torch.float64)
    q = torch.randn(1, 65, 4, 8)
    k, v = (torch.randn(1, 65, 2, 8) for _ in range(2))
    positions = torch.arange(65)
    base = dense(q, k, v, positions)
    yield "correct_dense", base, dense(q, k, v, positions)
    yield "causal_mask", base, dense(q.flip(1), k.flip(1), v.flip(1), positions).flip(1)
    yield "scale", base, dense(q * 0.5, k, v, positions)
    yield "kv_mapping", base, dense(q, k.flip(2), v.flip(2), positions)
    key = torch.nn.functional.normalize(k, dim=-1)
    gate = -torch.rand_like(key) * 0.05
    beta = torch.rand(1, 65, 2)
    h = torch.randn(1, 2, 8, 8)
    xs = (q[:, :, :2], key, v, gate, beta)
    expected, last = scan(*xs, h)
    yield "correct_scan", expected, scan(*xs, h)[0]
    mid, carry = scan(*(t[:, :32] for t in xs), h)
    yield "reset", expected, torch.cat((mid, scan(*(t[:, 32:] for t in xs), h * 0)[0]), 1)
    # Repeat token 31 in place of token 32 when entering the second chunk.
    shifted = [torch.cat((t[:, 31:32], t[:, 33:]), 1) for t in xs]
    yield "boundary", expected, torch.cat((mid, scan(*shifted, carry)[0]), 1)
    yield "gate", expected, scan(*xs[:3], gate * 2, beta, h)[0]
    yield "normalization", expected, scan(xs[0], k, v, gate, beta, h)[0]
    probe = k.detach().requires_grad_()
    loss = dense(q, probe, v, positions).square().sum()
    (grad,) = torch.autograd.grad(loss, probe)
    yield "omitted_gradient", grad, torch.zeros_like(grad)


if __name__ == "__main__":
    for name, a, b in cases():
        row = errors(
            a, b, 0.001 if name == "omitted_gradient" else 0.03, 0.05 if name == "omitted_gradient" else 0.02
        )
        print(json.dumps(dict(case=name, **row)))
        assert bool(row["outside"]) != name.startswith("correct")
