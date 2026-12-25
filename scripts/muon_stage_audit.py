"""Stage-by-stage eager CUDA audit plus full-size D32 group comparisons."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanochat.optim import MuonAdamW
from scripts.d32_preflight import resolve

CHUNKS = (0, 2, 4, 8, 16, 32, 64)
# Five-step polynomial specification, independent of production functions.
COEFF = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def reference(p, grad):
    p, grad = p.double(), grad.double()
    norm = grad.square().sum().sqrt()
    clipped = grad * min(1.0, 0.1 / norm.item()) if norm else grad
    m = 0.05 * clipped
    n = 0.05 * clipped + 0.95 * m
    matrix_norm = n.square().sum((-2, -1), keepdim=True).sqrt()
    rows = n.square().sum(-1, keepdim=True).sqrt().clamp_min(1.0e-6)
    x = n * (matrix_norm / math.sqrt(n.size(-2))) / rows
    x = x / (1.01 * x.square().sum((-2, -1), keepdim=True).sqrt() + 1.0e-6)
    out = {
        "input": grad,
        "norm": norm,
        "clipped": clipped,
        "momentum": m,
        "nesterov": n,
        "matrix_norm": matrix_norm,
        "normalized": x,
    }
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    for i, (a, b, c) in enumerate(COEFF):
        s = a * s + b * s**3 + c * s**5
        x = (u * s.unsqueeze(-2)) @ vh
        out[f"ns{i + 1}"] = x
    g = (
        x
        * math.sqrt(min(x.shape[1:]))
        / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1.0e-6)
    )
    var = 0.1 * g.square().mean(-1, keepdim=True)
    d = g / var.clamp_min(1.0e-10).sqrt()
    d = (
        d
        * g.norm(dim=(-2, -1), keepdim=True)
        / d.norm(dim=(-2, -1), keepdim=True).clamp_min(1.0e-10)
    )
    mask = d * p >= 0
    update = -0.02 * (d + 0.1 * p * mask)
    return dict(out, variance=var, mask=mask, delta=update, weights=p + update)


class Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.lerps, self.ns, self.masks, self.norms = [], [], [], []
        self.normalized = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        ops = torch.ops.aten
        if func in (ops.lerp_.Scalar, ops.lerp_.Tensor) and not self.lerps:
            self.clipped = args[1].clone()
        if func == ops.baddbmm.default and len(self.ns) % len(COEFF) == 0:
            self.normalized.append(args[0].clone())
        y = func(*args, **(kwargs or {}))
        if func in (ops.lerp_.Scalar, ops.lerp_.Tensor):
            self.lerps.append(y.clone())
        if func == ops.baddbmm.default:
            self.ns.append(y.clone())
        if func == ops.ge.Scalar:
            self.masks.append(y.clone())
        if func == ops.linalg_vector_norm.default and y.ndim == 3:
            self.norms.append(y.clone())
        return y


def errors(a, b):
    a = a.cpu().double()
    b = b.cpu().double()
    assert a.shape == b.shape
    diff = (a - b).abs()
    nz = diff.flatten().nonzero()
    return {
        "max_abs": diff.max().item(),
        "max_rel": (diff / b.abs().clamp_min(1e-30)).max().item(),
        "mean_abs": diff.mean().item(),
        "relative_l2": (diff.norm() / b.norm().clamp_min(1e-30)).item(),
        "nonfinite": (~a.isfinite()).sum().item(),
        "first": int(nz[0, 0]) if nz.numel() else None,
    }


def new_opt(values, grad, chunk, bf16, steps):
    params = [torch.nn.Parameter(t.clone()) for t in values]
    for p, g in zip(params, grad, strict=True):
        p.grad = g
    opt = MuonAdamW(
        [
            {
                "kind": "muon",
                "params": params,
                "momentum": 0.95,
                "beta2": 0.9,
                "ns_steps": steps,
                "lr": 0.02 / max(1.0, values.size(1) / values.size(2)) ** 0.5,
                "weight_decay": 0.1,
                "use_bf16": bf16,
            }
        ]
    )
    opt.set_gradient_policy(0.1)
    opt.muon_update_chunk = chunk
    return params, opt


def stages():
    gen = torch.Generator().manual_seed(139)
    values = torch.randn((7, 128, 64), generator=gen) * 0.02
    grad = torch.randn((7, 64, 128), generator=gen).mT * 0.001
    expected = reference(values, grad)
    reports = {}
    for chunk in (0, 2, 4):
        params, opt = new_opt(values.cuda(), grad.cuda(), chunk, False, 5)
        with Trace() as trace:
            opt.step()
        count = chunk or len(values)
        lengths = [min(count, len(values) - i) for i in range(0, len(values), count)]
        weights = torch.stack(params).detach().cpu()
        actual = {
            "input": torch.stack([p.grad for p in params]),
            "norm": torch.tensor(opt.last_step_stats["global_grad_norm"]),
            "clipped": trace.clipped,
            "momentum": trace.lerps[0],
            "nesterov": trace.lerps[1],
            "matrix_norm": trace.norms[0],
            "normalized": torch.cat(
                [x[:n] for x, n in zip(trace.normalized, lengths, strict=True)]
            ),
            "variance": opt.state[params[0]]["second_momentum_buffer"],
            "mask": torch.cat(trace.masks),
            "delta": weights - values,
            "weights": weights,
        }
        for i in range(5):
            actual[f"ns{i + 1}"] = torch.cat(
                [t[:n] for n, t in zip(lengths, trace.ns[i::5], strict=True)]
            )
        reports[chunk] = {
            key: errors(actual[key], ref) for key, ref in expected.items()
        }
        if chunk == 0:
            baseline = actual
        else:
            for key, v in actual.items():
                ref = baseline[key]
                torch.testing.assert_close(v, ref, rtol=1e-5, atol=1e-6)
                reports[chunk][key]["exact_vs_full"] = torch.equal(v, ref)
    return reports


def compare(shape, bf16, steps, scale):
    torch.manual_seed(139)
    values = torch.randn(shape, device="cuda") * 0.02
    grad = torch.randn((shape[0], shape[2], shape[1]), device="cuda").mT.mul_(scale)
    values[0, 0, :2] = 0.0
    for chunk in CHUNKS:
        params, opt = new_opt(values, grad, chunk, bf16, steps)
        opt.step()
        state = opt.state[params[0]]
        output = (
            torch.stack(params).detach(),
            state["momentum_buffer"],
            state["second_momentum_buffer"],
        )
        if chunk == 0:
            ref = output
        equal = [
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(output, ref, strict=True)
        ]
        print(
            json.dumps(
                {
                    "shape": shape,
                    "bf16": bf16,
                    "steps": steps,
                    "scale": scale,
                    "chunk": chunk,
                    "equal": equal,
                }
            ),
            flush=True,
        )
        if not all(equal):
            torch.testing.assert_close(output, ref, rtol=1e-5, atol=1e-6)
        if not all(torch.isfinite(x).all().item() for x in output):
            raise FloatingPointError("Non-finite state")
        del output, state, params, opt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    import os

    if os.environ.get("TORCH_COMPILE_DISABLE") != "1":
        p.error("Trace requires TORCH_COMPILE_DISABLE=1. Test compilation separately.")
    args.report.write_text(json.dumps(stages(), allow_nan=False, indent=2))
    model, _ = resolve(json.loads(args.plan.read_bytes()), 32768)
    shapes = [
        (len(g["params"]), *g["params"][0].shape)
        for g in model.setup_optimizer().param_groups
        if g["kind"] == "muon"
    ]
    for bf16 in (False, True):
        for steps in (1, 2, 3, 4, 5, 8):
            for scale in (0.0, 1e-10, 0.001, 1e16):
                compare((1 if scale == 0 else 9, 32, 64), bf16, steps, scale)
        for shape in shapes:
            compare(shape, bf16, 5, 1e-5)


if __name__ == "__main__":
    main()
