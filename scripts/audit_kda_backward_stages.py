"""Isolate WY and intra backward arithmetic on the actual saved primal and adjoint inputs."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from scripts.audit_attention_consistency import errors
from scripts.audit_kda_internals import case


def blocks(kwargs):
    assert not kwargs["use_graph"]
    width = kwargs["chunk_size"]
    offsets = [0, kwargs["q"].size(1)]
    if kwargs["cu_seqlens"] is not None:
        assert kwargs["q"].size(0) == 1
        offsets = kwargs["cu_seqlens"].tolist()
    spans = (slice(start, min(start + width, end)) for begin, end in zip(offsets, offsets[1:])
             for start in range(begin, end, width))
    for index, sl in enumerate(spans):

        def read(name):
            return kwargs[name][:, sl].detach().double().transpose(1, 2)

        yield index, sl, read


def wy_reference(kw):
    for block, sl, read in blocks(kw):
        q, k, v, value, beta, dy, du, g = map(read, ("q", "k", "v", "v_new", "beta", "do", "dv", "g"))
        n = q.size(-2)
        inverse = read("A")[..., :n].tril()
        state, adj = (kw[name][:, block].double() for name in ("h", "dh"))
        # du acts on the innovation after subtracting the incoming state's prediction.
        rhs_grad = inverse.mT @ du
        key_grad = rhs_grad @ state.mT
        exp_g = g.exp2()
        end_decay = (g[..., -1:, :] - g).exp2()
        dq = (dy @ state.mT) * exp_g * kw["scale"]
        dk_state = (value @ adj.mT) * end_decay
        dk = dk_state - key_grad * exp_g * beta.unsqueeze(-1)
        db = (rhs_grad * v - key_grad * k * exp_g).sum(-1)
        dg = q * dq - k * dk_state - key_grad * k * exp_g * beta.unsqueeze(-1)
        dg[..., -1, :] += (state * adj).sum(-1) * exp_g[..., -1, :] + (k * dk_state).sum(-2)
        # The CUDA path stores the projected adjoint in the innovation's dtype
        # before the dot. Compare this single rounding site to the same GPU output.
        rounded = rhs_grad.to(kw["v_new"].dtype).double()
        yield sl, dict(dq=dq, dk=dk, dv=rhs_grad * beta.unsqueeze(-1), db=db, dg=dg,
                       dAkk=-(rhs_grad @ value.mT).tril(-1),
                       dAkk_rounded_rhs=-(rounded @ value.mT).tril(-1),
                       dAqk=(dy @ value.mT).tril() * kw["scale"])


def intra_reference(kw):
    for _, sl, read in blocks(kw):
        with torch.enable_grad():
            q, k, rate = (read(name).requires_grad_() for name in ("q", "k", "beta"))
            prefix = (read("g") * math.log(2)).requires_grad_()
            n = q.size(-2)
            # Future positions have no contribution. Mask them before exponentiation.
            diff = prefix.unsqueeze(-2) - prefix.unsqueeze(-3)
            future = torch.ones((n, n), dtype=torch.bool, device=q.device).triu(1)
            decayed = k.unsqueeze(-3) * diff.masked_fill(future.unsqueeze(-1), 0).exp()
            qk = (q.unsqueeze(-2) * decayed).sum(-1).tril()
            kk = ((k.unsqueeze(-2) * decayed).sum(-1) * rate.unsqueeze(-1)).tril(-1)
            extra = torch.autograd.grad((qk, kk), (q, k, rate, prefix),
                                        (read("dAqk")[..., :n], read("dAkk")[..., :n]))
        yield sl, {name: read(name) + delta for name, delta in zip(("dq", "dk", "db", "dg"), extra)}


def measure(func, reference, names, records):
    def wrapper(**kw):
        # The intra kernel overwrites some of its adjoint inputs.
        expected = list(reference(kw))
        result = func(**kw)
        measured = dict(zip(names, result, strict=True))
        if "dAqk" in kw and reference is wy_reference:
            measured["dAqk"] = kw["dAqk"]
        rows = []
        for sl, tensors in expected:
            row = {}
            for name, tensor in tensors.items():
                key = "dAkk" if name == "dAkk_rounded_rhs" else name
                actual = measured[key][:, sl].transpose(1, 2)
                if key in ("dAkk", "dAqk"):
                    actual = actual[..., :tensor.size(-1)].tril(-1 if key == "dAkk" else 0)
                row[name] = errors(tensor, actual, 0.001, 0.05)
            rows.append(row)
        records.append(rows)
        return result

    return wrapper


def compensate_dakk(func):
    def wrapper(**kw):
        result = func(**kw)
        target = result[-1]
        for _, sl, read in blocks(kw):
            val, du, a = (read(name) for name in ("v_new", "dv", "A"))
            n = val.size(-2)
            dtype = kw["dv"].dtype
            inv = a[..., :n].tril().to(dtype)
            # Use the actual projected adjoint's FP32 accumulator as the split point.
            projected = torch.bmm(inv.flatten(0, 1).mT.contiguous(), du.to(dtype).flatten(0, 1),
                                  out_dtype=torch.float32)
            low = (projected - projected.to(dtype).float()).to(dtype)
            correction = torch.bmm(low, val.to(dtype).flatten(0, 1).mT.contiguous(),
                                   out_dtype=torch.float32)
            target[:, sl, :, :n].sub_(correction.reshape_as(a[..., :n]).tril(-1).transpose(1, 2))
        return result

    return wrapper


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compensate-dakk", action="store_true")
    opts = parser.parse_args()
    module = import_module("fla.ops.kda.chunk_bwd")
    with opts.output.open("x") as stream:
        for length in (33, 65, 129):
            for chunk in (32, 64):
                if opts.compensate_dakk:
                    for label in ("baseline", "compensated"):
                        original = module.chunk_kda_bwd_wy_dqkg
                        impl = compensate_dakk(original) if label == "compensated" else original
                        with patch.object(module, "chunk_kda_bwd_wy_dqkg", impl), TemporaryDirectory() as tmp:
                            row = case(length, chunk, torch.bfloat16, Path(tmp))
                        print(json.dumps(dict(length=length, chunk=chunk, variant=label, gradients=row["gradients"]),
                                         allow_nan=False), file=stream, flush=True)
                    continue
                wy, intra = [], []
                with patch.object(module, "chunk_kda_bwd_wy_dqkg", measure(module.chunk_kda_bwd_wy_dqkg,
                                  wy_reference, ("dq", "dk", "dv", "db", "dg", "dAkk"), wy)), patch.object(
                        module, "chunk_kda_bwd_intra", measure(module.chunk_kda_bwd_intra,
                                  intra_reference, ("dq", "dk", "db", "dg"), intra)):
                    with TemporaryDirectory() as tmp:
                        case(length, chunk, torch.bfloat16, Path(tmp))
                assert len(wy) == len(intra) == 3
                for mode, stage_wy, stage_intra in zip(("output", "state", "both"), wy, intra, strict=True):
                    print(json.dumps(dict(length=length, chunk=chunk, mode=mode, wy=stage_wy, intra=stage_intra),
                                     allow_nan=False), file=stream, flush=True)
