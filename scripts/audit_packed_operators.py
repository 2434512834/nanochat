"""Exercise native packed kernels against two independently masked documents."""

import argparse
import json
from pathlib import Path
import torch
from nanochat.attention.dense import apply_rotary_emb
from nanochat.attention.fa2_train import packed_fa2
from scripts.audit_dense_oracle import dense
from scripts.audit_delta_frontend import conv
from scripts.audit_attention_consistency import errors


def attention():
    for kv in (4, 2, 1):
        for rotary in (32, 64):
            torch.manual_seed(219)
            x = [torch.randn(1, 65, h, 64, device="cuda").bfloat16().requires_grad_() for h in (4, kv, kv)]
            theta = torch.arange(65, device="cuda")[:, None] * torch.linspace(
                0.001, 0.4, rotary // 2, device="cuda"
            )
            cos, sin = [t.bfloat16()[None, :, None, :] for t in (theta.cos(), theta.sin())]
            q, k = [torch.cat((apply_rotary_emb(t[..., :rotary], cos, sin), t[..., rotary:]), -1) for t in x[:2]]
            offsets = torch.tensor([0, 31, 65], device="cuda", dtype=torch.int32)
            v = x[2]
            upstream = torch.randn_like(q)
            upstream[:, :31] = 0
            out = packed_fa2(q, k, v, offsets, (-1, 0))
            reference = []
            for a, b in ((0, 31), (31, 65)):
                reference.append(
                    dense(*(t[:, a:b].double() for t in (q, k, v)), torch.arange(b - a, device="cuda"))
                )
            oracle = torch.cat(reference, 1)
            # Compare at the Q/K/V boundary after the same rotation and dtype conversion.
            ins = (q, k, v)
            dref = torch.autograd.grad(oracle, ins, upstream.double(), retain_graph=True)
            df = torch.autograd.grad(out, ins, upstream, retain_graph=True)
            drop = []
            for _ in range(2):
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(413)
                    drop.append(packed_fa2(q, k, v, offsets, (-1, 0), 0.125, deterministic=True))
            yield dict(
                kind="packed_fa2",
                kv=kv,
                rotary=rotary,
                out=errors(oracle, out, 0.03, 0.02),
                grad=[errors(a, b, 0.001, 0.05) for a, b in zip(dref, df)],
                previous_document_gradient=[g[:, :31].abs().max().item() for g in df],
                repeated_dropout=torch.equal(*drop),
            )


def convolution():
    from fla.modules.causal_conv1d import causal_conv1d

    torch.manual_seed(221)
    x, w, b, h = [
        torch.randn(s, device="cuda").bfloat16().requires_grad_()
        for s in ((1, 65, 32), (32, 4), (32,), (2, 32, 4))
    ]
    offsets = torch.tensor([0, 31, 65], device="cuda", dtype=torch.long)
    y, last = causal_conv1d(
        x, weight=w, bias=b, initial_state=h, output_final_state=True, activation="silu", cu_seqlens=offsets
    )
    ref = [
        conv([t.double() for t in (x[:, a:z], w, b, h[i : i + 1])], "oracle")
        for i, (a, z) in enumerate(((0, 31), (31, 65)))
    ]
    expected = torch.cat([r[0] for r in ref], 1), torch.cat([r[1] for r in ref])
    dy, ds = torch.randn_like(y), torch.randn_like(last)
    dy[:, :31] = 0
    ds[0] = 0
    df = torch.autograd.grad((y, last), (x, w, b, h), (dy, ds))
    dr = torch.autograd.grad(expected, (x, w, b, h), (dy.double(), ds.double()))
    yield dict(
        kind="packed_conv",
        out=errors(expected[0], y, 0.03, 0.02),
        final=errors(expected[1], last, 0.03, 0.02),
        grad=[errors(a, b, 0.001, 0.05) for a, b in zip(dr, df)],
        previous_document_dx=df[0][:, :31].abs().max().item(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    with args.output.open("x") as f:
        for calc in (attention, convolution):
            for row in calc():
                print(json.dumps(row), file=f, flush=True)
