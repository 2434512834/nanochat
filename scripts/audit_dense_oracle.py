"""Independent dense softmax reference and forced CUDA backend comparisons."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.audit_attention_consistency import errors


def dense(q, k, v, positions, window=None):
    ratio = q.size(2) // k.size(2)
    k, v = (x.repeat_interleave(ratio, 2).transpose(1, 2) for x in (k, v))
    score = q[:, positions].transpose(1, 2) @ k.transpose(-1, -2) * q.size(-1) ** -0.5
    distance = positions[:, None] - torch.arange(k.size(-2), device=q.device)
    visible = distance >= 0
    if window is not None:
        visible &= distance <= window
    prob = score.masked_fill(~visible, -torch.inf).softmax(-1)
    return (prob @ v).transpose(1, 2)


def case(length, index):
    from flash_attn import flash_attn_func

    heads, kv, batch, dim = 4, (4, 2, 1)[index % 3], (1, 2, 4)[index % 3], (32, 64, 96)[index % 3]
    rng = torch.Generator(device="cuda").manual_seed(531)

    def random(h):
        return torch.randn((batch, length, h, dim * 2), device="cuda", generator=rng)[..., ::2]

    originals = [random(h) for h in (heads, kv, kv)]
    # Preserve a noncontiguous token/head layout with contiguous innermost dimension.
    inputs = [x.bfloat16().transpose(1, 2).contiguous().transpose(1, 2) for x in originals]
    pos = (
        torch.arange(length, device="cuda")
        if length <= 129
        else torch.tensor([0, 1, 31, 32, length // 2, length - 2, length - 1], device="cuda")
    )
    dy = torch.randn((batch, len(pos), heads, dim), generator=rng, device="cuda").bfloat16()
    for window in (None, 31):
        reference = None
        for mode, dtype in (
            ("oracle", torch.float64),
            ("prequantization", torch.float64),
            ("rounded_output", torch.bfloat16),
            ("dense32", torch.float32),
            ("math32", torch.float32),
            ("math_bf16", torch.bfloat16),
            ("torch_flash", torch.bfloat16),
            ("fa2", torch.bfloat16),
        ):
            if mode == "rounded_output":
                yield dict(
                    length=length,
                    mode=mode,
                    window=window,
                    output=errors(reference[0], reference[0].bfloat16(), 0.03, 0.02),
                )
                continue
            if mode == "torch_flash" and window is not None:
                yield dict(
                    length=length,
                    mode=mode,
                    window=window,
                    status="UNSUPPORTED",
                    reason="No window argument on SDPA Flash",
                )
                continue
            leaves = [
                x.to(dtype).detach().requires_grad_()
                for x in (originals if mode == "prequantization" else inputs)
            ]
            q, k, v = leaves
            if mode in ("oracle", "prequantization", "dense32"):
                o = dense(q, k, v, pos, window)
            elif mode == "fa2":
                o = flash_attn_func(
                    q, k, v, causal=True, window_size=(-1, -1) if window is None else (window, 0)
                )[:, pos]
            else:
                backend = SDPBackend.FLASH_ATTENTION if mode == "torch_flash" else SDPBackend.MATH
                with sdpa_kernel(backend):
                    if mode == "torch_flash":
                        o = F.scaled_dot_product_attention(
                            *(t.transpose(1, 2) for t in leaves), is_causal=True, enable_gqa=heads != kv
                        ).transpose(1, 2)[:, pos]
                    else:
                        delta = pos[:, None] - torch.arange(length, device="cuda")
                        mask = delta >= 0 if window is None else (delta >= 0) & (delta <= window)
                        o = F.scaled_dot_product_attention(
                            q[:, pos].transpose(1, 2),
                            k.transpose(1, 2),
                            v.transpose(1, 2),
                            attn_mask=mask,
                            enable_gqa=heads != kv,
                        ).transpose(1, 2)
            values = (o, *torch.autograd.grad(o, leaves, dy.to(dtype)))
            if mode == "oracle":
                reference = values
                continue
            yield dict(
                length=length,
                batch=batch,
                heads=heads,
                kv=kv,
                dim=dim,
                window=window,
                mode=mode,
                positions=pos.tolist(),
                stride=inputs[0].stride(),
                **{
                    n: errors(a, b, 0.03 if i == 0 else 0.001, 0.02 if i == 0 else 0.05)
                    for i, (n, a, b) in enumerate(zip(("output", "dq", "dk", "dv"), reference, values))
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.output.open("x") as f:
        for i, n in enumerate((31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1024, 4096, 12288)):
            for row in case(n, i):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
