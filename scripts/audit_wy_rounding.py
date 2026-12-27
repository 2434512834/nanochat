"""Replay FLA's WY value transform on captured factors, varying one rounding site."""

import json
from pathlib import Path
import torch
from scripts.audit_attention_consistency import errors
from scripts.audit_kda_internals import intermediates


def run(chunk):
    rng = torch.Generator(device="cuda").manual_seed(211)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device="cuda")

    shape = (1, 65, 2, 32)
    q, k = (torch.nn.functional.normalize(rand(*shape), dim=-1).bfloat16() for _ in range(2))
    v = rand(*shape).bfloat16()
    g = -rand(*shape).sigmoid() * torch.tensor([0.002, 0.8], device="cuda")[None, None, :, None]
    beta = rand(*shape[:-1]).sigmoid()
    state = rand(1, 2, 32, 32) * 0.03
    _, observed = intermediates(q, k, v, g, beta, state, chunk)
    sl = slice(0, chunk)
    key = k[:, sl].double().transpose(1, 2)
    prefix = g[:, sl].double().transpose(1, 2).cumsum(-2)
    weights = beta[:, sl].double().transpose(1, 2).unsqueeze(-1)
    rhs = v[:, sl].double().transpose(1, 2) * weights
    gram = (
        key.unsqueeze(-2) * key.unsqueeze(-3) * (prefix.unsqueeze(-2) - prefix.unsqueeze(-3)).clamp(max=0).exp()
    ).sum(-1)
    eye = torch.eye(chunk, device="cuda", dtype=torch.float64).expand_as(gram)
    exact = torch.linalg.solve_triangular(eye + (weights * gram).tril(-1), eye, upper=False, unitriangular=True)
    stored = observed["Akk"][:, sl, :, :chunk].cuda().transpose(1, 2).tril().double()
    measured = observed["u"][:, sl].cuda().transpose(1, 2)
    reference = exact @ rhs

    def bf(x):
        return x.bfloat16().double()

    reconstructed = bf(bf(stored) @ bf(rhs))
    a = stored.bfloat16().flatten(0, 1).contiguous()
    hi = rhs.bfloat16().flatten(0, 1).contiguous()
    lo = (rhs - bf(rhs)).bfloat16().flatten(0, 1).contiguous()
    prod = torch.bmm(a, hi, out_dtype=torch.float32)
    corrected = prod + torch.bmm(a, lo, out_dtype=torch.float32)
    variants = dict(
        production=measured,
        reconstructed=reconstructed,
        remove_rhs_round=bf(bf(stored) @ rhs),
        remove_final_round=bf(stored) @ bf(rhs),
        exact_inverse_only=bf(bf(exact) @ bf(rhs)),
        final_round_only=bf(reference),
        fp32_accum=(stored.float() @ rhs.float()).bfloat16(),
        bf16_dot=prod.reshape_as(rhs).bfloat16(),
        bf16_residual_dot=corrected.reshape_as(rhs).bfloat16(),
    )
    return dict(
        chunk=chunk,
        metrics={k: errors(reference, t, 0.001, 0.05) for k, t in variants.items()},
        reconstruction=errors(measured, reconstructed, 0, 0),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.output.open("x") as f:
        for chunk in (32, 64):
            print(json.dumps(run(chunk)), file=f)
