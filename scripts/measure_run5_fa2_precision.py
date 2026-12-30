"""Compare real BF16 attention kernels to FP32 math on the same quantized QKV."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.bench_bf16_gradient_reference import metrics


def measure(length, generator):
    from flash_attn import flash_attn_func

    qkv = [torch.randn((1, length, heads, 64), device="cuda", generator=generator).bfloat16()
           for heads in (8, 2, 2)]
    cotangent = torch.randn(qkv[0].shape, device="cuda", generator=generator).bfloat16()

    def evaluate(dtype, kernel):
        q, k, v = (x.to(dtype).detach().requires_grad_() for x in qkv)
        y = kernel(q, k, v)
        return (y, *torch.autograd.grad(y, (q, k, v), cotangent.to(dtype)))

    def sdpa(backend, q, k, v):
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                  enable_gqa=True, is_causal=True).transpose(1, 2)

    reference = evaluate(torch.float32, lambda q, k, v: sdpa(SDPBackend.MATH, q, k, v))
    candidates = {
        "external-fa2": lambda q, k, v: flash_attn_func(q, k, v, causal=True, dropout_p=0),
        "sdpa-math": lambda q, k, v: sdpa(SDPBackend.MATH, q, k, v),
        "sdpa-flash": lambda q, k, v: sdpa(SDPBackend.FLASH_ATTENTION, q, k, v),
    }
    report = {}
    for name, kernel in candidates.items():
        results = evaluate(torch.bfloat16, kernel)
        report[name] = {key: metrics(actual, expected) for key, actual, expected in
                        zip(("forward", "dq", "dk", "dv"), results, reference, strict=True)}
    return dict(length=length, batch=1, query_heads=8, kv_heads=2, head_width=64, comparisons=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device="cuda").manual_seed(572)
    cases = [measure(length, generator) for length in (17, 65, 127, 128, 129, 257, 512, 1024)]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"reference": "FP32 SDPA Math with BF16-quantized inputs and upstream gradients",
                   "cases": cases}, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
