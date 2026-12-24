"""Fail-closed CUDA verification of an explicitly selected external attention kernel."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.flash_attention import (
    SDPA, flash_attn_func, preflight_attention_backend, resolve_attention_backend,
)


def verify(name, seed=42):
    if name not in ("fa2", "fa3"):
        raise ValueError("Expected an external fa2 or fa3 implementation")
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    report = dict(requested=name, gpu=torch.cuda.get_device_name(device), seed=seed,
                  torch=str(torch.__version__), cuda=torch.version.cuda, dtype=str(dtype))
    backend = resolve_attention_backend(device, dtype, 64, name, report=report)
    if backend.name != name or backend.implementation is None:
        raise RuntimeError("The requested external kernel was not selected")
    report["selected"] = backend.name
    preflight_attention_backend(backend, device, dtype, 64, 4, 2, [(128, 0), (16, 0)],
                                batch_size=2, sequence_len=128, report=report)
    generator = torch.Generator(device=device).manual_seed(seed)
    comparisons = []
    for heads, left in ((4, 128), (2, 16)):
        data = [torch.randn((2, 128, n, 64), device=device, dtype=dtype, generator=generator)
                for n in (4, heads, heads, 4)]

        def run(impl, precision):
            inputs = [x.to(precision).detach().requires_grad_() for x in data[:3]]
            y = flash_attn_func(*inputs, causal=True, window_size=(left, 0), backend=impl)
            return (y.detach(), *torch.autograd.grad(y, inputs, data[3].to(precision)))

        actual = run(backend, dtype)
        with sdpa_kernel(SDPBackend.MATH):
            expected = run(SDPA, torch.float32)
        errors = {}
        for key, got, ref in zip(("output", "dq", "dk", "dv"), actual, expected, strict=True):
            if not torch.isfinite(got).all() or not torch.isfinite(ref).all():
                raise RuntimeError(f"Nonfinite {key}")
            tolerance = 0.01 if key == "output" else 0.05
            torch.testing.assert_close(got.float(), ref, atol=tolerance, rtol=tolerance)
            errors[key] = (got.float() - ref).abs().max().item()
        comparisons.append(dict(kv_heads=heads, left=left, max_abs_error=errors))
    report.update(reference="float32 SDPA math", comparisons=comparisons, status="passed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fa2", "fa3"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as file:
        try:
            result = verify(args.backend)
        except Exception as exc:
            json.dump(dict(requested=args.backend, status="failed", error=str(exc)), file)
            raise
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
