"""Profiler evidence for the CPU SDPA kernels used by training."""

from dataclasses import replace
from functools import lru_cache

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

from nanochat.flash_attention import SDPA, flash_attn_func


def attention_probe(heads, kv_heads, head_dim, length, *, route="reference", dtype=torch.float32, layout="causal"):
    generator = torch.Generator().manual_seed(4831)
    with torch.inference_mode(False), torch.enable_grad():
        inputs = tuple(torch.randn(1, length, count, head_dim, generator=generator, dtype=dtype)
                       for count in (heads, kv_heads, kv_heads))
        upstream = torch.randn(inputs[0].shape, generator=generator, dtype=dtype)
        documents = (torch.arange(length).unsqueeze(0) // max(1, length // 3) if layout == "packed" else None)
        window = (min(length // 3, 64), 0) if layout in ("window", "packed") else (-1, -1)

        def run(backend, compute):
            q, k, v = (value.to(compute).detach().requires_grad_() for value in inputs)
            out = flash_attn_func(q, k, v, causal=True, window_size=window, document_ids=documents, backend=backend)
            grads = torch.autograd.grad(out, (q, k, v), upstream.to(compute))
            return (out, *grads)

        with sdpa_kernel(SDPBackend.MATH):
            reference = run(SDPA, torch.float64)
        with profile(activities=[ProfilerActivity.CPU]) as events:
            result = run(replace(SDPA, cpu_attention=route), dtype)

    errors = {
        name: float((actual.detach().double() - expected.detach()).norm() / expected.detach().norm().clamp_min(1e-30))
        for name, actual, expected in zip(("output", "dq", "dk", "dv"), result, reference)
    }
    return {
        "layout": layout, "route": route, "heads": heads, "kv_heads": kv_heads,
        "head_dim": head_dim, "length": length, "dtype": str(dtype), "relative_l2": errors,
        "finite": all(bool(torch.isfinite(value).all()) for value in result),
        "kernels": {event.key: event.self_cpu_time_total for event in events.key_averages()
                    if "attention" in event.key.lower() or "repeat_interleave" in event.key.lower()},
    }


@lru_cache(maxsize=8)
def admit_native_attention(heads, kv_heads, head_dim):
    from .runtime import admit_native_bf16

    admit_native_bf16()
    for layout in ("causal", "window", "packed"):
        evidence = attention_probe(heads, kv_heads, head_dim, 64, route="native-bf16",
                                   dtype=torch.bfloat16, layout=layout)
        flash = "aten::_scaled_dot_product_flash_attention_for_cpu"
        if (not evidence["finite"] or max(evidence["relative_l2"].values()) > 0.01
                or flash not in evidence["kernels"] or f"{flash}_backward" not in evidence["kernels"]):
            raise RuntimeError(f"Native CPU BF16 SDPA failed its {layout} FP64 or kernel preflight")
