"""Isolate the two actual D32 DSA SDPA layouts. These are NOT training rates."""
import json
from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


def probe(layout, backend):
    torch.manual_seed(42)
    def tensor(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    if layout == "gather":
        # One standard block with 16 queries, 16 heads and 128 selected keys.
        q = tensor(1, 16, 16, 1, 128)
        k, v = (tensor(1, 16, 128, 16, 128).transpose(2, 3) for _ in range(2))
        bias = torch.zeros(1, 16, 1, 1, 128, device="cuda", dtype=q.dtype, requires_grad=True)
    else:
        q, k, v = (tensor(1, 2048, 16, 128).transpose(1, 2) for _ in range(3))
        pos = torch.arange(2048, device="cuda")
        dist = pos[:, None] - pos
        bias = torch.zeros(1, 1, 2048, 2048, device="cuda", dtype=q.dtype)
        bias.masked_fill_((dist < 0) | (dist >= 128), -torch.inf).requires_grad_()
    inputs = (q, k, v, bias)
    dy = torch.randn_like(q)

    def step():
        y = scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return y, *torch.autograd.grad(y, inputs, dy)

    with sdpa_kernel(getattr(SDPBackend, backend)) if backend != "AUTO" else nullcontext():
        results = step()
        if not all(t.isfinite().all() for t in results):
            raise FloatingPointError("nonfinite attention output or gradient")
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as trace:
            step()
            torch.cuda.synchronize()
        events = trace.events()
        ops = sorted({e.name for e in events if "scaled_dot_product" in e.name})
        kernels = sorted({e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA})
        match = {"MATH": "attention_math", "FLASH_ATTENTION": "flash_attention",
                 "EFFICIENT_ATTENTION": "efficient_attention", "CUDNN_ATTENTION": "cudnn_attention"}
        if backend != "AUTO" and not any(match[backend] in op for op in ops):
            raise AssertionError(f"Unexpected SDPA fallback: {ops}")
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(10):
            step()
        end.record()
        end.synchronize()
        return dict(status="observed" if kernels else "unverified", ops=ops, kernels=kernels,
                    forward_backward_ms=start.elapsed_time(end)/10)


if __name__ == "__main__":
    for layout in ("gather", "whole"):
        for backend in ("AUTO", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH", "CUDNN_ATTENTION"):
            try:
                row = probe(layout, backend)
            except torch.cuda.OutOfMemoryError:
                row = dict(status="OOM")
            except RuntimeError as exc:
                row = dict(status="error", message=str(exc)[:320])
            print(json.dumps(dict(layout=layout, backend=backend, **row)), flush=True)
