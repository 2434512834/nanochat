"""Profile one full GDN+QSA update after warmup; write raw operator totals."""

import json
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from torch.profiler import ProfilerActivity, profile

from scripts.bench_attention import build_case


def profile_update(model, tokens, *, profile_memory=False):
    """Measure the sixth full optimizer update on the same 2,048-token window."""
    optimizer = mixed_optimizer(model, lr=3e-4)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = model(tokens[:, :2048], targets=tokens[:, 1:2049])
        loss.backward()
        optimizer.step()
        return loss

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=profile_memory) as prof:
        loss = step()
        torch.cuda.synchronize()
    return loss, prof


def run(optimized):
    model, tokens, _, _ = build_case("gdn+qsa", 2048)
    for layer in model.transformer.h:
        layer.attn.full_sequence_backend = "fla" if optimized else None
        layer.attn.local_4060_kernels = optimized
    loss, prof = profile_update(model, tokens)
    events = prof.events()
    kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    ops = sorted(
        (
            dict(name=e.key, count=e.count, cpu_self_us=e.self_cpu_time_total, cuda_self_us=e.self_device_time_total)
            for e in prof.key_averages()
        ),
        key=lambda x: x["cuda_self_us"],
        reverse=True,
    )
    return dict(
        optimized=optimized,
        loss=float(loss.detach()),
        kernel_launches=len(kernels),
        cuda_kernel_total_ms=sum(e.self_device_time_total for e in kernels) / 1000,
        operators=ops[:40],
        kernels_top=[
            dict(name=e.name, duration_us=e.self_device_time_total)
            for e in sorted(kernels, key=lambda x: x.self_device_time_total, reverse=True)[:20]
        ],
    )


if __name__ == "__main__":
    root = Path("outputs/performance_audit")
    root.mkdir(parents=True, exist_ok=True)
    for optimized in (False, True):
        result = run(optimized)
        (root / ("profile_optimized.json" if optimized else "profile_default.json")).write_text(
            json.dumps(result, indent=2)
        )
        print(optimized, result["kernel_launches"], result["cuda_kernel_total_ms"], flush=True)
