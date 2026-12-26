"""CUDA event and profiler measurements on a real local Qwen projection."""

import argparse
import json
import platform
import time
from pathlib import Path
import torch
from safetensors import safe_open
from nanochat.quantization import capabilities
from nanochat.quantization.codec import encode
from nanochat.quantization.qwen import config
from nanochat.quantization.linear import Packed


def environment():
    report = capabilities("cuda")
    report.update(
        python=platform.python_version(),
        bf16=torch.cuda.is_bf16_supported(),
        memory=torch.cuda.mem_get_info(),
    )
    try:
        import flash_attn

        q = torch.randn(1, 32, 4, 128, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(2, 1, 32, 2, 128, device="cuda", dtype=torch.bfloat16)
        y = flash_attn.flash_attn_func(q, k, v, causal=True)
        report["flash_attn"] = [flash_attn.__version__, bool(torch.isfinite(y).all())]
    except (ImportError, RuntimeError) as e:
        report["flash_attn"] = str(e)
    return report


def bench(fn, x):
    for _ in range(10):
        fn(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(100):
        fn(x)
    b.record()
    b.synchronize()
    return dict(
        us=a.elapsed_time(b) * 10,
        extra_bytes=torch.cuda.max_memory_allocated() - before,
    )


def trace(fn, x):
    from torch.profiler import profile, ProfilerActivity

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            fn(x)
        torch.cuda.synchronize()
    return sorted(
        [
            dict(
                name=e.key,
                calls=e.count,
                cpu_us=e.self_cpu_time_total,
                gpu_us=e.self_device_time_total,
            )
            for e in prof.key_averages()
        ],
        key=lambda e: -e["gpu_us"],
    )[:15]


def graph(fn, x):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            expected = fn(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(x)
    graph.replay()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    return bench(lambda _: graph.replay(), x)


@torch.inference_mode()
def profile_layer(weight):
    torch.manual_seed(42)
    report = {}
    for mode in ("bf16", "w4", "fused", "native"):
        if mode == "bf16":

            def op(x):
                return torch.nn.functional.linear(x, weight)
        else:
            c = config(mode, 32)
            op = Packed(c, weight.size(1), encode(weight, c)).eval()
        for prepared in [False, True] if mode in ("native", "fused") else [False]:
            if prepared:
                op.prepare_decode()
            for m in (1, 128):
                torch.manual_seed(42)
                x = torch.randn(
                    m, weight.size(1), dtype=weight.dtype, device=weight.device
                )
                item = bench(op, x)
                report[f"{mode}-{int(prepared)}-{m}"] = item
                if m == 1:
                    item["profile"] = trace(op, x)
                    if mode == "fused":
                        item["capture"] = graph(op, x)
                        try:
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            compiled = torch.compile(op, fullgraph=True)
                            first = compiled(x)
                            torch.cuda.synchronize()
                            item["compile_first_s"] = time.perf_counter() - start
                            torch.testing.assert_close(first, op(x), rtol=0, atol=0)
                            item["compiled"] = bench(compiled, x)
                        except (RuntimeError, AssertionError, ValueError) as e:
                            item["compile_error"] = str(e)[:500]
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    name = "model.layers.0.self_attn.q_proj.weight"
    index = args.model / "model.safetensors.index.json"
    path = (
        json.loads(index.read_text())["weight_map"][name]
        if index.exists()
        else "model.safetensors"
    )
    with safe_open(str(args.model / path), framework="pt", device="cpu") as f:
        weight = f.get_tensor(name).cuda()
    results = dict(
        env=environment(),
        weight=name,
        shape=list(weight.shape),
        measurements=profile_layer(weight),
    )
    with args.output.open("x") as out:
        json.dump(results, out, indent=2)
