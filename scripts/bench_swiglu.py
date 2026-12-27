"""Standalone BF16 SwiGLU microbenchmark. No changes to model weights or optimizer layout."""
import argparse
import json
from statistics import median
import time

import torch
from torch.nn import functional as F

from nanochat.ffn import resolve_ffn_width, swiglu
from nanochat.gpt import GPTConfig, MLP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    if min(args.width, args.tokens, args.steps) < 1 or not torch.cuda.is_bf16_supported():
        parser.error("Positive shapes, steps and CUDA BF16 required")
    if torch._dynamo.config.disable:
        parser.error("Unset TORCH_COMPILE_DISABLE and TORCHDYNAMO_DISABLE for this benchmark")
    torch.manual_seed(42)
    hidden = resolve_ffn_width(args.width, "swiglu")
    layer = MLP(GPTConfig(n_embd=args.width, ffn_hidden_dim=hidden, ffn_activation="swiglu")).cuda()
    layer.fused_swiglu = False
    x = torch.randn(args.tokens, args.width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    inputs = (x, *layer.parameters())

    def combined(x):
        # Include the pack and cast on every call. The two FP32 leaf matrices stay separate.
        pair = torch.cat((layer.c_gate.weight, layer.c_fc.weight)).to(x.dtype)
        gate, up = F.linear(x, pair).chunk(2, dim=-1)
        return layer.c_proj(swiglu(gate, up))

    fused = torch.compile(swiglu, backend="inductor", fullgraph=True, dynamic=False)

    def activation(x):
        up = layer.c_fc(x)
        return layer.c_proj(fused(layer.c_gate(x), up))

    from nanochat.training_routes.swiglu import FusedSwiGLU

    def triton_activation(x):
        return layer.c_proj(FusedSwiGLU.apply(layer.c_gate(x), layer.c_fc(x)))

    arms = dict(torch_eager=layer, joint=combined, compiled_activation=activation,
                triton_activation=triton_activation,
                compiled=torch.compile(layer, backend="inductor", fullgraph=True, dynamic=False))

    def step(fn):
        y = fn(x)
        return y, *torch.autograd.grad(y, inputs, dy)

    def snapshot(fn):
        return [t.detach().float().cpu() for t in step(fn)]

    ref = snapshot(layer)
    fused_result = FusedSwiGLU.apply(layer.c_gate(x), layer.c_fc(x))
    if type(fused_result.grad_fn).__name__ != "FusedSwiGLUBackward":
        raise RuntimeError("Triton SwiGLU arm did not use the expected autograd function")
    del fused_result
    measurements = {name: [] for name in arms}
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          hidden=hidden, **vars(args))), flush=True)
    for name, fn in arms.items():
        start = time.perf_counter()
        current = snapshot(fn)
        first = time.perf_counter() - start
        errors = []
        for actual, expected in zip(current, ref, strict=True):
            if not torch.isfinite(actual).all() or not torch.isfinite(expected).all() or not expected.norm():
                raise FloatingPointError(name)
            errors.append(float((actual - expected).norm() / expected.norm()))
        if max(errors) > 0.02:
            raise ValueError(f"{name} failed BF16 comparison: {errors}")
        print(json.dumps(dict(arm=name, relative_l2=errors, first_seconds=first)), flush=True)
        for _ in range(5):
            step(fn)
    torch.cuda.synchronize()
    for _ in range(3):
        for name in (*arms, *reversed(arms)):
            torch.cuda.reset_peak_memory_stats()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.steps):
                step(arms[name])
            stop.record()
            stop.synchronize()
            measurements[name].append((start.elapsed_time(stop) / args.steps,
                                       torch.cuda.max_memory_allocated() / 2**20))
    for name, rows in measurements.items():
        print(json.dumps(dict(arm=name, median_ms=median(t for t, _ in rows),
                              peak_mib=max(m for _, m in rows), samples_ms=[t for t, _ in rows])))


if __name__ == "__main__":
    main()
