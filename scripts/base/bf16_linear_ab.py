"""Compare explicit and cached BF16 Linear weight casts on one CUDA device."""

import argparse
import json
import statistics
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanochat.common import COMPUTE_DTYPE
from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt import GPT
from nanochat.model.gpt_components import (
    Linear,
    bf16_linear_autocast_step,
    enable_bf16_linear_autocast,
)
from nanochat.model.gpt_optimizer import build_adamw_optimizer
from scripts.base.base_optimization_ab import _base_config, _make_shared_fixture


class WeightCasts(TorchDispatchMode):
    def __init__(self, model):
        self.weights = {m.weight.data_ptr() for m in model.modules() if isinstance(m, Linear)}
        self.count = 0
        self.forward_counts = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.ops.aten._to_copy.default
            and args[0].dtype == torch.float32
            and kwargs.get("dtype") == torch.bfloat16
            and args[0].data_ptr() in self.weights
        ):
            self.count += 1
            with torch.profiler.record_function("linear_weight_fp32_to_bf16"):
                return func(*args, **kwargs)
        return func(*args, **kwargs)


def run_variant(args, config, state, inputs, targets, *, cached):
    model = GPT(config).cuda()
    model.load_state_dict(state)
    if cached:
        enable_bf16_linear_autocast(model, loss_impl=args.loss_impl)
    optimizer = build_adamw_optimizer(model, lr=args.lr)
    forward = torch.compile(model) if args.compile else model

    def step(forward_model, casts=None):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        with bf16_linear_autocast_step("cuda") if cached else nullcontext():
            for x, y in zip(inputs, targets, strict=True):
                before_forward = casts.count if casts is not None else 0
                loss = forward_model(x, y, loss_impl=args.loss_impl, loss_chunk_size=args.loss_chunk_size)
                if casts is not None:
                    casts.forward_counts.append(casts.count - before_forward)
                (loss / args.accumulation).backward()
                losses.append(loss.detach())
        optimizer.step()
        return torch.stack(losses)

    for _ in range(args.warmup):
        step(forward)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings, losses = [], []
    for _ in range(args.iterations):
        started = time.perf_counter()
        loss = step(forward)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - started) * 1000)
        losses.append(loss.cpu())
    peak = torch.cuda.max_memory_allocated()
    gradients = {name: p.grad.cpu() for name, p in model.named_parameters() if p.grad is not None}
    parameters = {name: p.detach().cpu() for name, p in model.named_parameters()}
    if gradients.keys() != parameters.keys() or any(t.dtype != torch.float32 for t in gradients.values()):
        raise RuntimeError("Expected FP32 gradients for all model parameters")

    # Profile a separate eager step so instrumentation does not affect the
    # timing samples or change Dynamo's compiled graph.
    casts = WeightCasts(model)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as profile, casts:
        step(model, casts)
        torch.cuda.synchronize()
    cast_gpu_us = sum(
        event.device_time_total for event in profile.key_averages()
        if event.key == "linear_weight_fp32_to_bf16"
    )
    return {
        "median_step_ms": statistics.median(timings),
        "step_ms": timings,
        "peak_allocated_bytes": peak,
        "mean_loss": torch.stack(losses).mean().item(),
        "eager_linear_weight_casts_per_step": casts.count,
        "eager_linear_weight_casts_per_microbatch_forward": casts.forward_counts,
        "eager_linear_weight_cast_gpu_us_per_step": cast_gpu_us,
    }, {"loss": torch.stack(losses)}, gradients, parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-kv-head", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--tie-embedding", action="store_true")
    parser.add_argument("--loss-chunk-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--activation-checkpointing", choices=("none", "full"), default="none")
    parser.add_argument("--loss-impl", choices=("full", "chunked"), default="full")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.accumulation < 2 or args.iterations < 1 or args.warmup < 0:
        parser.error("require at least two microbatches, one measured step and nonnegative warmup")
    if not torch.cuda.is_available() or COMPUTE_DTYPE != torch.bfloat16:
        parser.error("this benchmark requires BF16 CUDA")
    config = replace(_base_config(args), activation_checkpointing_mode=args.activation_checkpointing)
    state, x, y = _make_shared_fixture(config, batch_size=args.batch_size * args.accumulation, seed=args.seed)
    inputs, targets = x.cuda().split(args.batch_size), y.cuda().split(args.batch_size)
    with attention_backend("sdpa"):
        a, *reference = run_variant(args, config, state, inputs, targets, cached=False)
        torch.cuda.empty_cache()
        b, *candidate = run_variant(args, config, state, inputs, targets, cached=True)

    atol, rtol = args.atol, args.rtol
    comparisons = {}
    for name, left, right in zip(("loss", "gradient", "parameter"), reference, candidate, strict=True):
        comparisons[name] = {
            "passed": all(torch.allclose(left[k], right[k], atol=atol, rtol=rtol) for k in left),
            "max_abs_diff": max((left[k] - right[k]).abs().max().item() for k in left),
        }
    forward_casts = b["eager_linear_weight_casts_per_microbatch_forward"]
    cache_verified = forward_casts[0] > 0 and all(count < forward_casts[0] for count in forward_casts[1:])
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "compile": args.compile,
        "seed": args.seed,
        "accumulation": args.accumulation,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "n_layer": args.n_layer,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_kv_head": args.n_kv_head,
        "vocab_size": args.vocab_size,
        "tie_embedding": args.tie_embedding,
        "activation_checkpointing": args.activation_checkpointing,
        "loss_impl": args.loss_impl,
        "loss_chunk_size": args.loss_chunk_size,
        "optimizer": "AdamW",
        "lr": args.lr,
        "warmup": args.warmup,
        "A": a,
        "B": b,
        "atol": atol,
        "rtol": rtol,
        "numerical_checks": comparisons,
        "eager_cache_verified": cache_verified,
    }
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
    return 0 if cache_verified and all(row["passed"] for row in comparisons.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
