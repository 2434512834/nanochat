"""Measure matched GPT training steps with explicitly forced attention backends."""

import argparse
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from nanochat.model.flash_attention import (
    attention_backend,
    available_attention_backends,
    trace_attention_dispatch,
)
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.report_artifacts import atomic_write_json
from tasks.runtime_bench import parse_backend_list


def benchmark_backend(config, inputs, targets, *, backend, warmup, steps, seed):
    device = inputs.device
    torch.manual_seed(seed)
    model = GPT(config).to(device)
    model.init_weights()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, targets)
        loss.backward()
        optimizer.step()
        return loss.detach()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with attention_backend(backend), trace_attention_dispatch() as routes:
        first = train_step()
        for _ in range(warmup - 1):
            train_step()
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        durations = []
        for _ in range(steps):
            start = perf_counter()
            last = train_step()
            sync()
            durations.append(perf_counter() - start)
        initial_loss, final_loss = float(first), float(last)
        if not all(map(math.isfinite, (initial_loss, final_loss))):
            raise RuntimeError(f"{backend} produced a non-finite training loss")
    return {
        "dispatch_routes": sorted(routes),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "median_step_seconds": median(durations),
        "tokens_per_second": inputs.numel() * steps / sum(durations),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda" else None,
        "compute_dtype": str(model.compute_dtype),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--attention-backends", default="sdpa,fa2,fa3")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-len", type=int, default=512)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--query-heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.sequence_len, args.warmup, args.steps, args.repeats) < 1:
        parser.error("batch size, sequence length, warmup, steps and repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    try:
        backends = parse_backend_list(args.attention_backends)
    except ValueError as exc:
        parser.error(str(exc))
    if "auto" in backends:
        parser.error("choose explicit backends for the training comparison")
    device = torch.device(args.device)
    config = GPTConfig(
        sequence_len=args.sequence_len, vocab_size=args.vocab_size,
        n_layer=args.layers, n_head=args.query_heads, n_kv_head=args.kv_heads,
        n_embd=args.query_heads * args.head_dim,
    )
    try:
        config.validate()
    except ValueError as exc:
        parser.error(str(exc))
    generator = torch.Generator().manual_seed(args.seed)
    tokens = torch.randint(
        config.vocab_size, (args.batch_size, args.sequence_len + 1), generator=generator,
    ).to(device)
    inputs, targets = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    available = set(available_attention_backends())
    rows = {}
    for backend in backends:
        if backend not in available or (device.type == "cpu" and backend != "sdpa"):
            rows[backend] = {"status": "unavailable"}
        else:
            rows[backend] = {"status": "ok", "runs": []}
    for repeat in range(args.repeats):
        for backend in (backends if repeat % 2 == 0 else reversed(backends)):
            row = rows[backend]
            if row["status"] == "ok":
                row["runs"].append(benchmark_backend(
                    config, inputs, targets, backend=backend,
                    warmup=args.warmup, steps=args.steps, seed=args.seed,
                ))
    for row in rows.values():
        if row["status"] == "ok":
            row["median_tokens_per_second"] = median(run["tokens_per_second"] for run in row["runs"])
    atomic_write_json(args.output, {
        "schema": "nanochat.training_attention_benchmark.v1",
        "workload": "synthetic_gqa_gpt_forward_backward_adamw",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "config": vars(config),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "warmup_steps": args.warmup,
        "measured_steps": args.steps,
        "repeats": args.repeats,
        "backends": rows,
    }, pretty=True)
    return 0 if any(row["status"] == "ok" for row in rows.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
