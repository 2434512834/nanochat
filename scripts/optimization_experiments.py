"""Plan and preflight small, fixed-budget nanochat architecture experiments.

Run ``python -m scripts.optimization_experiments`` from WSL. The static report uses meta tensors and does not
predict peak VRAM; ``--gpu-preflight`` runs one complete optimizer step on the
target GPU with the selected training shape and backend.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, fields
from fractions import Fraction
from pathlib import Path

import torch

from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import GPT, GPTConfig


GQA_KV_HEADS = {"gqa-2": 2, "gqa-4": 4}
MAX_CANDIDATES = 9  # baseline plus at most eight nearby configurations


def parse_candidate(value: str) -> tuple[int, int, int]:
    """Parse depth:aspect_ratio:head_dim without silently rounding inputs."""
    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError("candidate must be DEPTH:ASPECT_RATIO:HEAD_DIM")
    try:
        result = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise ValueError("candidate dimensions must be integers") from exc
    if any(dimension <= 0 for dimension in result):
        raise ValueError("candidate dimensions must be positive")
    return result


def resolve_ffn_hidden_dim(n_embd: int, ratio: Fraction, align: int) -> int:
    """Match Base's float CLI expansion and round up to the saved alignment."""
    if n_embd <= 0 or ratio <= 0 or align <= 0:
        raise ValueError("n_embd, FFN ratio and alignment must be positive")
    return math.ceil(n_embd * float(ratio) / align) * align


def build_candidate(
    depth: int, aspect_ratio: int, head_dim: int, *, vocab_size: int,
    sequence_len: int, attention: str, window_pattern: str,
    ffn_ratio: Fraction, ffn_align: int,
    long_window: int | None = None, short_window: int | None = None,
    embedding_precision: str = "A",
) -> tuple[GPTConfig, dict]:
    if min(depth, aspect_ratio, head_dim, vocab_size, sequence_len) <= 0:
        raise ValueError("all model dimensions must be positive")
    if head_dim > 256:
        raise ValueError("head_dim must be at most 256 for the attention backends")
    if head_dim % 2:
        raise ValueError("head_dim must be even for RoPE")
    if sequence_len < 2:
        raise ValueError("training sequence_len must be at least 2")
    if attention not in ("mha", *GQA_KV_HEADS):
        raise ValueError(f"unknown attention mode: {attention}")
    if not window_pattern or any(char not in "SLsl" for char in window_pattern):
        raise ValueError("window_pattern must contain only S and L")
    if embedding_precision not in ("A", "B", "C"):
        raise ValueError("embedding_precision must be A, B, or C")

    n_embd = ((depth * aspect_ratio + head_dim - 1) // head_dim) * head_dim
    if n_embd < 24:
        raise ValueError("n_embd must be at least 24 for the Smear projection")
    n_head = n_embd // head_dim
    n_kv_head = GQA_KV_HEADS.get(attention, n_head)
    if n_kv_head > n_head or n_head % n_kv_head:
        raise ValueError(
            f"{attention} requires KV heads to divide the {n_head} query heads"
        )
    ffn_hidden_dim = resolve_ffn_hidden_dim(n_embd, ffn_ratio, ffn_align)
    config_kwargs = dict(
        sequence_len=sequence_len, vocab_size=vocab_size, n_layer=depth,
        n_head=n_head, n_kv_head=n_kv_head, n_embd=n_embd,
        window_pattern=window_pattern,
    )
    config_fields = {field.name for field in fields(GPTConfig)}
    if "ffn_hidden_dim" in config_fields:
        config_kwargs["ffn_hidden_dim"] = ffn_hidden_dim
    elif ffn_hidden_dim != 4 * n_embd:
        raise RuntimeError("GPTConfig does not yet support non-default FFN width")
    for name, value in (("long_window", long_window), ("short_window", short_window),
                        ("embedding_precision", embedding_precision)):
        if name in config_fields:
            config_kwargs[name] = value
        elif value is not None and value != "A":
            raise RuntimeError(f"GPTConfig does not yet support {name}")
    config = GPTConfig(**config_kwargs)
    with torch.device("meta"):
        model = GPT(config)
    params = model.num_scaling_params()
    muon_shape_lr_multipliers = {
        f"{rows}x{cols}": max(1.0, rows / cols) ** 0.5
        for rows, cols in sorted({tuple(p.shape) for p in model.transformer.h.parameters()})
    }
    report = {
        "requested": {"depth": depth, "aspect_ratio": aspect_ratio,
                      "head_dim": head_dim, "attention": attention,
                      "ffn_ratio": str(ffn_ratio), "ffn_align": ffn_align},
        "actual": {"n_embd": n_embd, "n_head": n_head, "n_kv_head": n_kv_head,
                   "head_dim": head_dim, "ffn_hidden_dim": ffn_hidden_dim,
                   "window_sizes": model.window_sizes},
        "parameters": params,
        "training_flops_per_token_estimate": model.estimate_flops(),
        "kv_bytes_per_token": model.kv_bytes_per_token(),
        "optimizer_lr_multipliers": {
            "adamw_model_width": (n_embd / 768) ** -0.5,
            "muon_by_matrix_shape": muon_shape_lr_multipliers,
        },
        "optimizer_schedule_manifest": {
            "base_weight_decay_rule":
                "cli_weight_decay * sqrt(effective_total_batch_size / 524288) * "
                "(D_REF / target_tokens)",
            "required_for_fair_comparison": [
                "effective_total_batch_size and gradient_accumulation_steps",
                "target_tokens, D_REF, and actual weight_decay_scaled",
                "effective AdamW and shape-specific Muon learning rates",
                "frozen num_iterations, warmup, warmdown, evaluation, and save schedule",
                "model seed and exact training data order",
            ],
            "note": "Base derives weight decay and schedule from candidate-specific parameter counts; "
                    "record their realized values before comparing quality.",
        },
        "compute_dtype": str(COMPUTE_DTYPE),
        "model_config": asdict(config),
    }
    return config, report


def optimizer_storage_report(optimizer: torch.optim.Optimizer) -> dict:
    """Report actual parameter and initialized optimizer-state storage by group."""
    groups = []
    total_state_bytes = 0
    total_parameter_bytes = 0
    for index, group in enumerate(optimizer.param_groups):
        parameter_dtypes: dict[str, int] = {}
        state_dtypes: dict[str, int] = {}
        parameter_bytes = 0
        state_bytes = 0
        for param in group["params"]:
            size = param.numel() * param.element_size()
            parameter_bytes += size
            dtype = str(param.dtype)
            parameter_dtypes[dtype] = parameter_dtypes.get(dtype, 0) + size
            for value in optimizer.state[param].values():
                if not isinstance(value, torch.Tensor):
                    continue
                size = value.numel() * value.element_size()
                state_bytes += size
                dtype = str(value.dtype)
                state_dtypes[dtype] = state_dtypes.get(dtype, 0) + size
        total_parameter_bytes += parameter_bytes
        total_state_bytes += state_bytes
        groups.append({
            "index": index,
            "kind": group.get("kind", type(optimizer).__name__),
            "state_dtype_policy": group.get("state_dtype", "param"),
            "parameter_bytes": parameter_bytes,
            "parameter_dtype_bytes": parameter_dtypes,
            "state_bytes": state_bytes,
            "state_dtype_bytes": state_dtypes,
        })
    return {
        "parameter_bytes": total_parameter_bytes,
        "optimizer_state_bytes": total_state_bytes,
        "groups": groups,
    }


def gpu_preflight(config: GPTConfig, *, batch_size: int, grad_accum_steps: int,
                  attention_backend: str, compile_model: bool,
                  model_seed: int = 42) -> dict:
    """Measure a real forward/backward/optimizer update, including state creation.

    Synthetic tokens suffice for shape and peak-memory admission. The result is
    not a quality or production-throughput benchmark.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("GPU preflight requires CUDA in the WSL environment")
    if batch_size <= 0 or grad_accum_steps <= 0:
        raise ValueError("batch_size and grad_accum_steps must be positive")
    if model_seed < 0:
        raise ValueError("model_seed must be nonnegative")
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed(model_seed)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    backend = model.configure_attention_backend("cuda", attention_backend)
    optimizer = model.setup_optimizer()
    scaler = torch.amp.GradScaler("cuda") if COMPUTE_DTYPE == torch.float16 else None
    train_model = torch.compile(model, dynamic=False) if compile_model else model
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    valid_targets = batch_size * config.sequence_len * grad_accum_steps
    for _ in range(grad_accum_steps):
        x = torch.randint(config.vocab_size, (batch_size, config.sequence_len), device="cuda")
        y = torch.randint(config.vocab_size, (batch_size, config.sequence_len), device="cuda")
        loss_sum = train_model(x, y, loss_reduction="sum")
        normalized_loss = loss_sum / valid_targets
        (scaler.scale(normalized_loss) if scaler is not None else normalized_loss).backward()
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    result = {
        "attention_backend": backend,
        "compile_model": compile_model,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "first_step_seconds_including_compile": time.perf_counter() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu_name": torch.cuda.get_device_name(),
        "model_seed": model_seed,
        "optimizer_storage": optimizer_storage_report(optimizer),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--aspect-ratio", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--candidate", action="append", default=[],
                        help="Extra DEPTH:ASPECT_RATIO:HEAD_DIM; baseline is automatic")
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--sequence-len", type=int, required=True)
    parser.add_argument("--attention", choices=("mha", *GQA_KV_HEADS), default="gqa-2")
    parser.add_argument("--window-pattern", default="SSSL")
    parser.add_argument("--long-window", type=int)
    parser.add_argument("--short-window", type=int)
    parser.add_argument("--ffn-ratio", type=Fraction, default=Fraction(4, 1))
    parser.add_argument("--ffn-align", type=int, default=128)
    parser.add_argument("--embedding-precision", choices=("A", "B", "C"), default="A")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--data-shuffle-seed", type=int, default=42)
    parser.add_argument("--gpu-preflight", action="store_true")
    parser.add_argument("--device-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.model_seed < 0 or args.data_shuffle_seed < 0:
        parser.error("model and data shuffle seeds must be nonnegative")

    requested = [(args.depth, args.aspect_ratio, args.head_dim)]
    requested.extend(parse_candidate(candidate) for candidate in args.candidate)
    if len(requested) > MAX_CANDIDATES:
        parser.error(f"at most {MAX_CANDIDATES} candidates, including baseline, are allowed")
    if args.gpu_preflight and len(requested) != 1:
        parser.error("GPU preflight accepts one candidate per process")
    seen = set()
    reports = []
    for depth, aspect_ratio, head_dim in requested:
        config, report = build_candidate(
            depth, aspect_ratio, head_dim, vocab_size=args.vocab_size,
            sequence_len=args.sequence_len, attention=args.attention,
            window_pattern=args.window_pattern, ffn_ratio=args.ffn_ratio,
            ffn_align=args.ffn_align, long_window=args.long_window,
            short_window=args.short_window,
            embedding_precision=args.embedding_precision,
        )
        identity = tuple(sorted(asdict(config).items()))
        if identity in seen:
            continue
        seen.add(identity)
        report["planned_seeds"] = {
            "model_seed": args.model_seed,
            "data_shuffle_seed": args.data_shuffle_seed,
        }
        if args.gpu_preflight:
            report["gpu_preflight"] = gpu_preflight(
                config, batch_size=args.device_batch_size,
                grad_accum_steps=args.grad_accum_steps,
                attention_backend=args.attention_backend,
                compile_model=not args.no_compile,
                model_seed=args.model_seed,
            )
        reports.append(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(reports)} candidate(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
