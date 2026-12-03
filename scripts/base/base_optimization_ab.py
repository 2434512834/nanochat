"""Reproducible micro A/B checks for Base-training optimizations.

The benchmark uses the real :class:`nanochat.gpt.GPT`, one fixed synthetic
next-token batch, and one shared initialized state.  It compares:

* full versus chunked language-model loss;
* no, full, and selective Transformer-block activation checkpointing.

This is a local, single-process forward/backward microbenchmark.  It does not
include data loading, distributed communication, optimizer updates, checkpoint
I/O, compilation warm-up, or model-quality evaluation, so its timings must not
be presented as end-to-end training gains.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import torch

from nanochat.common import COMPUTE_DTYPE
from tasks.eval_artifacts import atomic_write_json, validate_output_target
from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime.paths import get_base_dir

SCHEMA = "nanochat.base_optimization_ab.v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-kv-head", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument(
        "--tie-embedding",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--loss-chunk-size", type=int, default=8)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--z-loss-coeff", type=float, default=0.0)
    parser.add_argument(
        "--ignore-every",
        type=int,
        default=0,
        help="set every Nth target to ignore_index=-1; 0 disables masking",
    )
    parser.add_argument("--selective-interval", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="absolute parity tolerance; default is dtype-aware",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="relative parity tolerance; default is dtype-aware",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON path; default creates a unique file under get_base_dir()/ab_results",
    )
    parser.add_argument("--pretty", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    positive_fields = (
        "batch_size",
        "sequence_length",
        "vocab_size",
        "n_layer",
        "n_head",
        "n_kv_head",
        "n_embd",
        "loss_chunk_size",
        "selective_interval",
        "iterations",
    )
    for field in positive_fields:
        value = getattr(args, field)
        if isinstance(value, bool) or value <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.ignore_every < 0:
        parser.error("--ignore-every must be non-negative")
    if not math.isfinite(args.label_smoothing) or not 0.0 <= args.label_smoothing < 1.0:
        parser.error("--label-smoothing must be finite and in [0, 1)")
    if not math.isfinite(args.z_loss_coeff) or args.z_loss_coeff < 0.0:
        parser.error("--z-loss-coeff must be finite and non-negative")
    for field in ("atol", "rtol"):
        value = getattr(args, field)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{field} must be a finite non-negative number")


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device=cuda requested, but CUDA is unavailable")
    return torch.device(requested)


def _default_tolerances() -> tuple[float, float]:
    if COMPUTE_DTYPE in {torch.bfloat16, torch.float16}:
        return 3e-2, 3e-2
    return 1e-5, 1e-5


def _base_config(args: argparse.Namespace) -> GPTConfig:
    return GPTConfig(
        sequence_len=args.sequence_length,
        vocab_size=args.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_embd=args.n_embd,
        pad_vocab_size_to=1,
        tie_embedding=args.tie_embedding,
        qkv_fusion=False,
        activation_checkpointing_mode="none",
    ).validate()


def _tensor_map_sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name].detach().cpu().contiguous()
        header = json.dumps(
            {
                "name": name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        raw = tensor.view(torch.uint8).numpy().tobytes()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return "sha256:" + digest.hexdigest()


def _make_shared_fixture(
    config: GPTConfig,
    *,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    rng_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        model = GPT(config)
        model.init_weights(embedding_dtype=torch.float32)
        state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    finally:
        torch.random.set_rng_state(rng_state)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 1)
    stream = torch.randint(
        0,
        config.vocab_size,
        (batch_size, config.sequence_len + 1),
        generator=generator,
        dtype=torch.long,
    )
    return state, stream[:, :-1].clone(), stream[:, 1:].clone()


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _math_sdpa_context(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return nullcontext()
    return sdpa_kernel(SDPBackend.MATH)


def _gradient_l2_norm(gradients: Mapping[str, torch.Tensor]) -> float:
    squared = sum(
        gradient.detach().double().square().sum().item() for gradient in gradients.values()
    )
    return math.sqrt(squared)


def _run_variant(
    *,
    name: str,
    config: GPTConfig,
    state: Mapping[str, torch.Tensor],
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    loss_impl: str,
    loss_chunk_size: int,
    label_smoothing: float,
    z_loss_coeff: float,
    warmup: int,
    iterations: int,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    model = GPT(config)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.train()
    batch = input_ids.to(device)
    labels = targets.to(device)

    def train_step(
        step_model: GPT,
        step_batch: torch.Tensor,
        step_labels: torch.Tensor,
    ) -> torch.Tensor:
        step_model.zero_grad(set_to_none=True)
        loss = step_model(
            step_batch,
            targets=step_labels,
            loss_impl=loss_impl,
            loss_chunk_size=loss_chunk_size,
            label_smoothing=label_smoothing,
            z_loss_coeff=z_loss_coeff,
        )
        loss.backward()
        return loss

    with attention_backend("sdpa"), _math_sdpa_context(device):
        for _ in range(warmup):
            train_step(model, batch, labels)
        _synchronize(device)
        model.zero_grad(set_to_none=True)
        gc.collect()
        _synchronize(device)

        memory = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            baseline_memory = torch.cuda.memory_allocated(device)

        timings = []
        measured_losses = []
        for _ in range(iterations):
            _synchronize(device)
            started = time.perf_counter()
            loss = train_step(model, batch, labels)
            _synchronize(device)
            timings.append(time.perf_counter() - started)
            measured_losses.append(float(loss.detach().float().cpu().item()))

        if device.type == "cuda":
            peak_memory = torch.cuda.max_memory_allocated(device)
            memory = {
                "baseline_allocated_bytes": int(baseline_memory),
                "peak_allocated_bytes": int(peak_memory),
                "peak_delta_bytes": int(max(0, peak_memory - baseline_memory)),
            }

    gradients = {
        parameter_name: parameter.grad.detach().cpu().clone()
        for parameter_name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    if len(gradients) != sum(1 for _ in model.parameters()):
        raise RuntimeError(f"{name}: one or more trainable parameters have no gradient")
    if not all(torch.isfinite(gradient).all().item() for gradient in gradients.values()):
        raise RuntimeError(f"{name}: benchmark produced a non-finite gradient")
    if not all(math.isfinite(value) for value in measured_losses + timings) or any(
        value <= 0.0 for value in timings
    ):
        raise RuntimeError(f"{name}: benchmark produced a non-finite loss or timing")

    elapsed = sum(timings)
    tokens = input_ids.numel() * iterations
    metrics = {
        "name": name,
        "loss_impl": loss_impl,
        "loss": measured_losses[-1],
        "first_measured_loss": measured_losses[0],
        "last_measured_loss": measured_losses[-1],
        "gradient_l2_norm": _gradient_l2_norm(gradients),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "timing": {
            "iterations": iterations,
            "samples_seconds": timings,
            "mean_step_ms": statistics.fmean(timings) * 1000.0,
            "median_step_ms": statistics.median(timings) * 1000.0,
            "min_step_ms": min(timings) * 1000.0,
            "max_step_ms": max(timings) * 1000.0,
            "tokens_per_second": tokens / elapsed,
        },
        "cuda_memory": memory,
    }
    del labels, batch, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, gradients


def _scalar_comparison(
    reference: float,
    candidate: float,
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    absolute = abs(candidate - reference)
    relative = absolute / max(abs(reference), 1e-12)
    return {
        "reference": reference,
        "candidate": candidate,
        "absolute_difference": absolute,
        "relative_difference": relative,
        "atol": atol,
        "rtol": rtol,
        "allclose": absolute <= atol + rtol * abs(reference),
    }


def _gradient_comparison(
    reference: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    if set(reference) != set(candidate):
        missing = sorted(set(reference) - set(candidate))
        unexpected = sorted(set(candidate) - set(reference))
        raise RuntimeError(f"gradient key mismatch: missing={missing}, unexpected={unexpected}")

    maximum_absolute = 0.0
    maximum_relative = 0.0
    worst_parameter = None
    allclose = True
    element_count = 0
    for name in sorted(reference):
        expected = reference[name].double()
        actual = candidate[name].double()
        if expected.shape != actual.shape:
            raise RuntimeError(
                f"gradient shape mismatch for {name}: "
                f"{tuple(expected.shape)} != {tuple(actual.shape)}"
            )
        difference = (actual - expected).abs()
        parameter_maximum = float(difference.max().item()) if difference.numel() else 0.0
        denominator = expected.abs().clamp_min(1e-12)
        relative_maximum = (
            float((difference / denominator).max().item()) if difference.numel() else 0.0
        )
        if parameter_maximum > maximum_absolute:
            maximum_absolute = parameter_maximum
            worst_parameter = name
        maximum_relative = max(maximum_relative, relative_maximum)
        allclose = allclose and torch.allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            equal_nan=False,
        )
        element_count += expected.numel()

    return {
        "tensor_count": len(reference),
        "element_count": element_count,
        "max_absolute_difference": maximum_absolute,
        "max_relative_difference": maximum_relative,
        "worst_parameter_by_absolute_difference": worst_parameter,
        "atol": atol,
        "rtol": rtol,
        "allclose": bool(allclose),
    }


def _equivalence(
    reference_metrics: Mapping[str, object],
    reference_gradients: Mapping[str, torch.Tensor],
    candidate_metrics: Mapping[str, object],
    candidate_gradients: Mapping[str, torch.Tensor],
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    loss = _scalar_comparison(
        float(reference_metrics["loss"]),
        float(candidate_metrics["loss"]),
        atol=atol,
        rtol=rtol,
    )
    gradients = _gradient_comparison(
        reference_gradients,
        candidate_gradients,
        atol=atol,
        rtol=rtol,
    )
    reference_timing = cast(
        Mapping[str, object],
        reference_metrics["timing"],
    )
    candidate_timing = cast(
        Mapping[str, object],
        candidate_metrics["timing"],
    )
    reference_mean_ms = float(reference_timing["mean_step_ms"])
    candidate_mean_ms = float(candidate_timing["mean_step_ms"])
    reference_memory = cast(
        Mapping[str, object] | None,
        reference_metrics["cuda_memory"],
    )
    candidate_memory = cast(
        Mapping[str, object] | None,
        candidate_metrics["cuda_memory"],
    )
    memory_comparison = None
    if reference_memory is not None and candidate_memory is not None:
        reference_delta = int(reference_memory["peak_delta_bytes"])
        candidate_delta = int(candidate_memory["peak_delta_bytes"])
        memory_comparison = {
            "reference_peak_delta_bytes": reference_delta,
            "candidate_peak_delta_bytes": candidate_delta,
            "candidate_minus_reference_bytes": candidate_delta - reference_delta,
            "candidate_over_reference": (
                candidate_delta / reference_delta if reference_delta else None
            ),
        }
    return {
        "loss": loss,
        "gradients": gradients,
        "timing": {
            "reference_mean_step_ms": reference_mean_ms,
            "candidate_mean_step_ms": candidate_mean_ms,
            "candidate_over_reference": candidate_mean_ms / reference_mean_ms,
            "candidate_speedup": reference_mean_ms / candidate_mean_ms,
        },
        "cuda_memory": memory_comparison,
        "passed": bool(loss["allclose"] and gradients["allclose"]),
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    device = _resolve_device(args.device)
    config = _base_config(args)
    default_atol, default_rtol = _default_tolerances()
    atol = default_atol if args.atol is None else args.atol
    rtol = default_rtol if args.rtol is None else args.rtol
    state, input_ids, targets = _make_shared_fixture(
        config,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    if args.ignore_every:
        targets = targets.clone()
        targets.reshape(-1)[args.ignore_every - 1 :: args.ignore_every] = -1
        if bool((targets != -1).any()) is False:
            raise ValueError("--ignore-every masks every target; retain at least one")

    common = {
        "state": state,
        "input_ids": input_ids,
        "targets": targets,
        "device": device,
        "loss_chunk_size": args.loss_chunk_size,
        "label_smoothing": args.label_smoothing,
        "z_loss_coeff": args.z_loss_coeff,
        "warmup": args.warmup,
        "iterations": args.iterations,
    }

    full_metrics, full_gradients = _run_variant(
        name="full",
        config=config,
        loss_impl="full",
        **common,
    )
    chunked_metrics, chunked_gradients = _run_variant(
        name="chunked",
        config=config,
        loss_impl="chunked",
        **common,
    )
    loss_equivalence = _equivalence(
        full_metrics,
        full_gradients,
        chunked_metrics,
        chunked_gradients,
        atol=atol,
        rtol=rtol,
    )

    checkpoint_variants = {}
    checkpoint_gradients = {}
    for mode in ("none", "full", "selective"):
        mode_config = replace(
            config,
            activation_checkpointing_mode=mode,
            activation_checkpointing_interval=(
                args.selective_interval if mode == "selective" else 1
            ),
        )
        metrics, gradients = _run_variant(
            name=f"activation_checkpoint_{mode}",
            config=mode_config,
            loss_impl="full",
            **common,
        )
        if mode == "selective":
            metrics["checkpointed_layers"] = [
                layer_index
                for layer_index in range(config.n_layer)
                if layer_index % args.selective_interval == 0
            ]
        elif mode == "full":
            metrics["checkpointed_layers"] = list(range(config.n_layer))
        else:
            metrics["checkpointed_layers"] = []
        checkpoint_variants[mode] = metrics
        checkpoint_gradients[mode] = gradients

    checkpoint_equivalence = {
        mode: _equivalence(
            checkpoint_variants["none"],
            checkpoint_gradients["none"],
            checkpoint_variants[mode],
            checkpoint_gradients[mode],
            atol=atol,
            rtol=rtol,
        )
        for mode in ("full", "selective")
    }
    all_passed = (
        loss_equivalence["passed"]
        and all(row["passed"] for row in checkpoint_equivalence.values())
    )

    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "kind": "single_process_local_forward_backward_microbenchmark",
            "includes": [
                "real nanochat.GPT",
                "fixed synthetic next-token batch",
                "shared initialized weights",
                "forward",
                "backward",
            ],
            "excludes": [
                "data_loading",
                "distributed_communication",
                "optimizer_step",
                "checkpoint_io",
                "torch_compile",
                "model_quality_evaluation",
            ],
            "interpretation": (
                "Timing and CUDA peak allocation are directional local evidence only; "
                "they are not end-to-end training throughput or quality claims."
            ),
            "timing_method": (
                "Each variant is measured sequentially after its own warm-up; "
                "fixed-order thermal and system-noise bias is not removed."
            ),
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else platform.processor() or "cpu"
            ),
            "compute_dtype": str(COMPUTE_DTYPE),
            "attention_backend": ("torch_sdpa_math" if device.type == "cuda" else "torch_sdpa"),
            "cuda_available": torch.cuda.is_available(),
        },
        "fixture": {
            "seed": args.seed,
            "input_shape": list(input_ids.shape),
            "target_count": targets.numel(),
            "ignored_target_count": int((targets == -1).sum().item()),
            "input_sha256": _tensor_map_sha256({"input_ids": input_ids, "targets": targets}),
            "shared_state_sha256": _tensor_map_sha256(state),
            "same_input_and_weights_for_all_variants": True,
        },
        "config": {
            "model": asdict(config),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "loss_chunk_size": args.loss_chunk_size,
            "label_smoothing": args.label_smoothing,
            "z_loss_coeff": args.z_loss_coeff,
            "ignore_index": -1,
            "ignore_every": args.ignore_every,
            "selective_interval": args.selective_interval,
            "atol": atol,
            "rtol": rtol,
        },
        "experiments": {
            "loss_implementation": {
                "reference": full_metrics,
                "candidate": chunked_metrics,
                "equivalence": loss_equivalence,
            },
            "activation_checkpointing": {
                "variants": checkpoint_variants,
                "equivalence_to_none": checkpoint_equivalence,
            },
        },
        "summary": {
            "all_numerical_checks_passed": bool(all_passed),
            "timing_is_a_quality_gate": False,
        },
    }


def _auto_output_path() -> Path:
    output_dir = Path(get_base_dir()) / "ab_results"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    stem = f"base_optimization_ab-{stamp}-pid{os.getpid()}"
    for suffix in range(1000):
        candidate = output_dir / (f"{stem}.json" if suffix == 0 else f"{stem}-{suffix}.json")
        if not candidate.exists():
            return candidate
    raise RuntimeError("unable to choose a collision-free A/B report filename")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args, parser)
    output_path = _auto_output_path() if args.output is None else args.output
    output_path = validate_output_target(output_path, overwrite=False)
    payload = run_benchmark(args)
    payload["output_path"] = str(output_path.resolve(strict=False))
    atomic_write_json(output_path, payload, pretty=args.pretty, overwrite=False)
    print(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2 if args.pretty else None,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0 if payload["summary"]["all_numerical_checks_passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
