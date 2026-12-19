"""Plan and preflight small, fixed-budget nanochat architecture experiments.

Run ``python -m scripts.optimization_experiments`` from WSL. Static reports use
meta tensors. ``--gpu-preflight`` launches a fresh process or torchrun process
group for each candidate and measures real updates on the target GPU(s).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
from dataclasses import asdict, fields
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from nanochat.common import (COMPUTE_DTYPE, compute_dtype_from_name,
                             compute_dtype_name, resolve_precision_policy)
from nanochat.flash_attention import ATTENTION_BACKENDS
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_config import accumulation_plan
from scripts.training_cli import GQA_KV_HEADS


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
    compute_dtype: str | None = None,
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
    if embedding_precision not in ("A", "C"):
        raise ValueError("embedding_precision must be A or C")
    compute_dtype = compute_dtype or compute_dtype_name(COMPUTE_DTYPE)
    compute_dtype_from_name(compute_dtype)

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
        compute_dtype=compute_dtype,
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
        "compute_dtype": str(compute_dtype_from_name(compute_dtype)),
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


def preflight_command(spec_path: Path, result_prefix: Path, world_size: int) -> list[str]:
    """Build an argv array; every invocation starts a new Python process."""
    worker = ["-m", "scripts.optimization_preflight_worker", "--spec", str(spec_path),
              "--result-prefix", str(result_prefix)]
    if world_size == 1:
        return [sys.executable, *worker]
    return [sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc_per_node={world_size}", "--max_restarts=0", *worker]


def _terminate_process_group(process) -> None:
    """A timed out torchrun must not leave CUDA children behind."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def run_isolated_preflight(spec: dict, *, world_size: int, timeout_seconds: float,
                           process_factory=None) -> dict:
    """Launch one disposable candidate and collect all rank-local reports."""
    if world_size < 1 or timeout_seconds <= 0:
        raise ValueError("world_size and timeout_seconds must be positive")
    factory = subprocess.Popen if process_factory is None else process_factory
    with TemporaryDirectory(prefix="nanochat-preflight-") as directory_name:
        directory = Path(directory_name)
        spec_path = directory / "spec.json"
        prefix = directory / "result"
        log_path = directory / "worker.log"
        spec_path.write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
        command = preflight_command(spec_path, prefix, world_size)
        timed_out = False
        with log_path.open("wb") as log:
            process = factory(command, cwd=Path(__file__).resolve().parents[1],
                              env={**os.environ, "PYTHONUNBUFFERED": "1"},
                              stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True)
            try:
                process.communicate(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_group(process)
        output = log_path.read_bytes()[-8192:].decode("utf-8", errors="replace")
        ranks = []
        for rank in range(world_size):
            path = Path(f"{prefix}.rank{rank}.json")
            if path.is_file():
                try:
                    ranks.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError) as error:
                    ranks.append({"rank": rank, "status": "error", "kind": "invalid_report",
                                  "message": str(error)})
            else:
                ranks.append({"rank": rank, "status": "error", "kind": "missing_report",
                              "message": "worker did not publish a rank report"})
        for expected_rank, entry in enumerate(ranks):
            if (entry.get("status") == "ok" and
                    (entry.get("rank") != expected_rank
                     or entry.get("world_size", world_size) != world_size)):
                ranks[expected_rank] = {"rank": expected_rank, "status": "error",
                                        "kind": "rank_report_mismatch",
                                        "message": "worker report has the wrong rank or world size"}
        successful = (not timed_out and process.returncode == 0
                      and all(entry.get("status") == "ok" for entry in ranks))
        failures = [entry for entry in ranks if entry.get("status") != "ok"]
        kind = ("timeout" if timed_out else
                failures[0].get("kind", "process_exit") if failures else
                "process_exit" if process.returncode != 0 else None)
        return {
            "status": "ok" if successful else "error", "kind": kind,
            "process_pid": process.pid, "exit_code": process.returncode,
            "timed_out": timed_out, "command": command[:4],
            "rank_reports": ranks, "output_tail": output,
        }


def assess_memory_margin(attempt: dict, *, reserve_mib: float,
                         reserve_fraction: float) -> dict:
    """Admit a candidate only if the least-free rank meets both reserve rules."""
    if attempt["status"] != "ok":
        return {"admitted": False, "tightest_rank": None, "slack_mib": None,
                "required_reserve_mib": None}
    margins = []
    for rank in attempt["rank_reports"]:
        total = rank["total_memory_mib"]
        required = max(reserve_mib, total * reserve_fraction)
        slack = min(rank["min_observed_free_mib"], total - rank["peak_reserved_mib"])
        margins.append((slack - required, rank["rank"], slack, required))
    _, tightest, slack, required = min(margins)
    return {"admitted": all(net >= 0 for net, *_ in margins),
            "tightest_rank": tightest, "slack_mib": slack,
            "required_reserve_mib": required}


def preflight_with_auto_fallback(spec: dict, *, world_size: int, timeout_seconds: float,
                                  reserve_mib: float, reserve_fraction: float,
                                  runner=run_isolated_preflight) -> dict:
    """Retry a real backend-call failure only in a new process group."""
    primary = runner(spec, world_size=world_size, timeout_seconds=timeout_seconds)
    attempts = [primary]
    failure_stages = {rank.get("stage") for rank in primary["rank_reports"]
                      if rank.get("status") != "ok"}
    resolved = {rank.get("resolved_backend") for rank in primary["rank_reports"]
                if rank.get("resolved_backend")}
    retryable = (primary["kind"] in {"cuda_runtime", "runtime", "process_exit", "missing_report", "timeout"}
                 or (primary["kind"] == "oom" and "attention_resolve" in failure_stages))
    runtime_stage = bool(failure_stages & {"attention_resolve", "compile", "warmup_update", "steady_update"})
    if (spec["attention_backend"] == "auto" and primary["status"] != "ok" and retryable and
            (runtime_stage or primary["kind"] in {"process_exit", "missing_report", "timeout"})
            and resolved != {"sdpa"}):
        fallback = {**spec, "attention_backend": "sdpa"}
        attempts.append(runner(fallback, world_size=world_size,
                               timeout_seconds=timeout_seconds))
    selected = attempts[-1]
    actual_backends = {rank.get("resolved_backend") for rank in selected["rank_reports"]
                       if rank.get("resolved_backend")}
    effective_backends = {
        rank.get("effective_training_backend", rank.get("resolved_backend"))
        for rank in selected["rank_reports"]
        if rank.get("effective_training_backend", rank.get("resolved_backend"))
    }
    selected_backend = (next(iter(actual_backends)) if len(actual_backends) == 1
                        else "mixed" if actual_backends else None)
    effective_backend = (next(iter(effective_backends)) if len(effective_backends) == 1
                         else "mixed" if effective_backends else None)
    backend_mismatch = (selected["status"] == "ok"
                        and (len(actual_backends) != 1 or len(effective_backends) != 1))
    selected_status = "error" if backend_mismatch else selected["status"]
    margin = assess_memory_margin({**selected, "status": selected_status}, reserve_mib=reserve_mib,
                                  reserve_fraction=reserve_fraction)
    return {"status": selected_status, "batch_size": spec["batch_size"],
            "requested_backend": spec["attention_backend"],
            "selected_backend": selected_backend,
            "effective_training_backend": effective_backend,
            "failure_kind": "backend_mismatch" if backend_mismatch else selected.get("kind"),
            "configuration": spec, "attempts": attempts, "memory_margin": margin}


def gpu_preflight(config: GPTConfig, *, batch_size: int, grad_accum_steps: int,
                  attention_backend: str, compile_model: bool, model_seed: int = 42,
                  fp8: bool = False, fp8_recipe: str = "tensorwise",
                  independent_documents: bool = False, reset_document_positions: bool = False,
                  optimizer: dict | None = None, warmup_updates: int = 2,
                  steady_updates: int = 2, world_size: int = 1,
                  timeout_seconds: float = 900, reserve_mib: float = 512,
                  reserve_fraction: float = 0.1,
                  precision_policy: dict | None = None,
                  max_grad_norm: float | None = None) -> dict:
    """Isolated synthetic-update probe; formal training RNG and data stay untouched."""
    if batch_size <= 0 or grad_accum_steps <= 0 or model_seed < 0:
        raise ValueError("batch_size/grad_accum_steps must be positive and model_seed nonnegative")
    if warmup_updates < 1 or steady_updates < 2:
        raise ValueError("preflight requires at least one warmup and two steady updates")
    if world_size < 1 or timeout_seconds <= 0 or reserve_mib < 0 or not 0 <= reserve_fraction < 1:
        raise ValueError("world size, timeout, or memory reserve is invalid")
    if attention_backend not in ATTENTION_BACKENDS or fp8_recipe != "tensorwise":
        raise ValueError("unsupported attention backend or FP8 recipe")
    if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be positive and finite")
    optimizer = optimizer or {
        "embedding_lr": 0.3, "unembedding_lr": 0.008, "scalar_lr": 0.5,
        "matrix_lr": 0.02, "weight_decay": 0.28,
    }
    spec = {
        "model_config": asdict(config), "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps, "attention_backend": attention_backend,
        "compile_model": compile_model, "model_seed": model_seed, "fp8": fp8,
        "fp8_recipe": fp8_recipe, "independent_documents": independent_documents,
        "reset_document_positions": reset_document_positions,
        "optimizer": optimizer, "warmup_updates": warmup_updates,
        "steady_updates": steady_updates,
        "precision_policy": precision_policy,
        "max_grad_norm": max_grad_norm,
    }
    return preflight_with_auto_fallback(
        spec, world_size=world_size, timeout_seconds=timeout_seconds,
        reserve_mib=reserve_mib, reserve_fraction=reserve_fraction,
    )


def recommended_preflight_trial(trials: list[dict]) -> tuple[int, dict] | None:
    """Keep Batch size and resolved backend from one admitted trial."""
    admitted = [
        (index, trial) for index, trial in enumerate(trials)
        if (trial.get("status") == "ok"
            and trial.get("memory_margin", {}).get("admitted") is True
            and trial.get("configuration", {}).get("compile_model") is True
            and trial.get("selected_backend") in ATTENTION_BACKENDS
            and trial["selected_backend"] != "auto")
    ]
    return max(admitted, key=lambda item: item[1]["batch_size"]) if admitted else None


def base_cli_preflight_args(args, *, depth: int, aspect_ratio: int,
                            head_dim: int, trial: dict, sequence_len: int) -> list[str]:
    """Return argv tokens that bind Base to the admitted probe configuration."""
    batch_size = trial["batch_size"]
    grad_accum_steps = trial["configuration"]["grad_accum_steps"]
    total_batch_size = batch_size * sequence_len * args.nproc_per_node * grad_accum_steps
    result = [
        f"--depth={depth}", f"--aspect-ratio={aspect_ratio}",
        f"--head-dim={head_dim}", f"--max-seq-len={sequence_len}",
        f"--attention={args.attention}", f"--window-pattern={args.window_pattern}",
        f"--ffn-hidden-dim={resolve_ffn_hidden_dim(((depth * aspect_ratio + head_dim - 1) // head_dim) * head_dim, args.ffn_ratio, args.ffn_align)}",
        f"--ffn-align={args.ffn_align}",
        f"--embedding-precision={args.embedding_precision}",
        f"--device-batch-size={batch_size}",
        f"--total-batch-size={total_batch_size}",
        f"--attention-backend={trial['selected_backend']}",
        f"--model-seed={args.model_seed}",
        f"--data-shuffle-seed={args.data_shuffle_seed}",
        f"--embedding-lr={args.embedding_lr}",
        f"--unembedding-lr={args.unembedding_lr}",
        f"--scalar-lr={args.scalar_lr}", f"--matrix-lr={args.matrix_lr}",
        f"--weight-decay={args.weight_decay}",
    ]
    if args.long_window is not None:
        result.append(f"--long-window={args.long_window}")
    if args.short_window is not None:
        result.append(f"--short-window={args.short_window}")
    result.append("--independent-documents" if args.independent_documents else "--no-independent-documents")
    if args.reset_document_positions:
        result.append("--reset-document-positions")
    if args.fp8:
        result.extend(("--fp8", f"--fp8-recipe={args.fp8_recipe}"))
    compute_dtype = trial["configuration"].get("model_config", {}).get("compute_dtype")
    compute_dtype = compute_dtype or getattr(args, "compute_dtype", None)
    if compute_dtype is not None:
        result.append(f"--compute-dtype={compute_dtype}")
    if (trial["configuration"].get("precision_policy") or {}).get("strict_fp32"):
        result.append("--strict-fp32")
    if trial["configuration"].get("max_grad_norm") is not None:
        result.append(f"--max-grad-norm={trial['configuration']['max_grad_norm']}")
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
    parser.add_argument("--window-pattern", default="L")
    parser.add_argument("--long-window", type=int)
    parser.add_argument("--short-window", type=int)
    parser.add_argument("--ffn-ratio", type=Fraction, default=Fraction(4, 1))
    parser.add_argument("--ffn-align", type=int, default=128)
    parser.add_argument("--embedding-precision", choices=("A", "C"), default="A")
    parser.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float16", "float32"), default=None)
    parser.add_argument("--strict-fp32", action="store_true")
    parser.add_argument("--max-grad-norm", type=float,
                        help="global norm clipping threshold after gradient reduction")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--data-shuffle-seed", type=int, default=42)
    parser.add_argument("--gpu-preflight", action="store_true")
    parser.add_argument("--device-batch-size", type=int, default=1)
    parser.add_argument("--batch-candidate", type=int, action="append", default=[],
                        help="additional per-device Batch size; each runs in a fresh process group")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--total-batch-size", type=int,
                        help="global tokens per update (default: original device batch × accumulation × sequence length × world size)")
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS, default="auto")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--fp8-recipe", choices=("tensorwise",), default="tensorwise")
    parser.add_argument("--independent-documents", action="store_true")
    parser.add_argument("--reset-document-positions", action="store_true")
    parser.add_argument("--embedding-lr", type=float, default=0.3)
    parser.add_argument("--unembedding-lr", type=float, default=0.008)
    parser.add_argument("--scalar-lr", type=float, default=0.5)
    parser.add_argument("--matrix-lr", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.28)
    parser.add_argument("--warmup-updates", type=int, default=2)
    parser.add_argument("--steady-updates", type=int, default=2)
    parser.add_argument("--reserve-mib", type=float, default=512)
    parser.add_argument("--reserve-fraction", type=float, default=0.1)
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.model_seed < 0 or args.data_shuffle_seed < 0:
        parser.error("model and data shuffle seeds must be nonnegative")
    if (args.device_batch_size <= 0 or any(batch <= 0 for batch in args.batch_candidate)
            or args.grad_accum_steps <= 0 or args.nproc_per_node <= 0
            or args.warmup_updates < 1 or args.steady_updates < 2
            or args.reserve_mib < 0 or not 0 <= args.reserve_fraction < 1
            or args.timeout_seconds <= 0):
        parser.error("Batch, process count, update counts, reserve, or timeout is invalid")
    if args.total_batch_size is not None and args.total_batch_size <= 0:
        parser.error("--total-batch-size must be positive")
    if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm)
                                           or args.max_grad_norm <= 0):
        parser.error("--max-grad-norm must be positive and finite")
    if args.gpu_preflight and torch.cuda.device_count() < args.nproc_per_node:
        parser.error(f"--nproc-per-node={args.nproc_per_node} exceeds visible CUDA devices")
    try:
        target_device = torch.device("cuda:0" if args.gpu_preflight else "cpu")
        precision = resolve_precision_policy(target_device, args.compute_dtype,
                                             strict_fp32=args.strict_fp32)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    requested = [(args.depth, args.aspect_ratio, args.head_dim)]
    requested.extend(parse_candidate(candidate) for candidate in args.candidate)
    if len(requested) > MAX_CANDIDATES:
        parser.error(f"at most {MAX_CANDIDATES} candidates, including baseline, are allowed")
    seen = set()
    reports = []
    batch_candidates = sorted(set((args.device_batch_size, *args.batch_candidate)), reverse=True)
    optimizer_options = {
        "embedding_lr": args.embedding_lr, "unembedding_lr": args.unembedding_lr,
        "scalar_lr": args.scalar_lr, "matrix_lr": args.matrix_lr,
        "weight_decay": args.weight_decay,
    }
    for depth, aspect_ratio, head_dim in requested:
        config, report = build_candidate(
            depth, aspect_ratio, head_dim, vocab_size=args.vocab_size,
            sequence_len=args.sequence_len, attention=args.attention,
            window_pattern=args.window_pattern, ffn_ratio=args.ffn_ratio,
            ffn_align=args.ffn_align, long_window=args.long_window,
            short_window=args.short_window,
            embedding_precision=args.embedding_precision,
            compute_dtype=precision.dtype_name,
        )
        identity = tuple(sorted(asdict(config).items()))
        if identity in seen:
            continue
        seen.add(identity)
        report["planned_seeds"] = {
            "model_seed": args.model_seed,
            "data_shuffle_seed": args.data_shuffle_seed,
        }
        report["precision_policy"] = precision.as_dict()
        if args.gpu_preflight:
            trials = []
            fixed_tokens = args.total_batch_size or (
                args.device_batch_size * args.grad_accum_steps * config.sequence_len * args.nproc_per_node
            )
            for batch_size in batch_candidates:
                try:
                    _, _, grad_accum_steps = accumulation_plan(
                        fixed_tokens, batch_size, config.sequence_len, args.nproc_per_node,
                    )
                except ValueError as error:
                    trials.append({"batch_size": batch_size, "status": "incompatible_batch",
                                   "reason": str(error)})
                    continue
                trials.append(gpu_preflight(
                    config, batch_size=batch_size, grad_accum_steps=grad_accum_steps,
                    attention_backend=args.attention_backend,
                    compile_model=not args.no_compile, model_seed=args.model_seed,
                    fp8=args.fp8, fp8_recipe=args.fp8_recipe,
                    independent_documents=args.independent_documents,
                    reset_document_positions=args.reset_document_positions,
                    optimizer=optimizer_options, warmup_updates=args.warmup_updates,
                    steady_updates=args.steady_updates, world_size=args.nproc_per_node,
                    timeout_seconds=args.timeout_seconds,
                    reserve_mib=args.reserve_mib, reserve_fraction=args.reserve_fraction,
                    precision_policy=precision.as_dict(),
                    max_grad_norm=args.max_grad_norm,
                ))
            selected = recommended_preflight_trial(trials)
            recommendation = None
            if selected is not None:
                trial_index, trial = selected
                recommended_batch = trial["batch_size"]
                recommended_backend = trial["selected_backend"]
                recommended_accum = trial["configuration"]["grad_accum_steps"]
                if recommended_batch * config.sequence_len * args.nproc_per_node * recommended_accum != fixed_tokens:
                    raise ValueError("Probe result changed the fixed global token batch")
                recommendation = {
                    "trial_index": trial_index,
                    "device_batch_size": recommended_batch,
                    "attention_backend": recommended_backend,
                    "effective_training_backend": trial["effective_training_backend"],
                    "grad_accum_steps": recommended_accum,
                    "total_batch_size": (recommended_batch * config.sequence_len
                                         * args.nproc_per_node * recommended_accum),
                    "base_cli_args": base_cli_preflight_args(
                        args, depth=depth, aspect_ratio=aspect_ratio,
                        head_dim=head_dim, trial=trial,
                        sequence_len=config.sequence_len,
                    ),
                    "expected_model_config": asdict(config),
                    "scope": "memory_and_backend_preflight",
                }
            report["gpu_preflight"] = {
                "fixed_total_batch_size": fixed_tokens,
                "world_size": args.nproc_per_node,
                "requested_batch_sizes": batch_candidates,
                "recommended_device_batch_size": (
                    recommendation["device_batch_size"] if recommendation else None),
                "recommended_attention_backend": (
                    recommendation["attention_backend"] if recommendation else None),
                "recommended_effective_training_backend": (
                    recommendation["effective_training_backend"] if recommendation else None),
                "recommended_base_cli_args": (
                    recommendation["base_cli_args"] if recommendation else None),
                "recommendation": recommendation,
                "reserve_mib": args.reserve_mib,
                "reserve_fraction": args.reserve_fraction,
                "trials": trials,
            }
        reports.append(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_name(args.output.name + ".tmp")
    staged.write_text(json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(staged, args.output)
    print(f"Wrote {len(reports)} candidate(s) to {args.output}")
    if args.gpu_preflight and any(
        report["gpu_preflight"]["recommended_device_batch_size"] is None for report in reports
    ):
        print("At least one architecture had no safe measured Batch size", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
