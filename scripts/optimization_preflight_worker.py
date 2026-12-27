"""One isolated GPU candidate probe. Launch through optimization_experiments."""

from __future__ import annotations

import argparse
from scripts.probe_report import write_report as _write_report
import json
import os
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

from nanochat.common import (apply_precision_policy, compute_cleanup, compute_init,
                             resolve_precision_policy)
from nanochat.context_policy import resolve_context_policy
from nanochat.gpt import GPT, GPTConfig
from nanochat.gpt_compile import compile_gpt
from scripts.optimization_experiments import optimizer_storage_report


def classify_error(error: Exception) -> str:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return "oom"
    message = str(error).lower()
    if "out of memory" in message and "cuda" in message:
        return "oom"
    if any(text in message for text in (
        "device-side assert", "illegal memory access", "cuda error",
        "cuda runtime", "unspecified launch failure", "cublas_status",
    )):
        return "cuda_runtime"
    return "runtime"


def _convert_fp8(model: GPT, recipe: str) -> int:
    from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
    from nanochat.gpu_profiles.fp8 import eligible_linear

    config = Float8LinearConfig.from_recipe_name(recipe)

    convert_to_float8_training(model, config=config, module_filter_fn=eligible_linear)
    return sum("Float8" in type(module).__name__ for module in model.modules())


def _memory(device: torch.device) -> dict:
    free, total = torch.cuda.mem_get_info(device)
    return {
        "free_mib": free / 2**20,
        "total_memory_mib": total / 2**20,
        "allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
        "reserved_mib": torch.cuda.memory_reserved(device) / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def _all_ranks_finite(values: list[torch.Tensor], device: torch.device) -> bool:
    """Check scalars across every rank before proceeding to the next update."""
    local = torch.stack([value.to(device=device, dtype=torch.int32) for value in values])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(local, op=dist.ReduceOp.MIN)
    return bool(local.all().item())


def _watch_parameters(optimizer) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """A few small slices detect an optimizer skip without copying large weights."""
    watched = []
    for group in optimizer.param_groups[:6]:  # AdamW output, embeddings and scalars
        if not group["params"]:
            continue
        param = group["params"][0]
        flat = param.detach().flatten()
        if flat.numel():
            watched.append((flat[:min(flat.numel(), 256)],
                            flat[:min(flat.numel(), 256)].clone()))
    return watched


def _one_update(model, optimizer, scaler, generator, spec, device):
    batch_size = spec["batch_size"]
    sequence_len = spec["model_config"]["sequence_len"]
    vocab_size = spec["model_config"]["vocab_size"]
    accum = spec["grad_accum_steps"]
    documents = None
    options = {}
    nominal_targets = batch_size * sequence_len
    if spec.get("independent_documents"):
        positions = torch.arange(sequence_len, device=device)
        stride = torch.arange(batch_size, device=device)[:, None] % 3 + max(2, sequence_len // 4)
        documents = positions.div(stride, rounding_mode="floor")
        boundary = documents[:, 1:] != documents[:, :-1]
        options["document_ids"] = documents
        nominal_targets -= int(boundary.sum())
    nominal_targets *= accum
    model.zero_grad(set_to_none=True)
    loss_checks = []
    for _ in range(accum):
        x = torch.randint(vocab_size, (batch_size, sequence_len), generator=generator,
                          device=device, dtype=torch.int32)
        y = torch.randint(vocab_size, (batch_size, sequence_len), generator=generator,
                          device=device, dtype=torch.int64)
        if documents is not None:
            y[:, :-1].masked_fill_(boundary, -1)
        loss_sum = model(x, y, loss_reduction="sum", **options)
        loss_checks.append(torch.isfinite(loss_sum).all())
        loss = loss_sum / nominal_targets
        (scaler.scale(loss) if scaler is not None else loss).backward()
    if scaler is not None:
        scaler.unscale_(optimizer)
    params = [param for group in optimizer.param_groups for param in group["params"]]
    grads = [param.grad for param in params if param.grad is not None]
    if not _all_ranks_finite(
        [*loss_checks, *(torch.isfinite(grad).all() for grad in grads),
         torch.tensor(bool(grads), device=device)], device
    ):
        raise ArithmeticError("nonfinite loss/gradient or no gradients before optimizer update")
    watched = _watch_parameters(optimizer)
    if not watched:
        raise ArithmeticError("no parameters available to verify the optimizer update")
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    checks = [torch.isfinite(param).all() for param in params]
    changed = [torch.ne(current, previous).any() for current, previous in watched]
    if not _all_ranks_finite([*checks, torch.stack(changed).any()], device):
        raise ArithmeticError("nonfinite parameter or optimizer did not update watched parameters")
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)


def probe(spec: dict) -> dict:
    """Run the real model path; this function lives only in a disposable process."""
    stage = "compute_init"
    rank = int(os.environ.get("RANK", "0"))
    resolved_backend = None
    try:
        ddp, rank, local_rank, world_size, device = compute_init("cuda")
        stage = "precision_policy"
        saved_precision = spec.get("precision_policy") or {}
        independent = bool(spec.get("independent_documents"))
        if spec.get("reset_document_positions"):
            raise ValueError("BASE uses continuous RoPE within packed inputs")
        requested_dtype = saved_precision.get("compute_dtype", spec["model_config"].get("compute_dtype"))
        local_precision_error = None
        try:
            precision = resolve_precision_policy(
                device, requested_dtype, strict_fp32=bool(saved_precision.get("strict_fp32", False)),
            )
        except Exception as error:
            local_precision_error = f"{type(error).__name__}: {error}"
        precision_errors = [local_precision_error] if not ddp else [None] * world_size
        if ddp:
            dist.all_gather_object(precision_errors, local_precision_error)
        if any(precision_errors):
            raise RuntimeError("precision preflight failed: " + "; ".join(
                f"rank {index}: {error}" for index, error in enumerate(precision_errors) if error
            ))
        apply_precision_policy(precision)
        config = GPTConfig(**spec["model_config"])
        if config.compute_dtype not in (None, precision.dtype_name):
            raise ValueError("preflight model config conflicts with resolved compute dtype")
        config.compute_dtype = precision.dtype_name
        torch.manual_seed(spec["model_seed"])
        torch.cuda.manual_seed_all(spec["model_seed"])

        stage = "model_init"
        with torch.device("meta"):
            model = GPT(config)
        model.to_empty(device=device)
        model.init_weights()
        stage = "attention_resolve"
        resolved_backend = model.configure_attention_backend(device, spec["attention_backend"])
        if independent and resolved_backend not in ("sdpa", "fa2"):
            raise ValueError("Document-isolated preflight requires SDPA or external FA2")
        model.context_policy = resolve_context_policy(model.config)
        stage = "fp8_conversion"
        fp8_linear_count = _convert_fp8(model, spec["fp8_recipe"]) if spec.get("fp8") else 0
        if spec.get("fp8") and fp8_linear_count == 0:
            raise ValueError("FP8 requested but no eligible Linear layers were converted")
        fp8_preflight = None
        if spec.get("fp8"):
            stage = "fp8_preflight"
            from nanochat.fp8 import preflight_float8_training
            fp8_preflight = preflight_float8_training(model, device, model.compute_dtype)
        stage = "optimizer_init"
        optimizer = model.setup_optimizer(**spec["optimizer"])
        optimizer.set_gradient_policy(spec.get("max_grad_norm"))
        scaler = torch.amp.GradScaler("cuda") if precision.dtype == torch.float16 else None
        stage = "compile"
        train_model = compile_gpt(model, dynamic=False) if spec["compile_model"] else model
        generator = torch.Generator(device=device).manual_seed(spec["model_seed"] + 1_000_003 + rank)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        first_memory = None
        minimum_free = _memory(device)["free_mib"]

        stage = "warmup_update"
        warmup_start = time.perf_counter()
        for update in range(spec["warmup_updates"]):
            _one_update(train_model, optimizer, scaler, generator, spec, device)
            memory = _memory(device)
            minimum_free = min(minimum_free, memory["free_mib"])
            if update == 0:
                first_memory = memory
        warmup_seconds = time.perf_counter() - warmup_start
        warmup_memory = _memory(device)
        torch.cuda.reset_peak_memory_stats(device)

        stage = "steady_update"
        steady_start = time.perf_counter()
        for _ in range(spec["steady_updates"]):
            _one_update(train_model, optimizer, scaler, generator, spec, device)
            minimum_free = min(minimum_free, _memory(device)["free_mib"])
        steady_seconds = time.perf_counter() - steady_start
        steady_memory = _memory(device)
        peak_reserved = max(warmup_memory["peak_reserved_mib"], steady_memory["peak_reserved_mib"])
        peak_allocated = max(warmup_memory["peak_allocated_mib"], steady_memory["peak_allocated_mib"])
        report = {
            "status": "ok", "rank": rank, "local_rank": local_rank,
            "world_size": world_size, "pid": os.getpid(), "gpu_name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "compute_dtype": str(precision.dtype), "precision_policy": precision.as_dict(),
            "requested_backend": spec["attention_backend"],
            "resolved_backend": resolved_backend,
            "effective_training_backend": (
                ("fa2-varlen" if resolved_backend == "fa2" else "segmented_sdpa")
                if independent else resolved_backend
            ),
            "fp8": bool(spec.get("fp8")), "fp8_linear_count": fp8_linear_count,
            "fp8_preflight": fp8_preflight,
            "max_grad_norm": optimizer.max_grad_norm,
            "last_gradient_step": optimizer.last_step_stats,
            "batch_size": spec["batch_size"], "grad_accum_steps": spec["grad_accum_steps"],
            "warmup_updates": spec["warmup_updates"], "steady_updates": spec["steady_updates"],
            "successful_updates": spec["warmup_updates"] + spec["steady_updates"],
            "finite_loss_grad_and_parameters": True,
            "warmup_seconds": warmup_seconds, "steady_seconds": steady_seconds,
            "first_update_peak_reserved_mib": first_memory["peak_reserved_mib"],
            "first_update_peak_allocated_mib": first_memory["peak_allocated_mib"],
            "warmup_peak_reserved_mib": warmup_memory["peak_reserved_mib"],
            "warmup_peak_allocated_mib": warmup_memory["peak_allocated_mib"],
            "steady_peak_reserved_mib": steady_memory["peak_reserved_mib"],
            "steady_peak_allocated_mib": steady_memory["peak_allocated_mib"],
            "peak_reserved_mib": peak_reserved, "peak_allocated_mib": peak_allocated,
            "min_observed_free_mib": minimum_free,
            "total_memory_mib": steady_memory["total_memory_mib"],
            "optimizer_storage": optimizer_storage_report(optimizer),
        }
        if ddp and dist.is_initialized():
            dist.barrier()
        compute_cleanup()
        return report
    except Exception as error:
        return {"status": "error", "rank": rank, "pid": os.getpid(), "stage": stage,
                "kind": classify_error(error), "type": type(error).__name__,
                "message": str(error), "resolved_backend": resolved_backend,
                "traceback": traceback.format_exc(limit=12)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--result-prefix", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    report = probe(spec)
    _write_report(Path(f"{args.result_prefix}.rank{report['rank']}.json"), report)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
