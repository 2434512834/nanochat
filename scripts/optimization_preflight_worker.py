"""One isolated GPU candidate probe. Launch through optimization_experiments."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from nanochat.common import COMPUTE_DTYPE, compute_cleanup, compute_init
from nanochat.context_policy import resolve_context_policy
from nanochat.gpt import GPT, GPTConfig
from scripts.optimization_experiments import optimizer_storage_report


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(staged, path)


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

    config = Float8LinearConfig.from_recipe_name(recipe)

    def eligible(module: nn.Module, _name: str) -> bool:
        return (isinstance(module, nn.Linear)
                and module.in_features % 16 == 0 and module.out_features % 16 == 0
                and min(module.in_features, module.out_features) >= 128)

    convert_to_float8_training(model, config=config, module_filter_fn=eligible)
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


def _one_update(model, optimizer, scaler, generator, spec, device):
    batch_size = spec["batch_size"]
    sequence_len = spec["model_config"]["sequence_len"]
    vocab_size = spec["model_config"]["vocab_size"]
    accum = spec["grad_accum_steps"]
    nominal_targets = batch_size * sequence_len * accum
    model.zero_grad(set_to_none=True)
    for _ in range(accum):
        x = torch.randint(vocab_size, (batch_size, sequence_len), generator=generator,
                          device=device, dtype=torch.int32)
        y = torch.randint(vocab_size, (batch_size, sequence_len), generator=generator,
                          device=device, dtype=torch.int64)
        if spec.get("independent_documents"):
            # Exercise the same segmented SDPA branch as packed training.
            document_ids = (torch.arange(sequence_len, device=device) // max(1, sequence_len // 2))
            document_ids = document_ids.to(torch.int32).expand(batch_size, -1)
            loss_sum = model(x, y, loss_reduction="sum", document_ids=document_ids,
                             reset_document_positions=spec.get("reset_document_positions", False))
        else:
            loss_sum = model(x, y, loss_reduction="sum")
        loss = loss_sum / nominal_targets
        (scaler.scale(loss) if scaler is not None else loss).backward()
    if scaler is not None:
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)


def probe(spec: dict) -> dict:
    """Run the real model path; this function lives only in a disposable process."""
    stage = "compute_init"
    rank = int(os.environ.get("RANK", "0"))
    resolved_backend = None
    try:
        ddp, rank, local_rank, world_size, device = compute_init("cuda")
        config = GPTConfig(**spec["model_config"])
        torch.manual_seed(spec["model_seed"])
        torch.cuda.manual_seed_all(spec["model_seed"])

        stage = "model_init"
        with torch.device("meta"):
            model = GPT(config)
        model.to_empty(device=device)
        model.init_weights()
        stage = "attention_resolve"
        resolved_backend = model.configure_attention_backend(device, spec["attention_backend"])
        model.context_policy = resolve_context_policy(model.config)
        stage = "fp8_conversion"
        fp8_linear_count = _convert_fp8(model, spec["fp8_recipe"]) if spec.get("fp8") else 0
        stage = "optimizer_init"
        optimizer = model.setup_optimizer(**spec["optimizer"])
        scaler = torch.amp.GradScaler("cuda") if COMPUTE_DTYPE == torch.float16 else None
        stage = "compile"
        train_model = torch.compile(model, dynamic=False) if spec["compile_model"] else model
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
            "compute_dtype": str(COMPUTE_DTYPE), "requested_backend": spec["attention_backend"],
            "resolved_backend": resolved_backend,
            "effective_training_backend": "segmented_sdpa" if spec.get("independent_documents") else resolved_backend,
            "fp8": bool(spec.get("fp8")), "fp8_linear_count": fp8_linear_count,
            "batch_size": spec["batch_size"], "grad_accum_steps": spec["grad_accum_steps"],
            "warmup_updates": spec["warmup_updates"], "steady_updates": spec["steady_updates"],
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
