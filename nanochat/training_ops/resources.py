"""Read-only local capacity checks for the native GPT training routes."""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import replace
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

import psutil
import torch

from nanochat.disk_preflight import checkpoint_policy, filesystem_report, require_persistent_storage
from nanochat.ffn import get_ffn_activation
from nanochat.gpt import GPT
from nanochat.hardware_metrics import nominal_peaks, training_memory_components
from nanochat.model_config import GPTConfig, ffn_width
from nanochat.offline import offline_enabled
from nanochat.training_config import accumulation_plan
from nanochat.training_ops.resource_budget import (
    TrainingBudget, budget_config, forecast, read_budget,
)

__all__ = ["TrainingBudget", "read_budget", "resource_preflight", "live_resources", "oom_advice"]

_MIB = 1024 ** 2


def _limits(values):
    default = dict(reserve_vram_bytes=512 * _MIB, min_cpu_free_bytes=0, min_shared_memory_bytes=0,
                   min_temp_bytes=0, compile_bytes=0, cuda_graph_bytes=0, loss_chunk_size=0,
                   matrix_optimizer="muon")
    optional = {"vram_bytes", "historical_peak_bytes", "historical_tokens_per_second", "supervised_fraction"}
    if not isinstance(values, dict) or values.keys() - default.keys() - optional:
        raise ValueError(f"invalid resource_limit keys: {values}")
    limits = default | values
    for name, value in limits.items():
        if name == "matrix_optimizer":
            if value not in ("muon", "adamw"):
                raise ValueError("matrix_optimizer must be muon or adamw")
        elif name in {"historical_tokens_per_second", "supervised_fraction"}:
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
            if name == "supervised_fraction" and value > 1:
                raise ValueError("supervised_fraction exceeds 1")
        elif type(value) is not int or value < int(name in optional):
            raise ValueError(f"invalid {name}")
    return limits


def _model_inventory(config, dtype, world_size, matrix_optimizer):
    if isinstance(config, dict):
        required = {"vocab_size", "n_layer", "n_head", "n_kv_head", "n_embd", "sequence_len"}
        if missing := required - config.keys():
            raise ValueError(f"missing model dimensions: {sorted(missing)}")
        config = GPTConfig(**config)
    if not isinstance(config, GPTConfig):
        raise ValueError("model_config must be a GPTConfig or its JSON representation")
    if config.compute_dtype not in (None, dtype):
        raise ValueError("resource dtype differs from model_config.compute_dtype")
    config = replace(config, compute_dtype=dtype)
    # Use real layer layouts, padding and optimizer buckets without allocating the model.
    with torch.device("meta"):
        model = GPT(config)
        if model.compute_dtype != torch.float16 and config.embedding_precision != "C":
            model.transformer.wte.to(dtype=model.compute_dtype)
            if model.ngram is not None:
                model.ngram.to(dtype=model.compute_dtype)
    groups = model.setup_optimizer(matrix_optimizer=matrix_optimizer).param_groups
    optimizer, communication, scratch, stacked = 0, 0, 0, 0
    for group in groups:
        params = group["params"]
        if group["kind"] == "muon":
            count = math.ceil(len(params) / world_size)
            p = params[0]
            nbytes = p.numel() * p.element_size()
            optimizer += count * (p.numel() + max(p.shape)) * p.element_size()
            stacked += count * nbytes
            if world_size > 1:
                communication += count * world_size * nbytes
            scratch = max(scratch, 4 * count * nbytes)
        else:
            for p in params:
                shards = world_size if p.numel() >= 1024 else 1
                if shards > 1 and p.shape[0] % shards:
                    raise ValueError(f"AdamW parameter {list(p.shape)} cannot be sharded over {shards} ranks")
                shard_size = p.numel() // shards
                width = 4 if group.get("state_dtype") == "float32" else p.element_size()
                optimizer += 2 * shard_size * width
                if shards > 1:
                    communication += shard_size * p.element_size()
                scratch = max(scratch, 3 * shard_size * width)
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    gradients = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    buffers = sum(p.numel() * p.element_size() for p in model.buffers())
    components = dict(weights=weights, gradients=gradients, optimizer_state=optimizer,
                      extra_master_weights=0, buffers=buffers, communication=communication,
                      optimizer_temporary=scratch + stacked)
    return model, components


def _components(model, fixed, batch, length, backend, limits, cuda):
    c = model.config
    tokens, width = batch * length, model.compute_dtype.itemsize
    qkv = (c.n_head + 2 * c.n_kv_head) * c.attention_head_dim
    mlp = ffn_width(c) * (3 if get_ffn_activation(c.ffn_activation).gated else 2)
    if c.experts:
        mlp = max(mlp, (c.expert_hidden_dim or ffn_width(c)) * 3 * (c.expert_top_k + int(c.shared_expert)))
    # Materialized activations, one attention workspace and dense CE are modeled
    # separately. Actual autograd saves and fused kernels require a measured peak.
    activations = tokens * c.n_layer * width * (6 * c.n_embd + mlp + qkv)
    keys = min(length, c.dsa_top_k or c.qsa_budget or length)
    workspace = (tokens * c.n_head * 4 if backend and backend.startswith("fa")
                 else tokens * c.n_head * keys * 4)
    projected = min(tokens, limits["loss_chunk_size"] or tokens)
    logits = projected * model.lm_head.weight.shape[0] * width
    ce = projected * c.vocab_size * 4
    return fixed | dict(activations=activations, attention_workspace=workspace,
                        logits=logits, cross_entropy=ce, training_kv_cache=0,
                        compilation=limits["compile_bytes"], cuda_graph=limits["cuda_graph_bytes"],
                        reserve=limits["reserve_vram_bytes"] if cuda else 0)


def _inventory(device, world_size, dtype, blockers):
    ram = psutil.virtual_memory()
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    hardware = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                    cpu_count=cpu_count, cpu_total_bytes=ram.total, cpu_available_bytes=ram.available,
                    loader_workers_upper_bound=max(0, (cpu_count or 1) // world_size - 1),
                    loader_throughput="NOT VERIFIED", gpus=[])
    if device.type == "cuda":
        if device.index is not None and world_size != 1:
            raise ValueError("use device=cuda for multiple local ranks")
        count = torch.cuda.device_count()
        if count < world_size:
            blockers.append(f"need {world_size} local CUDA devices, found {count}")
        indices = range(min(count, world_size)) if device.index is None else [device.index]
        for index in indices:
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                blockers.append(f"CUDA device {index} is unavailable")
                continue
            free, total = torch.cuda.mem_get_info(index)
            capability = torch.cuda.get_device_capability(index)
            name = torch.cuda.get_device_name(index)
            gpu = dict(index=index, name=name, capability=list(capability),
                       free_bytes=free, total_bytes=total, bf16=capability >= (8, 0),
                       fp16=capability >= (5, 3), nominal=nominal_peaks(name, dtype))
            hardware["gpus"].append(gpu)
            if (dtype == torch.bfloat16 and not gpu["bf16"]) or (dtype == torch.float16 and not gpu["fp16"]):
                blockers.append(f"{name} does not support requested {dtype}")
    elif device.type != "cpu":
        blockers.append(f"unsupported training device: {device}")
    return hardware


def _backend(model, requested, device, gpus, blockers):
    # configure_attention_backend loads FA3. Never permit an implicit download.
    if device.type == "cuda" and not gpus:
        return None
    sparse = model.config.dsa_top_k or model.config.qsa_budget or model.config.attention_variant
    if device.type == "cuda" and not sparse and requested in {"auto", "fa3"} and not offline_enabled():
        blockers.append("NANOCHAT_OFFLINE=1 is required for local FA3/auto kernel inspection")
        return None
    devices = [torch.device("cuda", gpu["index"]) for gpu in gpus] or [device]
    try:
        backends = {model.configure_attention_backend(target, requested=requested) for target in devices}
    except (ImportError, RuntimeError, ValueError) as exc:
        blockers.append(f"attention backend {requested}: {exc}")
        return None
    if len(backends) != 1:
        blockers.append("ranks selected different attention backends")
    return sorted(backends)[0]


def _storage(path, fixed, ranks, policy, limits, blockers):
    directory = filesystem_report(path)
    if policy["persistent"]:
        try:
            require_persistent_storage(directory)
        except (PermissionError, ValueError) as exc:
            blockers.append(str(exc))
    if not directory["writable"]:
        blockers.append(f"checkpoint path not writable: {path}")
    temporary = filesystem_report(tempfile.gettempdir())
    shared = filesystem_report("/dev/shm") if Path("/dev/shm").is_dir() else None
    weights, optimizer = fixed["weights"], ranks * fixed["optimizer_state"]
    estimated = max(policy["estimated_version_bytes"], math.ceil((weights + optimizer) * 1.25) + ranks * 16 * _MIB)
    future = estimated * policy["future_versions"] + policy["reserve_bytes"]
    needs = {}
    for report, size, name in ((directory, future, "checkpoint"),
                               (temporary, limits["min_temp_bytes"], "temporary"),
                               (shared, limits["min_shared_memory_bytes"], "shared memory")):
        if not size:
            continue
        if report is None or not report["writable"]:
            blockers.append(f"{name} unavailable or read-only")
            continue
        # Concurrent reservations on the same device add up. Free space across
        # unrelated mounts must never be pooled for a single atomic save.
        request = needs.setdefault(str(report["device"]), dict(required_bytes=0, free_bytes=report["free_bytes"],
                                                              purposes=[]))
        request["required_bytes"] += size
        request["free_bytes"] = min(request["free_bytes"], report["free_bytes"])
        request["purposes"].append(name)
    for item in needs.values():
        if item["required_bytes"] > item["free_bytes"]:
            blockers.append(f"insufficient disk space for {item['purposes']}: "
                            f"need {item['required_bytes']} bytes, free {item['free_bytes']}")
    return dict(checkpoint=directory, temporary=temporary, shared_memory=shared, by_device=needs,
                model_bytes=weights, optimizer_bytes=optimizer, estimated_version_bytes=estimated,
                future_versions=policy["future_versions"], required_free_bytes=future,
                policy=policy, existing_files_already_charged=True)


def _divisors(rows):
    # Divisors preserve the global batch exactly, even for non-powers of two.
    sizes = set()
    for divisor in range(1, math.isqrt(rows) + 1):
        if rows % divisor == 0:
            sizes.update((divisor, rows // divisor))
    return sizes


def oom_advice(micro_batch, sequence_len, global_batch_tokens, world_size=1):
    """Never query the failed CUDA context or retry an interrupted optimizer."""
    accumulation_plan(global_batch_tokens, micro_batch, sequence_len, world_size)
    rows = global_batch_tokens // (world_size * sequence_len)
    smaller = sorted((n for n in _divisors(rows) if n < micro_batch), reverse=True)
    return dict(status="BLOCKED", recovery="stop and restore the last verified complete checkpoint",
                retry_current_step=False, publish_partial_state=False, bitwise_replay_guaranteed=False,
                global_batch_tokens=global_batch_tokens, candidates=[
                    dict(micro_batch=n, accumulation_steps=rows // n) for n in smaller],
                reason=None if smaller else "no smaller exact micro batch; replan the workload")


def _candidates(requested, rows, estimate, capacity):
    sizes = _divisors(rows) | {requested}
    return [dict(micro_batch=size, accumulation_steps=rows // size if rows % size == 0 else None,
                 preserves_global_batch=rows % size == 0, estimated_bytes=amount, fits=amount <= capacity)
            for size in sorted(sizes)
            for amount in [estimate(size)]]


def _plan(config, hardware, limits, fixed, model, backend, device, length, micro_batch, tokens, ranks,
          blockers, warnings):
    rows, remainder = divmod(tokens, ranks * length)
    try:
        _, _, accumulation_steps = accumulation_plan(tokens, micro_batch, length, ranks)
    except ValueError as exc:
        blockers.append(str(exc))
        accumulation_steps = None
    cuda = device.type == "cuda"
    if cuda:
        capacity = min((g["free_bytes"] for g in hardware["gpus"]), default=0)
        capacity = min(capacity, limits.get("vram_bytes", capacity))
    else:
        capacity = hardware["cpu_available_bytes"] // ranks
    if hardware["cpu_available_bytes"] < limits["min_cpu_free_bytes"]:
        blockers.append("CPU available memory below minimum")

    def components(size):
        return _components(model, fixed, size, length, backend, limits, cuda)

    candidates = (_candidates(micro_batch, rows, lambda n: sum(components(n).values()), capacity)
                  if rows and not remainder else [])
    recommended = max((item["micro_batch"] for item in candidates
                       if item["fits"] and item["preserves_global_batch"]), default=None)
    breakdown = components(micro_batch)
    estimate = sum(breakdown.values())
    if estimate > capacity:
        blockers.append(f"theoretical training memory {estimate} exceeds per-rank capacity {capacity}")
    if limits.get("historical_peak_bytes", 0) > capacity:
        blockers.append("supplied historical peak exceeds current per-rank capacity")
    risk = "HIGH" if estimate > capacity else ("MEDIUM" if estimate >= 0.85 * capacity else "LOW")
    if model.config.attention_variant or model.config.use_mla or model.config.dsa_top_k or model.config.qsa_budget:
        warnings.append("specialized attention workspace and FLOPs are approximations")
    memory = dict(theoretical_bytes=estimate, components_bytes=breakdown, capacity_bytes=capacity,
                  inference_kv_bytes=model.kv_bytes_per_token() * micro_batch * length,
                  historical_peak_bytes=limits.get("historical_peak_bytes"), measured_peak_bytes=None,
                  risk=risk, micro_batch_candidates=candidates, max_suggested_micro_batch=recommended)
    if recommended is not None and recommended != micro_batch:
        warnings.append("changing micro batch may change the numerical trajectory")
    per_step = model.estimate_flops(sequence_len=length) * tokens
    fraction = limits.get("supervised_fraction")
    speed = limits.get("historical_tokens_per_second")
    estimate_config = dict(config)
    if speed:
        estimate_config["expected_step_seconds"] = max(config["expected_step_seconds"], tokens / speed)
    elif "planned_steps" in config:
        warnings.append("training ETA uses configured step seconds, no historical throughput supplied")
    projection = forecast(estimate_config, used={"steps": 0, "input_tokens": 0}, seconds=0, gpu_seconds=0,
                          gpu_count=ranks if cuda else 0)
    planned = config.get("planned_steps")
    remaining = projection["remaining_wall_seconds"]
    if remaining is not None:
        duration = (planned or 1) * projection["expected_step_seconds"] + projection["reserve_seconds"]
        if remaining <= duration:
            blockers.append(f"{projection['limiting_clock']} cannot cover planned training and reserves")
    for name, amount in (("steps", planned or 1), ("input_tokens", (planned or 1) * tokens),
                         ("flops", (planned or 1) * per_step)):
        if "max_" + name in config and amount > config["max_" + name]:
            blockers.append(f"max_{name} cannot cover {amount}")
    if "planned_input_tokens" in config and planned and planned * tokens != config["planned_input_tokens"]:
        blockers.append("planned_input_tokens disagrees with global batch and planned_steps")
    if fraction and "max_supervised_tokens" in config and math.ceil((planned or 1) * tokens * fraction) > config["max_supervised_tokens"]:
        blockers.append("estimated supervision exceeds max_supervised_tokens")
    projection.update(global_batch_tokens=tokens, flops_per_step=per_step,
                      accumulation_steps=accumulation_steps,
                      estimated_supervised_tokens_per_step=round(tokens * fraction) if fraction else None,
                      estimated_tokens_per_second=speed, estimated_gpu_hours=(
                          projection["estimated_training_seconds"] * ranks / 3600
                          if cuda and "estimated_training_seconds" in projection else None))
    return memory, projection


def resource_preflight(model_config, checkpoint_dir, *, micro_batch, sequence_len, global_batch_tokens,
                       world_size=1, device="cuda", dtype="bfloat16", attention_backend="auto",
                       resource_limit=None, checkpoint=None, training_budget=None):
    blockers, warnings = [], []
    result = dict(blockers=blockers, warnings=warnings, memory={}, budget={}, storage={}, hardware={})
    try:
        for key, value in dict(micro_batch=micro_batch, sequence_len=sequence_len,
                               global_batch_tokens=global_batch_tokens, world_size=world_size).items():
            if type(value) is not int or not 1 <= value <= 2 ** 40:
                raise ValueError(f"invalid {key}")
        limits = _limits({} if resource_limit is None else resource_limit)
        policy = checkpoint_policy({} if checkpoint is None else checkpoint)
        config = budget_config({} if training_budget is None else training_budget)
        device = torch.device(device)
        with redirect_stdout(sys.stderr):
            model, fixed = _model_inventory(model_config, dtype, world_size, limits["matrix_optimizer"])
        hardware = _inventory(device, world_size, model.compute_dtype, blockers)
        result["hardware"] = hardware
        backend = _backend(model, attention_backend or "auto", device, hardware["gpus"], blockers)
        hardware.update(requested_backend=attention_backend, selected_backend=backend,
                        kernel_execution="NOT VERIFIED", compute_dtype=dtype)
        result["storage"] = _storage(checkpoint_dir, fixed, world_size, policy, limits, blockers)
        result["memory"], result["budget"] = _plan(
            config, hardware, limits, fixed, model, backend, device, sequence_len, micro_batch,
            global_batch_tokens, world_size, blockers, warnings)
        warnings.append("capacity model only, no current workload measured")
    except (ValueError, OSError, RuntimeError, TypeError, OverflowError, ImportError, AssertionError) as exc:
        blockers.append(f"{type(exc).__name__}: {exc}")
    result["status"] = "BLOCKED" if blockers else ("READY_WITH_WARNINGS" if warnings else "READY")
    return result


def live_resources(model, optimizer, device, checkpoint_dir):
    """Observe at a completed optimizer boundary. Never resets allocator peaks."""
    device = torch.device(device)
    report = training_memory_components(model, optimizer, device)
    report["cpu_rss_bytes"] = psutil.Process().memory_info().rss
    report["disk_free_bytes"] = filesystem_report(checkpoint_dir)["free_bytes"]
    if device.type == "cuda":
        report.update(measured_peak_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      free_vram_bytes=torch.cuda.mem_get_info(device)[0])
    return report
