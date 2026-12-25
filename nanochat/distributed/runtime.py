"""Collective admission and monitoring for explicitly configured BASE workers."""

import hashlib
import json
import os
import secrets
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist


def _gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def _agree(value, name):
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, default=str).encode()).hexdigest()
    copies = _gather(digest)
    if len(set(copies)) != 1:
        raise RuntimeError(f"ranks disagree about {name}: {copies}")


def _probe_directory(directory):
    # Different nodes may mount private disks at the same path. Prove both
    # directions of visibility with a distinct, short-lived marker per rank.
    marker = None
    try:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            marker = tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=".rank-probe-")
            token = secrets.token_hex(16)
            marker.write(token)
            marker.flush()
            os.fsync(marker.fileno())
            local = (Path(marker.name).name, token, None)
        except OSError as exc:
            local = (None, None, str(exc))
        peers = _gather(local)
        problem = None
        for rank, (name, expected, error) in enumerate(peers):
            try:
                if error or (directory / name).read_text(encoding="ascii") != expected:
                    problem = f"rank {rank} marker unavailable: {error}"
                    break
            except (OSError, UnicodeError) as exc:
                problem = f"rank {rank} marker read failed: {exc}"
                break
        errors = _gather(problem)
        if any(errors):
            raise RuntimeError(f"all ranks require the same writable checkpoint directory: {errors}")
    finally:
        if marker is not None:
            marker.close()


def admit_workers(config, args, device, checkpoint_dir):
    if not dist.is_initialized() or dist.get_world_size() != config.data_parallel:
        raise RuntimeError("configured data group was not initialized")
    if (device.type, dist.get_backend()) not in (("cuda", "nccl"), ("cpu", "gloo")):
        raise RuntimeError("parallel BASE requires NCCL/CUDA or Gloo/CPU")
    if device.type == "cuda" and not config.activation_mib:
        raise ValueError("set activation_mib from a matching single-GPU peak before CUDA launch")
    if config.fsdp and device.type != "cuda":
        raise ValueError("block FSDP2 requires CUDA and NCCL")
    _agree([config.contract(), vars(args), str(checkpoint_dir), device.type,
            os.getenv("NANOCHAT_DATASET_DIR"), os.getenv("NANOCHAT_DATASET_SHA256"),
            os.getenv("NANOCHAT_STRICT_REPLAY"), os.getenv("TORCHELASTIC_RUN_ID"),
            os.getenv("TORCHELASTIC_RESTART_COUNT"), torch.__version__], "launch contract")
    _probe_directory(Path(checkpoint_dir))


def snapshot(device):
    local = {"rank": dist.get_rank(), "local_rank": int(os.environ["LOCAL_RANK"])}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        local.update(free_bytes=free, total_bytes=total, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return _gather(local)


def preflight(config, args, model, dtype, device, checkpoint_id=None):
    """Run before materialization. This is a planning estimate, not an OOM guarantee."""
    config.check_model(args, model, dtype)
    layout = [(name, tuple(p.shape), str(p.dtype), p.requires_grad) for name, p in model.named_parameters()]
    _agree([layout, vars(args), str(dtype), checkpoint_id], "model, restored settings or checkpoint identity")
    inventory = snapshot(device)
    if device.type != "cuda":
        return {"ranks": inventory, "memory_estimate": None}
    # Budget the pre-EP full replica, FP32 masters, persistent gradients and
    # two full FP32 moments. This intentionally does not assume 1/world savings.
    elements = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    matrices = {}
    for p in model.parameters():
        if p.requires_grad and p.ndim == 2:
            matrices[tuple(p.shape)] = matrices.get(tuple(p.shape), 0) + 1
    world = config.data_parallel
    padded = sum(((n + world - 1) // world) * world * a * b for (a, b), n in matrices.items())
    polar = max((((n + world - 1) // world) * (3 * a * b + 4 * min(a, b) ** 2)
                 for (a, b), n in matrices.items()), default=0)
    components = {
        "parameters": 4 * elements, "gradients": 4 * trainable, "moments": 8 * trainable,
        "buffers": sum(p.numel() * p.element_size() for p in model.buffers()),
        "ddp_buckets": 4 * trainable if config.reducer == "ddp" else 0,
        "gather_and_scatter": 4 * (padded + 2 * padded // world),
        "polar_workspace": 4 * polar if args.matrix_optimizer == "muon" else 0,
        "activations_and_workspace": config.activation_mib << 20, "reserve": config.reserve_mib << 20,
    }
    required = sum(components.values())
    if min(rank["free_bytes"] for rank in inventory) < required:
        raise MemoryError(f"parallel preflight requires {required} bytes per rank: {components}, ranks={inventory}")
    return {"ranks": inventory, "estimated_bytes": components, "required_bytes": required}


def prepare_optimizer(config, model, optimizer, device):
    world = dist.get_world_size()
    for group in optimizer.param_groups:
        if group["kind"] == "adamw":
            for p in group["params"]:
                if p.numel() >= 1024 and p.shape[0] % world:
                    raise ValueError(f"AdamW shape {tuple(p.shape)} cannot be row-sharded over {world} ranks")
    if config.fsdp:
        from nanochat.distributed.fsdp import make_optimizer
        return model, make_optimizer(optimizer)
    if config.reducer == "native":
        return model, optimizer
    from nanochat.distributed.reducer import wrap_ddp
    return wrap_ddp(model, optimizer, device, config.bucket_cap_mb)


def ddp_microbatch(model, x, y, docs, options, denominator, *, sync, reset_positions, profile):
    """DDP.no_sync must enclose both forward and backward of all early microbatches."""
    if docs is not None:
        options = dict(options, document_ids=docs, reset_document_positions=reset_positions)
    with nullcontext() if sync else model.no_sync():
        with torch.profiler.record_function("nanochat.train.forward") if profile else nullcontext():
            loss_sum = model(x, y, loss_reduction="sum", **options)
        with torch.profiler.record_function("nanochat.train.backward") if profile else nullcontext():
            (loss_sum / denominator).backward()
    return loss_sum.detach()
