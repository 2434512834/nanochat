"""Collective admission and monitoring for explicitly configured BASE workers."""

import hashlib
import json
import os
import secrets
import tempfile
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from nanochat.distributed.resources import adamw_sharded, estimate_memory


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
    with ExitStack() as cleanup:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            marker = cleanup.enter_context(tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=".rank-probe-"))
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
    replicated, routed = [], Counter()
    for name, shape, _, trainable in layout:
        if config.expert_parallel > 1 and ".mlp.experts." in name:
            routed[shape, trainable] += 1
        else:
            replicated.append((shape, 1, trainable))
    if any(count % config.expert_parallel for count in routed.values()):
        raise ValueError("Expert parameter shapes differ across owners")
    private = [(shape, count // config.expert_parallel, trainable) for (shape, trainable), count in routed.items()]
    components = estimate_memory(config, replicated,
                                 sum(p.numel() * p.element_size() for p in model.buffers()),
                                 private_shapes=private)
    required = sum(components.values())
    if min(rank["free_bytes"] for rank in inventory) < required:
        raise MemoryError(f"parallel preflight requires {required} bytes per rank: {components}, ranks={inventory}")
    return {"ranks": inventory, "estimated_bytes": components, "required_bytes": required}


def prepare_optimizer(config, model, optimizer, device):
    world = dist.get_world_size()
    for group in optimizer.param_groups:
        if group["kind"] == "adamw":
            for p in group["params"]:
                adamw_sharded(p.shape, world)
    if config.fsdp:
        from nanochat.distributed.fsdp import make_optimizer
        return model, make_optimizer(optimizer)
    if config.reducer == "native":
        return model, optimizer
    from nanochat.distributed.reducer import wrap_ddp
    return wrap_ddp(model, optimizer, device, config.bucket_cap_mb)


def ddp_microbatch(model, x, y, options, denominator, *, sync, profile):
    """DDP.no_sync must enclose both forward and backward of all early microbatches."""
    with nullcontext() if sync else model.no_sync():
        with torch.profiler.record_function("nanochat.train.forward") if profile else nullcontext():
            loss_sum = model(x, y, loss_reduction="sum", **options)
        components = None
        if isinstance(loss_sum, tuple):
            loss_sum, components = loss_sum
        with torch.profiler.record_function("nanochat.train.backward") if profile else nullcontext():
            (loss_sum / denominator).backward()
    if components is not None:
        return loss_sum.detach(), components
    return loss_sum.detach()
