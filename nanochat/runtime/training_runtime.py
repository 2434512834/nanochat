"""Shared validation and distributed helpers for training entry points."""

from __future__ import annotations

import inspect
import math

import torch
import torch.distributed as dist

from nanochat.runtime import training_validation as _training_validation

optional_finite_float = _training_validation.optional_finite_float
require_bool = _training_validation.require_bool
require_finite_float = _training_validation.require_finite_float
require_int = _training_validation.require_int

GRADIENT_SYNC_MODES = ("per_param", "bucketed")


def optional_nonempty_string(value, source):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source} must be a non-empty string or null")
    return value


def require_mapping(value, source):
    if not isinstance(value, dict):
        raise ValueError(f"{source} must be an object")
    return value


def require_matching(value, expected, source, *, runtime_source="runtime"):
    if value != expected:
        raise ValueError(
            f"{source} differs from {runtime_source}: saved={value!r}, expected={expected!r}"
        )
    return value


def require_resume_cursor(value, source, *, minimum=1):
    """Validate a persisted step/cursor without accepting booleans as integers."""
    return require_int(value, source, minimum=minimum)


def nonfinite_grad_flag(parameters, *, device=None):
    """Return one device-resident flag without synchronizing once per parameter."""
    flag = None
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        if hasattr(grad, "to_local"):
            grad = grad.to_local()
        current = torch.logical_not(torch.isfinite(grad).all())
        flag = current if flag is None else torch.logical_or(flag, current)
    if flag is not None:
        return flag
    if device is None:
        device = "cpu"
    return torch.zeros((), dtype=torch.bool, device=device)


def reduce_mean_and_any(
    value,
    local_bad,
    *,
    world_size,
    distributed,
):
    """Reduce one scalar mean and one boolean flag with a single SUM collective."""
    if not isinstance(distributed, bool):
        raise TypeError("distributed must be a bool")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not distributed and world_size != 1:
        raise ValueError("non-distributed reduction requires world_size=1")
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise ValueError("value must be a scalar tensor")
    if isinstance(local_bad, torch.Tensor):
        if local_bad.numel() != 1:
            raise ValueError("local_bad must be a scalar tensor or bool")
        bad = local_bad.to(device=value.device, dtype=torch.float32)
    elif isinstance(local_bad, bool):
        bad = torch.tensor(
            int(local_bad),
            device=value.device,
            dtype=torch.float32,
        )
    else:
        raise TypeError("local_bad must be a scalar tensor or bool")
    payload = torch.stack((value.float().reshape(()), bad.reshape(())))
    if distributed:
        dist.all_reduce(payload, op=dist.ReduceOp.SUM)
    mean = payload[0] / world_size
    return mean, bool(payload[1].item() != 0.0)


def _all_reduce_gradient_bucket(bucket, *, world_size):
    if not bucket:
        return
    flat = torch.cat([grad.reshape(-1) for grad in bucket])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world_size)
    offset = 0
    for grad in bucket:
        numel = grad.numel()
        grad.copy_(flat[offset : offset + numel].view_as(grad))
        offset += numel


def average_gradients(
    parameters,
    *,
    world_size,
    enabled=True,
    strategy="per_param",
    bucket_size_mb=25.0,
):
    """Average replicated gradients exactly once before global-norm clipping."""
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a bool")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not enabled:
        return False
    if strategy not in GRADIENT_SYNC_MODES:
        raise ValueError(f"gradient sync strategy must be one of: {', '.join(GRADIENT_SYNC_MODES)}")
    if (
        isinstance(bucket_size_mb, bool)
        or not isinstance(bucket_size_mb, (int, float))
        or not math.isfinite(float(bucket_size_mb))
        or float(bucket_size_mb) <= 0.0
    ):
        raise ValueError("gradient sync bucket size must be a positive finite number")
    if strategy == "per_param":
        for parameter in parameters:
            grad = parameter.grad
            if grad is None:
                continue
            if hasattr(grad, "to_local"):
                grad = grad.to_local()
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            grad.div_(world_size)
        return True

    max_bytes = int(float(bucket_size_mb) * 1024 * 1024)
    buckets = {}
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        if hasattr(grad, "to_local"):
            grad = grad.to_local()
        if grad.is_sparse:
            raise ValueError("bucketed gradient sync does not support sparse gradients")
        key = (grad.device, grad.dtype)
        bucket, bucket_bytes = buckets.get(key, ([], 0))
        grad_bytes = grad.numel() * grad.element_size()
        if bucket and bucket_bytes + grad_bytes > max_bytes:
            _all_reduce_gradient_bucket(bucket, world_size=world_size)
            buckets.pop(key, None)
            bucket, bucket_bytes = [], 0
        if grad_bytes > max_bytes:
            _all_reduce_gradient_bucket([grad], world_size=world_size)
            buckets.pop(key, None)
            continue
        bucket.append(grad)
        bucket_bytes += grad_bytes
        buckets[key] = (bucket, bucket_bytes)
    for bucket, _bucket_bytes in buckets.values():
        _all_reduce_gradient_bucket(bucket, world_size=world_size)
    return True


def host_to_device_tensor(
    data,
    *,
    dtype,
    device=None,
    pin_memory=False,
    non_blocking=False,
):
    """Create a tensor from host data with optional pinned CPU staging."""
    if not isinstance(pin_memory, bool):
        raise TypeError("pin_memory must be a bool")
    if not isinstance(non_blocking, bool):
        raise TypeError("non_blocking must be a bool")
    if device is None:
        return torch.tensor(data, dtype=dtype)
    device = torch.device(device)
    if device.type == "cuda" and pin_memory:
        tensor = torch.tensor(data, dtype=dtype, pin_memory=True)
        return tensor.to(device=device, non_blocking=non_blocking)
    return torch.tensor(data, dtype=dtype, device=device)


def resolve_adamw_fused_bool(policy, *, parameters, device_type):
    """Resolve off/on/auto into the boolean expected by torch.optim.AdamW."""
    if policy is None:
        policy = "off"
    if policy not in {"off", "on", "auto"}:
        raise ValueError("adamw_fused must be 'off', 'on', or 'auto'")
    supports_fused = "fused" in inspect.signature(torch.optim.AdamW).parameters
    if policy == "off":
        return False
    params = list(parameters)
    all_cuda = device_type == "cuda" and all(param.device.type == "cuda" for param in params)
    if policy == "on":
        if not supports_fused:
            raise RuntimeError("torch.optim.AdamW in this environment has no fused= option")
        if not all_cuda:
            raise RuntimeError("--adamw-fused=on requires all AdamW parameters on CUDA")
        return True
    return supports_fused and all_cuda
