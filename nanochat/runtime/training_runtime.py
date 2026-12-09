"""Shared validation and distributed helpers for training entry points."""

from __future__ import annotations

import inspect
import math
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from nanochat.runtime import training_validation as _training_validation

optional_finite_float = _training_validation.optional_finite_float
require_bool = _training_validation.require_bool
require_finite_float = _training_validation.require_finite_float
require_int = _training_validation.require_int

GRADIENT_SYNC_MODES = ("per_param", "bucketed")
TRAINING_ATTENTION_BACKENDS = ("sdpa", "fa2", "fa3")
_GRADIENT_REDUCTION_DTYPES = {
    torch.float16: torch.float32,
    torch.bfloat16: torch.float32,
    torch.float32: torch.float64,
}


def add_training_attention_argument(parser):
    parser.add_argument(
        "--attention-backend",
        choices=TRAINING_ATTENTION_BACKENDS,
        help="attention backend for training and loss evaluation (required on CUDA; SDPA on CPU/MPS)",
    )


def configure_training_attention(args, parser, *, device_type, resources):
    from nanochat.model.flash_attention import attention_backend

    if args.attention_backend is None:
        if device_type == "cuda":
            parser.error("CUDA training requires --attention-backend=sdpa, fa2, or fa3")
        args.attention_backend = "sdpa"
    if args.attention_backend != "sdpa" and device_type != "cuda":
        parser.error(f"--attention-backend={args.attention_backend} requires CUDA")
    try:
        resources.enter_context(attention_backend(args.attention_backend))
    except RuntimeError as exc:
        parser.error(f"--attention-backend={args.attention_backend}: {exc}")


def validate_training_attention(backend, *, model_config, device, dtype):
    from nanochat.model.flash_attention import explain_attention_backend

    expected = {
        "sdpa": "torch_sdpa",
        "fa2": "flash_attention_2",
        "fa3": "flash_attention_3",
    }[backend]
    global_tokens = (
        model_config.global_attention_tokens
        if model_config.attention_pattern == "local_global_tokens"
        else 0
    )
    try:
        resolved, reason = explain_attention_backend(
            device=device,
            dtype=dtype,
            head_dim=model_config.n_embd // model_config.n_head,
            global_tokens=global_tokens,
        )
    except RuntimeError as exc:
        raise SystemExit(f"--attention-backend={backend}: {exc}") from exc
    if resolved != expected:
        raise SystemExit(f"--attention-backend={backend}: {reason}")
    return resolved, reason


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


def reduce_supervised_token_loss(loss_sum, valid_tokens, *, distributed, empty_message):
    """Combine the loss numerator and integer token count for one update."""
    loss_sum = loss_sum.clone()
    valid_tokens = valid_tokens.clone()
    if distributed:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(valid_tokens, op=dist.ReduceOp.SUM)
    token_count = int(valid_tokens.item())
    if token_count < 1:
        raise RuntimeError(empty_message)
    return loss_sum / valid_tokens, valid_tokens, token_count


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


def clip_grad_norm_and_check_(parameters, max_norm):
    """Return the pre-clip norm and a device flag for the rank-wide update guard."""
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    if hasattr(norm, "to_local"):
        norm = norm.to_local()
    return norm, ~torch.isfinite(norm)


def synchronize_training_step(device, *, scope="device"):
    """Fence the measured training work while allowing independent CUDA work to overlap."""
    if device.type != "cuda":
        return
    if scope == "consumer":
        torch.cuda.current_stream(device).synchronize()
    else:
        torch.cuda.synchronize(device)


def compile_base_training_model(model, *, mode, device):
    if device.type == "cuda" and mode in {"reduce-overhead", "max-autotune"}:
        # Forward activations are consumed by backward in the same microbatch.
        # Use Inductor's per-callable CUDA Graph buffers; the shared Trees
        # pool in PyTorch 2.9 can reclaim saved activations before backward.
        options = torch._inductor.list_mode_options(mode)
        return torch.compile(model, dynamic=False, options={**options, "triton.cudagraph_trees": False})
    return torch.compile(model, dynamic=False, mode=mode)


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
    return mean, bool(((payload[1] != 0.0) | ~torch.isfinite(mean)).item())


def _reduce_gradient_mean_(tensor, world_size):
    # BF16 gradients travel as FP32, which has the same exponent range.
    # Prescale those sums. FP32 gradients travel as FP64 to preserve subnormals
    # and avoid intermediate SUM overflow even close to the FP32 maximum.
    prescale = tensor.dtype == torch.float32
    if prescale:
        tensor.div_(world_size)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    if not prescale:
        tensor.div_(world_size)


def _average_gradient_tensor_(tensor, world_size):
    mean = tensor.to(dtype=_GRADIENT_REDUCTION_DTYPES.get(tensor.dtype, tensor.dtype))
    _reduce_gradient_mean_(mean, world_size)
    if mean is not tensor:
        tensor.copy_(mean)


def _all_reduce_gradient_bucket(bucket, *, world_size):
    if not bucket:
        return
    first = bucket[0]
    dtype = _GRADIENT_REDUCTION_DTYPES.get(first.dtype, first.dtype)
    flat = torch.empty(sum(grad.numel() for grad in bucket), dtype=dtype, device=first.device)
    torch.cat([grad.reshape(-1) for grad in bucket], out=flat)
    _reduce_gradient_mean_(flat, world_size)
    offset = 0
    for grad in bucket:
        numel = grad.numel()
        grad.copy_(flat[offset : offset + numel].view_as(grad))
        offset += numel


def require_consistent_gradients(gradients, *, device, world_size, reject_sparse=False):
    """Check tensor presence in replica order before any per-tensor collective."""
    sparse_bucket = reject_sparse and any(grad is not None and grad.is_sparse for grad in gradients)
    presence = torch.tensor(
        [*(grad is not None for grad in gradients), sparse_bucket],
        dtype=torch.int32, device=device,
    )
    dist.all_reduce(presence, op=dist.ReduceOp.SUM)
    counts = presence[:-1]
    mismatched = (counts != 0) & (counts != world_size)
    if bool(mismatched.any() | (presence[-1] != 0)):
        if bool(mismatched.any()):
            slots = mismatched.nonzero().flatten().tolist()
            raise RuntimeError(f"gradient presence differs across ranks for parameter indices {slots}")
        raise ValueError("bucketed gradient sync does not support sparse gradients")


def average_gradients(
    parameters,
    *,
    world_size,
    enabled=True,
    strategy="per_param",
    bucket_size_mb=25.0,
):
    """Average gradients of the same ordered replica parameters on every rank."""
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
    parameters = tuple(parameters)
    if not parameters:
        return True

    gradients = [parameter.grad for parameter in parameters]
    gradients = [grad.to_local() if hasattr(grad, "to_local") else grad for grad in gradients]
    require_consistent_gradients(
        gradients, device=parameters[0].device, world_size=world_size, reject_sparse=strategy == "bucketed",
    )

    if strategy == "per_param":
        for grad in gradients:
            if grad is not None:
                _average_gradient_tensor_(grad, world_size)
        return True

    max_bytes = int(float(bucket_size_mb) * 1024 * 1024)
    buckets = {}
    for grad in gradients:
        if grad is None:
            continue
        key = (grad.device, grad.dtype)
        bucket, bucket_bytes = buckets.get(key, ([], 0))
        dtype = _GRADIENT_REDUCTION_DTYPES.get(grad.dtype, grad.dtype)
        grad_bytes = grad.numel() * dtype.itemsize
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


HARDWARE_PRESETS = ("off", "auto", "a800", "a100", "4090")
_CUDA_PRESETS = frozenset({"a800", "a100", "4090"})
EXPERIMENTAL_HARDWARE_EVIDENCE = "experimental_unbenchmarked"


@dataclass(frozen=True)
class BaseTrainingHardwareDefaults:
    compile_mode: str
    adamw_fused: str
    loss_impl_legacy: str
    loss_impl_fsdp2: str
    activation_checkpointing_mode: str
    async_dataloader: bool
    dataloader_prefetch: int
    gradient_sync: str
    gradient_sync_bucket_mb: float
    memory_runtime_overhead_gib: float
    async_checkpoint_fsdp2: bool
    required_extra: str
    notes: tuple[str, ...]


@dataclass(frozen=True)
class AppliedHardwareDefaults:
    requested: str
    resolved: str
    applied: dict[str, Any]
    required_extra: str | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class PostTrainingHardwareDefaults:
    compile_mode: str
    adamw_fused: str
    loss_impl: str | None
    async_dataloader: bool
    dataloader_prefetch: int
    gradient_sync: str
    gradient_sync_bucket_mb: float
    pinned_host_transfer: bool
    required_extra: str
    notes: tuple[str, ...]


_BASE_DEFAULTS = {
    "a800": BaseTrainingHardwareDefaults(
        compile_mode="default",
        adamw_fused="auto",
        loss_impl_legacy="liger_fused",
        loss_impl_fsdp2="chunked",
        activation_checkpointing_mode="none",
        async_dataloader=True,
        dataloader_prefetch=4,
        gradient_sync="bucketed",
        gradient_sync_bucket_mb=25.0,
        memory_runtime_overhead_gib=4.0,
        async_checkpoint_fsdp2=True,
        required_extra="a800",
        notes=(
            "A800 is Ampere SM80: prefer FA2 when flash-attn is installed; FA3 is not expected.",
            "Experimental preset: benchmark compile, fused loss, prefetch, and synchronization choices before a full run.",
        ),
    ),
    "a100": BaseTrainingHardwareDefaults(
        compile_mode="default",
        adamw_fused="auto",
        loss_impl_legacy="liger_fused",
        loss_impl_fsdp2="chunked",
        activation_checkpointing_mode="none",
        async_dataloader=True,
        dataloader_prefetch=4,
        gradient_sync="bucketed",
        gradient_sync_bucket_mb=25.0,
        memory_runtime_overhead_gib=4.0,
        async_checkpoint_fsdp2=True,
        required_extra="a100",
        notes=(
            "A100 is Ampere SM80: prefer FA2 when flash-attn is installed; FA3 is not expected.",
            "Experimental preset: benchmark compile, fused loss, prefetch, and synchronization choices before a full run.",
        ),
    ),
    "4090": BaseTrainingHardwareDefaults(
        compile_mode="default",
        adamw_fused="auto",
        loss_impl_legacy="full",
        loss_impl_fsdp2="chunked",
        activation_checkpointing_mode="none",
        async_dataloader=True,
        dataloader_prefetch=4,
        gradient_sync="bucketed",
        gradient_sync_bucket_mb=25.0,
        memory_runtime_overhead_gib=4.0,
        async_checkpoint_fsdp2=True,
        required_extra="gpu",
        notes=(
            "RTX 4090 is Ada SM89: FA2 is optional; PyTorch SDPA is available without it.",
            "Benchmark microbatch size and peak memory for the 24 GiB device.",
        ),
    ),
}
_POSTTRAIN_DEFAULTS = {
    "a800": PostTrainingHardwareDefaults(
        compile_mode="default",
        adamw_fused="auto",
        loss_impl="liger_fused",
        async_dataloader=True,
        dataloader_prefetch=4,
        gradient_sync="bucketed",
        gradient_sync_bucket_mb=25.0,
        pinned_host_transfer=True,
        required_extra="a800",
        notes=(
            "Experimental A800 defaults are unbenchmarked for the current model and dependency versions.",
            "Run numerical and throughput A/B before enabling them for a full post-training run.",
        ),
    ),
    "a100": PostTrainingHardwareDefaults(
        compile_mode="default",
        adamw_fused="auto",
        loss_impl="liger_fused",
        async_dataloader=True,
        dataloader_prefetch=4,
        gradient_sync="bucketed",
        gradient_sync_bucket_mb=25.0,
        pinned_host_transfer=True,
        required_extra="a100",
        notes=(
            "Experimental A100 defaults are unbenchmarked for the current model and dependency versions.",
            "Run numerical and throughput A/B before enabling them for a full post-training run.",
        ),
    ),
    "4090": PostTrainingHardwareDefaults(
        compile_mode="default",
        adamw_fused="auto",
        loss_impl=None,
        async_dataloader=True,
        dataloader_prefetch=4,
        gradient_sync="bucketed",
        gradient_sync_bucket_mb=25.0,
        pinned_host_transfer=True,
        required_extra="gpu",
        notes=("Experimental RTX 4090 defaults require a workload-specific throughput check.",),
    ),
}


def normalize_hardware_preset(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("hardware preset must be text")
    value = value.strip().lower()
    if value not in HARDWARE_PRESETS:
        raise ValueError("hardware preset must be one of: " + ", ".join(HARDWARE_PRESETS))
    return value


def hardware_preset_device_index(device_index: int | None = None) -> int:
    """Resolve the CUDA index used for pre-init hardware-preset detection.

    Training entrypoints apply presets before ``compute_init`` calls
    ``torch.cuda.set_device``. Under torchrun, ``LOCAL_RANK`` is therefore the
    only reliable rank-local index at that point.
    """
    if device_index is None:
        raw_local_rank = os.environ.get("LOCAL_RANK")
        if raw_local_rank is None:
            return 0
        try:
            device_index = int(raw_local_rank)
        except ValueError as exc:
            raise ValueError("LOCAL_RANK must be an integer for hardware preset detection") from exc
    if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
        raise ValueError("device_index must be a non-negative integer")
    return device_index


def is_a800_device(device_index: int | None = None) -> bool:
    return _device_name_contains("a800", device_index=device_index)


def is_a100_device(device_index: int | None = None) -> bool:
    return _device_name_contains("a100", device_index=device_index)


def _device_name_contains(text: str, *, device_index: int | None = None) -> bool:
    device_index = hardware_preset_device_index(device_index)
    if not torch.cuda.is_available():
        return False
    try:
        name = torch.cuda.get_device_name(device_index).lower()
    except (AssertionError, RuntimeError, ValueError):
        return False
    return text in name


def resolve_hardware_preset(value: str, *, device_index: int | None = None) -> str:
    value = normalize_hardware_preset(value)
    if value != "auto":
        return value
    if is_a800_device(device_index):
        return "a800"
    if is_a100_device(device_index):
        return "a100"
    if _device_name_contains("rtx 4090", device_index=device_index):
        return "4090"
    return "off"


def adamw_fused_for_preset(preset: str, *, device_type: str) -> bool:
    preset = normalize_hardware_preset(preset)
    return preset in _CUDA_PRESETS and device_type == "cuda"


def compile_default_for_preset(preset: str, *, device_type: str) -> bool:
    preset = normalize_hardware_preset(preset)
    return preset in _CUDA_PRESETS and device_type == "cuda"


def base_training_defaults_for_preset(
    preset: str,
) -> BaseTrainingHardwareDefaults | None:
    preset = normalize_hardware_preset(preset)
    return _BASE_DEFAULTS.get(preset)


def post_training_defaults_for_preset(
    preset: str,
) -> PostTrainingHardwareDefaults | None:
    preset = normalize_hardware_preset(preset)
    return _POSTTRAIN_DEFAULTS.get(preset)


def apply_base_training_hardware_defaults(
    args: Any,
    *,
    cli_flags: set[str],
    device_type: str,
    device_index: int | None = None,
) -> AppliedHardwareDefaults:
    """Apply hardware-preset defaults without overriding explicit CLI flags."""
    requested = normalize_hardware_preset(args.hardware_preset)
    resolved = resolve_hardware_preset(requested, device_index=device_index)
    defaults = base_training_defaults_for_preset(resolved)
    applied: dict[str, Any] = (
        {"evidence_level": EXPERIMENTAL_HARDWARE_EVIDENCE}
        if defaults is not None
        else {}
    )

    if "--compile" not in cli_flags and "--no-compile" not in cli_flags:
        value = compile_default_for_preset(resolved, device_type=device_type)
        args.compile = value
        applied["compile"] = value

    if defaults is None or device_type != "cuda":
        if getattr(args, "async_dataloader", None) is None:
            args.async_dataloader = False
        return AppliedHardwareDefaults(
            requested=requested,
            resolved=resolved,
            applied=applied,
            required_extra=None,
            notes=(),
        )

    if "--compile-mode" not in cli_flags and hasattr(args, "compile_mode"):
        args.compile_mode = defaults.compile_mode
        applied["compile_mode"] = args.compile_mode

    if args.optimizer_impl == "adamw" and "--adamw-fused" not in cli_flags:
        args.adamw_fused = defaults.adamw_fused
        applied["adamw_fused"] = args.adamw_fused

    if "--loss-impl" not in cli_flags:
        args.loss_impl = (
            defaults.loss_impl_fsdp2
            if args.distributed_backend == "fsdp2"
            else defaults.loss_impl_legacy
        )
        applied["loss_impl"] = args.loss_impl

    activation_flags = {
        "--activation-checkpointing-mode",
        "--activation-checkpointing-interval",
        "--activation-checkpointing-layers",
    }
    if not activation_flags.intersection(cli_flags):
        args.activation_checkpointing_mode = defaults.activation_checkpointing_mode
        args.activation_checkpointing = args.activation_checkpointing_mode != "none"
        applied["activation_checkpointing_mode"] = args.activation_checkpointing_mode

    if getattr(args, "async_dataloader", None) is None:
        args.async_dataloader = defaults.async_dataloader
        applied["async_dataloader"] = args.async_dataloader

    if "--dataloader-prefetch" not in cli_flags:
        args.dataloader_prefetch = defaults.dataloader_prefetch
        applied["dataloader_prefetch"] = args.dataloader_prefetch

    if "--gradient-sync" not in cli_flags and hasattr(args, "gradient_sync"):
        args.gradient_sync = defaults.gradient_sync
        applied["gradient_sync"] = args.gradient_sync

    if "--gradient-sync-bucket-mb" not in cli_flags and hasattr(args, "gradient_sync_bucket_mb"):
        args.gradient_sync_bucket_mb = defaults.gradient_sync_bucket_mb
        applied["gradient_sync_bucket_mb"] = args.gradient_sync_bucket_mb

    if "--memory-runtime-overhead-gib" not in cli_flags:
        args.memory_runtime_overhead_gib = defaults.memory_runtime_overhead_gib
        applied["memory_runtime_overhead_gib"] = args.memory_runtime_overhead_gib

    if (
        args.distributed_backend == "fsdp2"
        and "--async-checkpoint" not in cli_flags
        and "--no-async-checkpoint" not in cli_flags
    ):
        args.async_checkpoint = defaults.async_checkpoint_fsdp2
        applied["async_checkpoint"] = args.async_checkpoint

    return AppliedHardwareDefaults(
        requested=requested,
        resolved=resolved,
        applied=applied,
        required_extra=defaults.required_extra,
        notes=defaults.notes,
    )


def apply_post_training_hardware_defaults(
    args: Any,
    *,
    cli_flags: set[str],
    device_type: str,
    supported_loss_impls: tuple[str, ...] = (),
    supports_async_dataloader: bool = False,
    supports_pinned_transfer: bool = False,
    device_index: int | None = None,
) -> AppliedHardwareDefaults:
    """Apply explicit experimental CUDA post-training defaults.

    It does not enable activation checkpointing or chunked loss by default;
    every applied option still requires target-workload validation.
    """
    if not isinstance(supports_async_dataloader, bool):
        raise TypeError("supports_async_dataloader must be a bool")
    if not isinstance(supports_pinned_transfer, bool):
        raise TypeError("supports_pinned_transfer must be a bool")
    requested = normalize_hardware_preset(args.hardware_preset)
    resolved = resolve_hardware_preset(requested, device_index=device_index)
    defaults = post_training_defaults_for_preset(resolved)
    applied: dict[str, Any] = (
        {"evidence_level": EXPERIMENTAL_HARDWARE_EVIDENCE}
        if defaults is not None
        else {}
    )

    if (
        hasattr(args, "compile")
        and "--compile" not in cli_flags
        and "--no-compile" not in cli_flags
    ):
        value = compile_default_for_preset(resolved, device_type=device_type)
        args.compile = value
        applied["compile"] = value

    if defaults is None or device_type != "cuda":
        if supports_async_dataloader and getattr(args, "async_dataloader", None) is None:
            args.async_dataloader = False
        if supports_pinned_transfer and getattr(args, "pinned_host_transfer", None) is None:
            args.pinned_host_transfer = False
        return AppliedHardwareDefaults(
            requested=requested,
            resolved=resolved,
            applied=applied,
            required_extra=None,
            notes=(),
        )

    if "--compile-mode" not in cli_flags and hasattr(args, "compile_mode"):
        args.compile_mode = defaults.compile_mode
        applied["compile_mode"] = args.compile_mode

    if defaults.loss_impl in supported_loss_impls and "--loss-impl" not in cli_flags:
        args.loss_impl = defaults.loss_impl
        applied["loss_impl"] = args.loss_impl

    if supports_async_dataloader:
        if getattr(args, "async_dataloader", None) is None:
            args.async_dataloader = defaults.async_dataloader
            applied["async_dataloader"] = args.async_dataloader
        if "--dataloader-prefetch" not in cli_flags:
            args.dataloader_prefetch = defaults.dataloader_prefetch
            applied["dataloader_prefetch"] = args.dataloader_prefetch

    if "--gradient-sync" not in cli_flags and hasattr(args, "gradient_sync"):
        args.gradient_sync = defaults.gradient_sync
        applied["gradient_sync"] = args.gradient_sync

    if "--gradient-sync-bucket-mb" not in cli_flags and hasattr(args, "gradient_sync_bucket_mb"):
        args.gradient_sync_bucket_mb = defaults.gradient_sync_bucket_mb
        applied["gradient_sync_bucket_mb"] = args.gradient_sync_bucket_mb

    if (
        supports_pinned_transfer
        and "--pinned-host-transfer" not in cli_flags
        and "--no-pinned-host-transfer" not in cli_flags
        and hasattr(args, "pinned_host_transfer")
    ):
        args.pinned_host_transfer = defaults.pinned_host_transfer
        applied["pinned_host_transfer"] = args.pinned_host_transfer

    return AppliedHardwareDefaults(
        requested=requested,
        resolved=resolved,
        applied=applied,
        required_extra=defaults.required_extra,
        notes=defaults.notes,
    )


def apply_post_training_optimizer_defaults(
    args: Any,
    hardware_defaults: AppliedHardwareDefaults,
    *,
    cli_flags: set[str],
    device_type: str,
) -> None:
    """Apply optimizer defaults after inherited optimizer selection resolves."""
    defaults = post_training_defaults_for_preset(hardware_defaults.resolved)
    if defaults is None or device_type != "cuda":
        return
    if getattr(args, "optimizer_impl", None) == "adamw" and "--adamw-fused" not in cli_flags:
        args.adamw_fused = defaults.adamw_fused
        hardware_defaults.applied["adamw_fused"] = args.adamw_fused


__all__ = [
    "AppliedHardwareDefaults",
    "BaseTrainingHardwareDefaults",
    "EXPERIMENTAL_HARDWARE_EVIDENCE",
    "HARDWARE_PRESETS",
    "PostTrainingHardwareDefaults",
    "adamw_fused_for_preset",
    "apply_base_training_hardware_defaults",
    "apply_post_training_hardware_defaults",
    "apply_post_training_optimizer_defaults",
    "base_training_defaults_for_preset",
    "compile_default_for_preset",
    "hardware_preset_device_index",
    "is_a100_device",
    "is_a800_device",
    "normalize_hardware_preset",
    "post_training_defaults_for_preset",
    "resolve_hardware_preset",
]
