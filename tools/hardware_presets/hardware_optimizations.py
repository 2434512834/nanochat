"""Experimental GPU-specific runtime presets outside the model implementation.

The presets in this module only choose runtime/training defaults. They do not
change GPT module structure or checkpoint tensor layout. Selecting a preset is
not evidence of a speed, memory, or quality improvement; benchmark every
enabled option on the target workload.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

HARDWARE_PRESETS = ("off", "auto", "a800", "a100")
_CUDA_PRESETS = frozenset({"a800", "a100"})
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
    loss_impl: str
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
    """Apply explicit experimental A800/A100 post-training defaults.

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
