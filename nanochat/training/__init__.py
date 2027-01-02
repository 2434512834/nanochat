"""Shared training entry-point coordination."""

import os


FP8_RECIPE = "tensorwise"


def configure_training_environment() -> None:
    """Set allocator and replay options before the first CUDA handle is created."""
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    if os.getenv("NANOCHAT_STRICT_REPLAY") == "1":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def configure_training_precision(
    device, args, parser, requested_backend, *, update_matmul_mode=False, cpu_execution=None
):
    """Apply the training precision policy and validate the attention backend."""
    import torch
    from nanochat.common import apply_precision_policy, resolve_precision_policy

    try:
        precision = resolve_precision_policy(
            device,
            args.compute_dtype or "auto",
            strict_fp32=args.strict_fp32,
            fp32_matmul_mode=args.fp32_matmul_mode,
            cpu_bf16=cpu_execution is not None,
        )
        apply_precision_policy(precision)
        if update_matmul_mode:
            args.fp32_matmul_mode = precision.fp32_matmul_mode
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if requested_backend in ("fa2", "fa2-torch", "fa3") and precision.dtype != torch.bfloat16:
        parser.error(f"attention backend {requested_backend} requires BF16 compute dtype")
    return precision


def validate_distributed_launch(environ, device_type: str, *, cpu_distributed=False) -> int:
    """Reject partial or unusable torchrun settings before compute initialization."""
    names = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    present = tuple(name in environ for name in names)
    if any(present) and not all(present):
        raise ValueError("torchrun requires RANK, LOCAL_RANK, and WORLD_SIZE together")
    if not any(present):
        return 1
    try:
        rank, local_rank, world_size = (int(environ[name]) for name in names)
    except ValueError as error:
        raise ValueError("torchrun rank and world size values must be integers") from error
    if world_size <= 0 or rank < 0 or rank >= world_size or local_rank < 0:
        raise ValueError("torchrun requires WORLD_SIZE > 0 and valid nonnegative ranks")
    if world_size > 1 and device_type != "cuda" and not (cpu_distributed and device_type == "cpu"):
        raise ValueError("multi-rank training currently requires CUDA")
    return world_size
