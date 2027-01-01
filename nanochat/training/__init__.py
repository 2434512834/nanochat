"""Shared training entry-point coordination."""

import os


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
