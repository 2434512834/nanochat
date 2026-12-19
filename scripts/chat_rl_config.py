"""Small, import-safe configuration checks for RL training."""

import math


def validate_sampling_config(num_samples: int, device_batch_size: int) -> int:
    """Return the number of full generation passes for one reward group.

    RL currently scores and trains on fixed-size generation passes. Reject a
    partial final pass instead of silently generating fewer samples than asked.
    """
    if device_batch_size <= 0:
        raise ValueError("--device-batch-size must be positive")
    if num_samples < 2:
        raise ValueError("--num-samples must be at least 2 for group-relative rewards")
    if num_samples % device_batch_size:
        raise ValueError("--num-samples must be divisible by --device-batch-size")
    return num_samples // device_batch_size


def validate_runtime_config(args, world_size: int) -> None:
    """Reject RL schedules that would fail after loading a model or dataset."""
    if getattr(args, "compute_dtype", None) == "float16":
        raise ValueError("RL training does not support FP16 without a synchronized GradScaler")
    for name in ("embedding_lr", "unembedding_lr", "matrix_lr", "weight_decay", "init_lr_frac",
                 "adamw_weight_decay"):
        value = getattr(args, name)
        if name == "adamw_weight_decay" and value is None:
            continue
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative")
    for name in ("num_epochs", "examples_per_step", "max_new_tokens", "eval_every",
                 "eval_examples", "save_every", "max_no_signal_windows"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.model_step is not None and args.model_step < 0:
        raise ValueError("--model-step must be nonnegative")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("--temperature must be finite and positive")
    if args.top_k < 0:
        raise ValueError("--top-k must be nonnegative")
    if args.temperature != 1.0 or args.top_k != 0:
        raise ValueError(
            "RL training currently requires --temperature=1 and --top-k=0 so "
            "rollout sampling matches the full-policy training log-probability"
        )
    if args.examples_per_step % world_size:
        raise ValueError(
            f"--examples-per-step must be divisible by world size ({world_size})"
        )
