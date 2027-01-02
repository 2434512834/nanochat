"""Batch sizing, gradient accumulation and BASE batch scaling."""

BASE_REFERENCE_BATCH_SIZE = 2**19
BASE_DEFAULT_DATA_RATIO = 12


def align_base_batch_size(batch_size: int, microbatch_tokens: int) -> int:
    """Round the automatic batch to the nearest positive whole microbatch."""
    return max(1, (batch_size + microbatch_tokens // 2) // microbatch_tokens) * microbatch_tokens


def base_batch_lr_scale(total_batch_size: int) -> float:
    if type(total_batch_size) is not int or total_batch_size <= 0:
        raise ValueError("Base total batch size must be a positive integer")
    return (total_batch_size / BASE_REFERENCE_BATCH_SIZE) ** 0.5


def accumulation_plan(total_batch_size: int, device_batch_size: int,
                      sequence_len: int, world_size: int):
    """Return per-rank/global microbatch tokens and accumulation steps."""
    for name, value in (
        ("total_batch_size", total_batch_size),
        ("device_batch_size", device_batch_size),
        ("sequence_len", sequence_len),
        ("world_size", world_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    local_tokens = device_batch_size * sequence_len
    world_tokens = local_tokens * world_size
    if total_batch_size % world_tokens:
        lower = (total_batch_size // world_tokens) * world_tokens
        upper = lower + world_tokens
        choices = f"{lower} or {upper}" if lower else str(upper)
        raise ValueError(
            f"total_batch_size ({total_batch_size}) must be a multiple of "
            f"device_batch_size × sequence_len × world_size ({world_tokens}); "
            f"nearby valid value(s): {choices}"
        )
    return local_tokens, world_tokens, total_batch_size // world_tokens
