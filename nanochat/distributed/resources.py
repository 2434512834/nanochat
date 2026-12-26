"""Device-free BASE preflight arithmetic shared with the offline planner."""

from collections import Counter
from math import prod


def adamw_sharded(shape, world):
    if prod(shape) < 1024:
        return False
    if shape[0] % world:
        raise ValueError(f"AdamW shape {tuple(shape)} cannot be row-sharded over {world} ranks")
    return world > 1


def estimate_memory(config, shapes, buffer_bytes, matrix_optimizer):
    """Conservative pre-EP/resharding budget. shapes yields (shape, count, trainable)."""
    matrices = Counter()
    elements = trainable = 0
    for shape, count, requires_grad in shapes:
        size = prod(shape) * count
        elements += size
        if requires_grad:
            trainable += size
            if len(shape) == 2:
                matrices[tuple(shape)] += count
    world = config.data_parallel
    padded = sum(((n + world - 1) // world) * world * a * b for (a, b), n in matrices.items())
    polar = max(
        (((n + world - 1) // world) * (3 * a * b + 4 * min(a, b) ** 2) for (a, b), n in matrices.items()), default=0
    )
    return {
        "parameters": 4 * elements,
        "gradients": 4 * trainable,
        "moments": 8 * trainable,
        "buffers": buffer_bytes,
        "ddp_buckets": 4 * trainable if config.reducer == "ddp" else 0,
        "gather_and_scatter": 4 * (padded + 2 * padded // world),
        "polar_workspace": 4 * polar if matrix_optimizer == "muon" else 0,
        "activations_and_workspace": config.activation_mib << 20,
        "reserve": config.reserve_mib << 20,
    }
