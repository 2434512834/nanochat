"""Device-free BASE preflight arithmetic shared with the offline planner."""

from collections import Counter
from math import prod


def adamw_sharded(shape, world):
    if prod(shape) < 1024:
        return False
    if shape[0] % world:
        raise ValueError(f"AdamW shape {tuple(shape)} cannot be row-sharded over {world} ranks")
    return world > 1


def _inventory(shapes):
    matrices = Counter()
    elements = trainable = 0
    for shape, count, requires_grad in shapes:
        size = prod(shape) * count
        elements += size
        if requires_grad:
            trainable += size
            if len(shape) == 2:
                matrices[tuple(shape)] += count
    return elements, trainable, matrices


def estimate_memory(config, shapes, buffer_bytes, *, private_shapes=()):
    """Budget locally resident weights. Both inputs yield (shape, count, trainable)."""
    elements, trainable, matrices = _inventory(shapes)
    owned_elements, owned_trainable, owned_matrices = _inventory(private_shapes)
    elements += owned_elements
    trainable += owned_trainable
    world = config.data_parallel
    padded = sum(((n + world - 1) // world) * world * a * b for (a, b), n in matrices.items())
    polar = max(
        (((n + world - 1) // world) * (3 * a * b + 4 * min(a, b) ** 2) for (a, b), n in matrices.items()), default=0
    )
    owned_polar = max((n * (3 * a * b + 4 * min(a, b) ** 2) for (a, b), n in owned_matrices.items()), default=0)
    # Private experts bypass reduce-scatter and gather, but keep local
    # gradient and parameter stacks through the optimizer update.
    owned_stacks = 2 * sum(n * a * b for (a, b), n in owned_matrices.items())
    return {
        "parameters": 4 * elements,
        "gradients": 4 * trainable,
        "moments": 8 * trainable,
        "buffers": buffer_bytes,
        "ddp_buckets": 4 * trainable if config.reducer == "ddp" else 0,
        "gather_and_scatter": 4 * (padded + 2 * padded // world + owned_stacks),
        "polar_workspace": 4 * max(polar, owned_polar),
        "activations_and_workspace": config.activation_mib << 20,
        "reserve": config.reserve_mib << 20,
    }
