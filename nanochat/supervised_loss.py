"""Region assignments and token-weighted SFT objective helpers."""

import math

import torch

from nanochat.reasoning.protocol import REGION_IDS, REGION_NAMES


def task_window_coefficients(counts, weights, world_size=1):
    """Scale each task's local CE sum for one global, gradient-averaged update."""
    from nanochat.reasoning.instruction_normalization import TASKS
    if (len(weights) != len(TASKS) or len(counts) != len(TASKS)
            or any(not math.isfinite(w) or w < 0 for w in weights)
            or not math.isclose(math.fsum(weights), 1., rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Expected three finite nonnegative task weights summing to one")
    if type(world_size) is not int or world_size < 1 or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Invalid world size or task counts")
    for name, count, weight in zip(TASKS, counts, weights):
        if weight and not count:
            raise ValueError(f"Missing {name} supervision in global update: {counts}")
    return tuple(world_size * w / n if w else 0. for n, w in zip(counts, weights))


def task_ce_sums(per_token_ce, target_task_ids):
    """Task IDs follow shifted targets; -1 identifies ignored/padded positions."""
    from nanochat.reasoning.instruction_normalization import TASKS
    ce = per_token_ce.reshape_as(target_task_ids)
    return torch.stack([torch.where(target_task_ids == i, ce, 0.).sum(dtype=torch.float64)
                        for i in range(len(TASKS))])


def valid_region_ids(mask, region_ids):
    """Check the persisted 1:1 alignment between supervision and region IDs."""
    return (isinstance(region_ids, list) and len(mask) == len(region_ids)
            and all(type(region) is int and 0 <= region < len(REGION_NAMES)
                    and bool(flag) == (region != REGION_IDS["ignore"])
                    for flag, region in zip(mask, region_ids)))


def supervised_example_error(ids, mask, regions, cropped=0, *, capacity, vocab_size=None,
                             bos_token=None, assistant_end=None):
    """Validate an unshifted supervision record before packing or restoring it."""
    if not isinstance(ids, (list, tuple)) or not isinstance(mask, (list, tuple)):
        return "invalid_conversation"
    if len(ids) > capacity:
        return "overlong"
    if len(ids) < 2 or len(ids) != len(mask) or mask[0] or not any(mask[1:]):
        return "zero_target"
    if (any(type(token) is not int or token < 0 or
            (vocab_size is not None and token >= vocab_size) for token in ids)
            or (bos_token is not None and ids[0] != bos_token)):
        return "invalid_tokens"
    if any(type(flag) not in (int, bool) or flag not in (0, 1) for flag in mask):
        return "invalid_mask"
    if not valid_region_ids(mask, regions):
        return "invalid_regions"
    if assistant_end is not None and (ids[-1] != assistant_end or not mask[-1]):
        return "no_complete_reply"
    if type(cropped) is not int or cropped < 0:
        return "invalid_crop"
    return None


def resolve_region_weights(mode, *, overrides=()):
    """Resolve CLI overrides into a stable tuple ordered by the region schema."""
    if mode not in {"uniform", "token_weighted"}:
        raise ValueError("Unknown SFT loss mode")
    if mode == "uniform" and overrides:
        raise ValueError("Region weights require --loss-mode token_weighted")
    weights = {name: float(name != "ignore") for name in REGION_NAMES}
    explicit = {}
    for option in overrides:
        name, separator, value = option.partition("=")
        if not separator or name not in weights or name == "ignore" or name in explicit:
            raise ValueError(f"Invalid or duplicate supervised region weight {option!r}")
        try:
            explicit[name] = float(value)
        except ValueError as error:
            raise ValueError(f"Invalid numeric region weight {option!r}") from error
    if any(not math.isfinite(value) or not 0 < value <= torch.finfo(torch.float32).max
           for value in explicit.values()):
        raise ValueError("Supervised region weights must be positive and finite in FP32 range")
    weights.update(explicit)
    return tuple(weights.values())


def count_target_regions(regions):
    labels = torch.arange(len(REGION_NAMES), device=regions.device)
    return regions.reshape(-1, 1).eq(labels).sum(dim=0)


def sum_region_losses(losses, regions):
    labels = torch.arange(len(REGION_NAMES), device=regions.device)
    matches = regions.reshape(-1, 1).eq(labels) & labels.ne(REGION_IDS["ignore"])
    return torch.where(matches, losses.detach().reshape(-1, 1), 0).sum(dim=0, dtype=losses.dtype)


def coefficients_for_window(counts, weights, world_size):
    """Pre-normalize coefficients using the whole update, before multiplying CE."""
    total = math.fsum(count * weight for count, weight in zip(counts, weights))
    return tuple((weight / total * world_size) if total and count else 0.
                 for count, weight in zip(counts, weights))


def regional_metrics(counts, sums, weights):
    """Report unweighted region CE alongside each region's effective mass."""
    mass = [count * weight for count, weight in zip(counts, weights)]
    total_mass = math.fsum(mass)
    return {
        "weighted_loss": (math.fsum(value * weight for value, weight in zip(sums, weights)) / total_mass
                          if total_mass else None),
        "region_ce": {name: value / count if count else None
                      for name, value, count in zip(REGION_NAMES[1:], sums[1:], counts[1:])},
        "region_target_counts": dict(zip(REGION_NAMES[1:], counts[1:])),
        "region_weight_sums": dict(zip(REGION_NAMES[1:], mass[1:])),
    }
def supervised_mean(losses, labels):
    """Keep the zero-target graph and divide before rounding to the loss dtype."""
    import torch

    count = labels.ne(-1).sum().clamp_min(1)
    if losses.device.type == "mps":
        return (losses / count).sum()
    return (losses.sum(dtype=torch.float64) / count).to(losses.dtype)
