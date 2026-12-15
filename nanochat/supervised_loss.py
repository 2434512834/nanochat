"""Region assignments and token-weighted SFT objective helpers."""

import math

import torch

from nanochat.reasoning.protocol import REGION_IDS, REGION_NAMES


def valid_region_ids(mask, region_ids):
    """Check the persisted 1:1 alignment between supervision and region IDs."""
    return (isinstance(region_ids, list) and len(mask) == len(region_ids)
            and all(type(region) is int and 0 <= region < len(REGION_NAMES)
                    and bool(flag) == (region != REGION_IDS["ignore"])
                    for flag, region in zip(mask, region_ids)))


def resolve_region_weights(mode, answer_weight=None, overrides=()):
    """Resolve CLI overrides into a stable tuple ordered by the region schema."""
    if mode not in {"uniform", "token_weighted"}:
        raise ValueError("Unknown SFT loss mode")
    if mode == "uniform" and (answer_weight is not None or overrides):
        raise ValueError("Region weights require --loss-mode token_weighted")
    weights = {name: float(name != "ignore") for name in REGION_NAMES}
    explicit = {} if answer_weight is None else {"answer": answer_weight}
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
