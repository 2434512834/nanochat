import math


def base_lr_multiplier(step, steps, warmup_steps, warmdown_ratio, final_lr_frac, decay, *, legacy=False):
    warmdown_steps = round(warmdown_ratio * steps)
    if legacy:
        decay_start = steps - warmdown_steps
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if step <= decay_start:
            return 1.0
        remaining = (steps - step) / warmdown_steps
    else:
        if warmdown_ratio > 0:
            # Keep a peak update when there is room for both peak and decay.
            warmdown_steps = min(max(1, warmdown_steps), max(1, steps - 1))
        decay_start = steps - warmdown_steps
        warmup_steps = min(warmup_steps, decay_start)
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if step < decay_start:
            return 1.0
        remaining = (steps - 1 - step) / warmdown_steps
    fraction = decay_fraction(decay, remaining)
    return fraction + (1 - fraction) * final_lr_frac


def decay_fraction(kind, remaining):
    if kind == "linear":
        return remaining
    if kind == "cosine":
        return (1 - math.cos(math.pi * remaining)) / 2
    if kind == "sqrt":
        return 1 - math.sqrt(1 - remaining)
    raise ValueError(f"Unknown decay {kind}")
