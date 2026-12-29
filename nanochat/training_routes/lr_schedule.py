"""Shared BASE and SFT learning-rate multiplier from Nanochat BASE."""

import math
from itertools import zip_longest


SFT_LR_POLICY = "nanochat-linear-update-v2"


def get_lr_multiplier(step, total_steps, warmup_steps, warmdown_ratio, final_lr_frac):
    if (type(total_steps) is not int or total_steps < 1 or type(step) is not int
            or not 0 <= step <= total_steps or type(warmup_steps) is not int
            or warmup_steps < 0 or type(warmdown_ratio) not in (int, float)
            or not math.isfinite(warmdown_ratio) or not 0 <= warmdown_ratio <= 1
            or type(final_lr_frac) not in (int, float) or not math.isfinite(final_lr_frac)
            or final_lr_frac < 0):
        raise ValueError("Invalid BASE/SFT learning-rate schedule")
    warmdown_steps = round(warmdown_ratio * total_steps)
    # A short run must still have a valid peak update before warmdown.
    warmup_steps = min(warmup_steps, max(0, total_steps - warmdown_steps))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    elif warmdown_steps == 0 or step <= total_steps - warmdown_steps:
        return 1.0
    else:
        progress = (total_steps - step) / warmdown_steps
        return progress + (1 - progress) * final_lr_frac


def optimizer_lr_multiplier(step, total_steps, warmup_steps, warmdown_ratio, final_lr_frac):
    """Use the scheduled endpoint on the last update of a nontrivial warmdown."""
    if not 0 <= step < total_steps:
        raise ValueError("Learning rate requested outside the optimizer-update budget")
    index = step
    if step == total_steps - 1 and total_steps > 1 and round(warmdown_ratio * total_steps):
        index = total_steps
    return get_lr_multiplier(index, total_steps, warmup_steps, warmdown_ratio, final_lr_frac)


def effective_update_steps(rank_batches, accumulation_steps):
    """Count finite SFT windows that contain supervised targets on any rank."""
    if type(accumulation_steps) is not int or accumulation_steps < 1 or not rank_batches:
        raise ValueError("Invalid SFT accumulation budget")
    if any(type(targets) is not int or targets < 0
           for batches in rank_batches for targets in batches):
        raise ValueError("Invalid SFT supervised-target count")
    global_batches = [sum(batch) for batch in zip_longest(*rank_batches, fillvalue=0)]
    return sum(any(global_batches[i:i + accumulation_steps])
               for i in range(0, len(global_batches), accumulation_steps))
