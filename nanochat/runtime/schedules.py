"""
Small schedule helpers shared by training scripts.
"""

import math

FRACTIONAL_LR_SCHEDULE_SCHEMA = "nanochat.fractional_lr_schedule.init_to_base.v2"
BASE_TOKEN_CLOCK_SCHEMA = "nanochat.base_token_clock.batch_endpoints.v1"


def apply_lr_multiplier(param_groups, multiplier, *, base_key="initial_lr"):
    """Apply and return actual group LRs immediately before an optimizer step."""
    if not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("LR multiplier must be finite and non-negative")
    applied = []
    for group in param_groups:
        base_lr = float(group[base_key])
        if not math.isfinite(base_lr) or base_lr < 0:
            raise ValueError(f"{base_key} must be finite and non-negative")
        group["lr"] = base_lr * multiplier
        applied.append(group["lr"])
    return applied


def dataset_epoch_progress(
    consumed_examples_before_update,
    epoch_examples,
    *,
    completes_epoch,
):
    """Return exact LR progress for a dataset-driven optimizer update.

    Intermediate updates use the number of examples consumed before the
    update. The update that consumes the epoch boundary is the schedule's
    endpoint and must therefore use progress=1.0.
    """
    for name, value in (
        ("consumed_examples_before_update", consumed_examples_before_update),
        ("epoch_examples", epoch_examples),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")
    if float(consumed_examples_before_update) < 0.0:
        raise ValueError("consumed_examples_before_update must be non-negative")
    if float(epoch_examples) <= 0.0:
        raise ValueError("epoch_examples must be positive")
    if not isinstance(completes_epoch, bool):
        raise TypeError("completes_epoch must be boolean")
    if completes_epoch:
        return 1.0
    return min(
        float(consumed_examples_before_update) / float(epoch_examples),
        1.0,
    )


def eval_steps_for_token_budget(token_budget, tokens_per_step):
    """Return the positive number of batches needed to cover an eval budget.

    Evaluation budgets are lower bounds. Rounding down silently evaluates fewer
    tokens than requested and can collapse a small budget to zero batches.
    """
    for name, value in (
        ("token_budget", token_budget),
        ("tokens_per_step", tokens_per_step),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    return math.ceil(token_budget / tokens_per_step)


def fractional_warmup_warmdown_multiplier(
    progress,
    *,
    init_fraction,
    warmup_fraction,
    warmdown_fraction,
    final_fraction,
    single_step=False,
):
    """Return a base-LR multiplier for MID/SFT fractional schedules.

    ``init_fraction`` controls only the warmup starting point. The schedule
    reaches a multiplier of 1.0 at the end of warmup, so it never silently
    shrinks the configured peak/base learning rate.
    """
    values = {
        "progress": progress,
        "init_fraction": init_fraction,
        "warmup_fraction": warmup_fraction,
        "warmdown_fraction": warmdown_fraction,
        "final_fraction": final_fraction,
    }
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be finite and in [0, 1]")
    if not isinstance(single_step, bool):
        raise TypeError("single_step must be boolean")
    if warmup_fraction + warmdown_fraction > 1.0:
        raise ValueError("warmup_fraction + warmdown_fraction must be <= 1")
    if single_step:
        # One update cannot represent both endpoints; keep it useful and
        # consistent with SFT's established one-update smoke-run behavior.
        return 1.0
    if warmup_fraction > 0.0 and progress < warmup_fraction:
        warmup_progress = progress / warmup_fraction
        return init_fraction + (1.0 - init_fraction) * warmup_progress
    if warmdown_fraction == 0.0 or progress <= 1.0 - warmdown_fraction:
        return 1.0
    warmdown_progress = (progress - (1.0 - warmdown_fraction)) / warmdown_fraction
    return (1.0 - warmdown_progress) + warmdown_progress * final_fraction


def parse_step_value_schedule(raw, value_name="value"):
    """
    Parse a comma-separated step schedule such as "0:262144,2000:524288".

    Returns a sorted list of (step, value) pairs. Step 0 is required so resume
    and dry-run behavior are deterministic.
    """
    if not raw:
        return []
    pairs = []
    for chunk in raw.split(","):
        item = chunk.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"schedule item '{item}' must use STEP:{value_name}")
        step_raw, value_raw = item.split(":", 1)
        try:
            step = int(step_raw)
            value = int(value_raw)
        except ValueError as exc:
            raise ValueError(
                f"schedule item '{item}' must contain integer STEP and {value_name}"
            ) from exc
        if step < 0:
            raise ValueError("schedule steps must be >= 0")
        if value <= 0:
            raise ValueError(f"schedule {value_name} values must be > 0")
        pairs.append((step, value))
    if not pairs:
        return []
    pairs.sort(key=lambda pair: pair[0])
    if pairs[0][0] != 0:
        raise ValueError("schedule must start at step 0")
    for index in range(1, len(pairs)):
        if pairs[index][0] == pairs[index - 1][0]:
            raise ValueError(f"duplicate schedule step: {pairs[index][0]}")
    return pairs


def schedule_value_at(schedule, step, default):
    if not schedule:
        return default
    value = schedule[0][1]
    for start_step, candidate in schedule:
        if step < start_step:
            break
        value = candidate
    return value


def scheduled_value_sum(schedule, steps, default):
    if steps <= 0:
        return 0
    if not schedule:
        return steps * default
    total = 0
    for index, (start_step, value) in enumerate(schedule):
        if start_step >= steps:
            break
        end_step = schedule[index + 1][0] if index + 1 < len(schedule) else steps
        total += max(0, min(end_step, steps) - start_step) * value
    return total


def scheduled_token_span(schedule, start_step, stop_step, default):
    """Tokens actually assigned to the half-open optimizer-update interval."""
    if not 0 <= start_step <= stop_step:
        raise ValueError("invalid optimizer-step interval")
    return scheduled_value_sum(schedule, stop_step, default) - scheduled_value_sum(
        schedule, start_step, default
    )


def _token_decay_progress(step, total_steps, warmdown_steps, schedule, default):
    start = total_steps - warmdown_steps
    if warmdown_steps == 1:
        return 1.0
    # The first decay update uses peak LR; subsequent update-end boundaries
    # interpolate by their actual token counts, reaching the endpoint exactly.
    numerator = scheduled_token_span(schedule, start + 1, step + 1, default)
    denominator = scheduled_token_span(schedule, start + 1, total_steps, default)
    return numerator / denominator


def token_clock_warmup_warmdown_multiplier(
    step, total_steps, warmup_steps, warmdown_steps, final_fraction, schedule, default,
    *, cosine=False,
):
    """BASE LR evaluated at real optimizer-update boundaries, not token indices."""
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError("step must be in [0, total_steps)")
    if warmup_steps < 1 or warmdown_steps < 0 or warmup_steps + warmdown_steps > total_steps:
        raise ValueError("warmup/warmdown steps must be valid non-overlapping phases")
    if not 0.0 <= final_fraction <= 1.0:
        raise ValueError("final_fraction must be in [0, 1]")
    if step < warmup_steps:
        return scheduled_value_sum(schedule, step + 1, default) / scheduled_value_sum(
            schedule, warmup_steps, default
        )
    if warmdown_steps == 0 or step < total_steps - warmdown_steps:
        return 1.0
    progress = _token_decay_progress(step, total_steps, warmdown_steps, schedule, default)
    if cosine:
        progress = 0.5 * (1.0 - math.cos(math.pi * progress))
    return (1.0 - progress) + progress * final_fraction


def token_clock_muon_momentum(step, total_steps, warmup_steps, warmdown_steps, schedule, default):
    """Muon momentum preserves the step-clock endpoints while weighting by tokens."""
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError("step must be in [0, total_steps)")
    if warmup_steps < 1 or warmdown_steps < 0 or warmup_steps + warmdown_steps > total_steps:
        raise ValueError("warmup/warmdown steps must be valid non-overlapping phases")
    if step < warmup_steps:
        progress = scheduled_value_sum(schedule, step, default) / scheduled_value_sum(
            schedule, warmup_steps, default
        )
        return 0.85 * (1.0 - progress) + 0.97 * progress
    if warmdown_steps and step >= total_steps - warmdown_steps:
        progress = _token_decay_progress(step, total_steps, warmdown_steps, schedule, default)
        return 0.97 * (1.0 - progress) + 0.90 * progress
    return 0.97


def steps_for_token_budget(token_budget, schedule, default, *, hard_limit=False):
    """Resolve the number of whole optimizer updates for a token budget.

    This is the inverse of :func:`scheduled_value_sum`. It keeps BASE horizon
    resolution scale-aware even when a staged global-token batch schedule is
    active. The default chooses the closest positive horizon, breaking ties
    toward fewer steps. A hard limit returns the longest prefix within budget,
    including zero if the first update cannot fit.
    """
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1:
        raise ValueError("token_budget must be a positive integer")
    if isinstance(default, bool) or not isinstance(default, int) or default < 1:
        raise ValueError("default must be a positive integer")

    high = max(1, token_budget // default)
    while scheduled_value_sum(schedule, high, default) < token_budget:
        high *= 2
    low = 1
    while low < high:
        middle = (low + high) // 2
        if scheduled_value_sum(schedule, middle, default) < token_budget:
            low = middle + 1
        else:
            high = middle
    if hard_limit:
        return low if scheduled_value_sum(schedule, low, default) == token_budget else low - 1
    candidates = {low, max(1, low - 1)}
    return min(
        candidates,
        key=lambda steps: (
            abs(scheduled_value_sum(schedule, steps, default) - token_budget),
            steps,
        ),
    )


def format_step_value_schedule(schedule):
    return ",".join(f"{step}:{value}" for step, value in schedule)


def warmdown_steps_for_horizon(total_steps, warmdown_ratio):
    """Resolve warmdown steps while reserving at least one optimization step."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if not 0.0 <= warmdown_ratio < 1.0:
        raise ValueError("warmdown_ratio must be in [0, 1)")
    return min(round(warmdown_ratio * total_steps), max(0, total_steps - 1))


def bounded_warmup_steps(total_steps, warmdown_ratio, warmup_steps, warmup_ratio=None):
    """Resolve warmup without allowing it to overlap the warmdown phase."""
    if warmup_steps < 1:
        raise ValueError("warmup_steps must be positive")
    if warmup_ratio is not None and not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    requested = (
        max(1, round(warmup_ratio * total_steps)) if warmup_ratio is not None else warmup_steps
    )
    warmdown_steps = warmdown_steps_for_horizon(total_steps, warmdown_ratio)
    return min(requested, max(1, total_steps - warmdown_steps))


def linear_warmup_warmdown_multiplier(
    step, total_steps, warmup_steps, warmdown_steps, final_fraction
):
    """Linear warmup, optional plateau, then decay on the actual final update."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if step < 0 or step >= total_steps:
        raise ValueError("step must be in [0, total_steps)")
    if warmup_steps < 1 or warmdown_steps < 0 or warmup_steps + warmdown_steps > total_steps:
        raise ValueError("warmup/warmdown steps must be valid non-overlapping phases")
    if not 0.0 <= final_fraction <= 1.0:
        raise ValueError("final_fraction must be in [0, 1]")
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    warmdown_start = total_steps - warmdown_steps
    if warmdown_steps == 0 or step < warmdown_start:
        return 1.0
    progress = 1.0 if warmdown_steps == 1 else (step - warmdown_start) / (warmdown_steps - 1)
    return (1.0 - progress) + progress * final_fraction


def cosine_warmup_warmdown_multiplier(
    step,
    total_steps,
    warmup_steps,
    warmdown_steps,
    final_fraction,
):
    """Linear warmup, optional plateau, then cosine decay to ``final_fraction``."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if step < 0 or step >= total_steps:
        raise ValueError("step must be in [0, total_steps)")
    if warmup_steps < 1 or warmdown_steps < 0 or warmup_steps + warmdown_steps > total_steps:
        raise ValueError("warmup/warmdown steps must be valid non-overlapping phases")
    if not 0.0 <= final_fraction <= 1.0:
        raise ValueError("final_fraction must be in [0, 1]")
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    warmdown_start = total_steps - warmdown_steps
    if warmdown_steps == 0 or step < warmdown_start:
        return 1.0
    progress = 1.0 if warmdown_steps == 1 else (step - warmdown_start) / (warmdown_steps - 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_fraction + (1.0 - final_fraction) * cosine


def warmup_decay_multiplier(step, total_steps, init_fraction, warmup_fraction, final_fraction):
    """Linear warmup followed by linear decay, including a useful one-step run.

    A one-step run cannot represent both ends of a schedule. Treat it as
    the first optimization step instead of the final one, otherwise the common
    ``final_fraction=0`` setting silently turns the run into a no-op.
    """
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if step < 0 or step >= total_steps:
        raise ValueError("step must be in [0, total_steps)")
    if not 0.0 <= init_fraction <= 1.0:
        raise ValueError("init_fraction must be in [0, 1]")
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if not 0.0 <= final_fraction <= 1.0:
        raise ValueError("final_fraction must be in [0, 1]")
    if total_steps == 1:
        return init_fraction

    progress = step / (total_steps - 1)
    if warmup_fraction > 0 and progress < warmup_fraction:
        return init_fraction + (1.0 - init_fraction) * (progress / warmup_fraction)
    decay_progress = (progress - warmup_fraction) / max(1.0 - warmup_fraction, 1e-12)
    return (1.0 - decay_progress) + decay_progress * final_fraction
