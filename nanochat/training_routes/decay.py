import math


def lr_number(text):
    """Preserve explicit zero, reject nonzero CLI/JSON values lost before scheduling."""
    from decimal import Decimal, InvalidOperation

    value = float(text)
    if value == 0:
        try:
            if Decimal(text).is_zero():
                return value
        except InvalidOperation as error:
            raise ValueError("Invalid learning rate") from error
        raise ValueError("Positive or negative learning rate rounded to zero")
    if abs(value) < 2.0**-126:
        raise ValueError("Subnormal learning rate is unsafe in FP32")
    return value


def check_stage_lr(peak, minimum):
    """Reject subnormals too. Device kernels may flush these coefficients to zero."""
    if not 2.0**-126 <= minimum <= peak <= float.fromhex("0x1.fffffep127"):
        raise ValueError("Stage learning rate must stay finite, positive and normal in FP32")


def scaled_lr(rate, multiplier):
    """Allow explicit freezes, but never turn a positive schedule into an implicit freeze."""
    value = rate * multiplier
    if rate != 0 and multiplier != 0:
        check_stage_lr(value, value)
    return value


def base_optimizer_lineage(source):
    """Carry original Base peaks through indexer/CPT without transferring Adam states."""
    if "base_optimizer" in source:
        return {"base_optimizer": source["base_optimizer"]}
    if "optimizer_group_initial_lrs" not in source:
        return {}  # legacy or independent CPT
    fields = ("optimizer_group_initial_lrs", "optimizer_lr_policy", "base_lr_scale")
    options = ("matrix_optimizer", "matrix_lr", "embedding_lr", "unembedding_lr", "scalar_lr",
               "muon_ns_steps", "gdn_qkv_split")
    lineage = {k: source[k] for k in fields if k in source}
    lineage["user_config"] = {k: v for k, v in source.get("user_config", {}).items() if k in options}
    lineage["checkpoint_id"] = source["checkpoint_id"]
    return {"base_optimizer": lineage}


def is_matrix_group(group):
    # Original Muon checkpoints predate the AdamW matrix role.
    return group["kind"] == "muon" or group.get("matrix", False)


def safe_matrix_decay(groups, scaled, reference, max_multiplier, *, resume=False):
    """Preserve normal schedules. Never extrapolate a short run into a sign flip."""
    max_lr = 0.0
    for group in groups:
        if not is_matrix_group(group):
            continue
        lr = group["initial_lr"]
        if group["kind"] == "muon":
            rows, columns = group["params"][0].shape
            lr *= math.sqrt(max(1.0, rows / columns))
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("Invalid matrix learning rate")
        max_lr = max(max_lr, lr)
    max_lr *= max_multiplier
    if not math.isfinite(max_lr) or not math.isfinite(scaled) or scaled < 0:
        raise ValueError("Invalid peak matrix learning rate or weight decay")
    if max_lr * scaled < 1:
        return scaled
    if not resume and math.isfinite(reference) and 0 <= reference < scaled and max_lr * reference < 1:
        # Keep batch scaling, omit D_ref/D when the requested horizon is too short.
        return reference
    raise ValueError("Unsafe Muon or AdamW matrix schedule: peak effective lr * weight_decay >= 1. "
                     "Start a new run with lower decay or a longer schedule.")


# Preserve existing callers of the Muon-only helper.
safe_muon_decay = safe_matrix_decay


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
