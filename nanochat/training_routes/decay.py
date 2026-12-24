import math


def base_optimizer_lineage(source):
    """Carry original Base peaks through indexer/CPT without transferring Adam states."""
    if "base_optimizer" in source:
        return {"base_optimizer": source["base_optimizer"]}
    if "optimizer_group_initial_lrs" not in source:
        return {}  # legacy or independent CPT
    fields = ("optimizer_group_initial_lrs", "optimizer_lr_policy", "base_lr_scale")
    options = ("matrix_lr", "embedding_lr", "unembedding_lr", "scalar_lr",
               "muon_ns_steps", "gdn_qkv_split")
    lineage = {k: source[k] for k in fields if k in source}
    lineage["user_config"] = {k: v for k, v in source.get("user_config", {}).items() if k in options}
    lineage["checkpoint_id"] = source["checkpoint_id"]
    return {"base_optimizer": lineage}


def safe_muon_decay(groups, scaled, reference, max_multiplier, *, resume=False):
    """Preserve normal schedules. Never extrapolate a short run into a sign flip."""
    max_lr = max((group["initial_lr"] * math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                  for group in groups if group["kind"] == "muon"
                  for p in group["params"][:1]), default=0.0) * max_multiplier
    if not math.isfinite(max_lr) or not math.isfinite(scaled) or scaled < 0:
        raise ValueError("Invalid peak Muon learning rate or weight decay")
    if max_lr * scaled < 1:
        return scaled
    if not resume and math.isfinite(reference) and 0 <= reference < scaled and max_lr * reference < 1:
        # Keep batch scaling, omit D_ref/D when the requested horizon is too short.
        return reference
    raise ValueError("Unsafe Muon schedule: peak effective lr * weight_decay >= 1. "
                     "Start a new run with lower decay or a longer schedule.")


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
