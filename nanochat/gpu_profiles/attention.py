from functools import partial

import torch


def training_default(profile, requested, *, resuming):
    """Choose the certified RTX 4060 BF16 training path for an implicit fresh run."""
    if requested is None and not resuming and profile is not None and profile.name == "4060":
        return "sdpa"
    return requested


def choose(profile, requested, config, dtype):
    if requested not in (None, "auto"):
        return requested
    if config.attention_variant or config.dsa_top_k or config.qsa_budget:
        return "sdpa"
    if profile and (profile.attention == "sdpa" or dtype != torch.bfloat16):
        return "sdpa"
    return "auto"


def stage_selector(profile, requested):
    """Resolve advisory profiles against each loaded model's native config."""
    if not profile or requested not in (None, "auto"):
        return {}
    return {"attention_selector": partial(choose, profile, requested)}
