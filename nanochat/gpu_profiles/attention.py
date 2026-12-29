from functools import partial

import torch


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
