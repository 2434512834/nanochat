"""确定训练和推理注意力后端；显式选择永远优先于硬件默认值。"""

from functools import partial

import torch


def training_default(profile, requested, *, resuming):
    """Choose the certified RTX 4060 BF16 training path for an implicit fresh run."""
    if requested is None and not resuming and profile is not None and profile.name == "4060":
        return "sdpa"
    return requested


def choose(profile, requested, config, dtype):
    if requested is not None:
        return requested
    if config.attention_variant or config.dsa_top_k or config.qsa_budget:
        return "sdpa"
    if dtype != torch.bfloat16:
        return "sdpa"
    # A100/A800 use external FA2 as their high-performance baseline. The H100
    # profile similarly opts into FA3. Other cards use native SDPA dispatch
    # unless their profile explicitly names SDPA as the baseline.
    if profile is not None and profile.name in ("a100a800", "h100"):
        return profile.attention
    return "sdpa" if profile is not None and profile.attention == "sdpa" else "auto"


def stage_selector(profile, requested):
    """Resolve advisory profiles against each loaded model's native config."""
    if not profile or requested not in (None, "auto"):
        return {}
    return {"attention_selector": partial(choose, profile, requested)}
