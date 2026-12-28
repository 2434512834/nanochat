from importlib.util import find_spec
from functools import partial

import torch


def stage_backend(profile, requested, dtype):
    if requested not in (None, "auto") or not profile:
        return requested
    if profile.attention == "sdpa" or dtype not in (torch.float16, torch.bfloat16):
        return "sdpa"
    return "fa2" if find_spec("flash_attn") else "sdpa"


def choose(profile, requested, config, dtype, independent, mode):
    if requested not in (None, "auto") or not profile:
        return requested
    if config.attention_variant or config.dsa_top_k or config.qsa_budget:
        return "sdpa"
    if requested is None:
        return "fa2" if profile.attention != "sdpa" and dtype in (torch.float16, torch.bfloat16) else "sdpa"
    if (profile.attention == "fa3" and not independent and mode == "full"
            and dtype == torch.bfloat16 and not config.use_mla
            and (config.n_embd // config.n_head) % 8 == 0 and find_spec("kernels")):
        return "fa3"
    return stage_backend(profile, requested, dtype)


def stage_selector(profile, requested, *, independent=False):
    """Resolve advisory profiles against each loaded model's native config."""
    if not profile or requested not in (None, "auto"):
        return {}
    return {"attention_selector": partial(choose, profile, requested, independent=independent, mode="full")}
