import torch


def group_advantages(rewards, method):
    if not rewards.numel():
        raise ValueError("Empty reward group")
    # A floating mean may differ from every element of a constant group.
    # Translate only exact ties before reduction. Keep Inf - Inf nonfinite
    # and avoid a host-side decision for CUDA rollouts.
    first = rewards.reshape(-1)[0]
    offset = torch.where((rewards == first).all(), first, 0)
    rewards = rewards - offset
    centered = rewards - rewards.mean()
    if method == "center":
        return centered
    if method == "grpo":
        return centered / rewards.std(unbiased=False).clamp_min(1e-6)
    if method == "rloo" and rewards.numel() > 1:
        return centered * (rewards.numel() / (rewards.numel() - 1))
    raise ValueError(f"Invalid method or group size: {method}")
