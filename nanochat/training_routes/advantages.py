def group_advantages(rewards, method):
    centered = rewards - rewards.mean()
    if method == "center":
        return centered
    if method == "grpo":
        return centered / rewards.std(unbiased=False).clamp_min(1e-6)
    if method == "rloo" and rewards.numel() > 1:
        return centered * (rewards.numel() / (rewards.numel() - 1))
    raise ValueError(f"Invalid method or group size: {method}")
