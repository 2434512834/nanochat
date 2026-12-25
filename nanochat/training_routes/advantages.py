import torch


@torch.no_grad()
def terminal_gae(values, reward, gamma, gae_lambda):
    """GAE on the action subsequence of a completed episode, with V(terminal)=0."""
    if values.ndim != 1 or not values.numel() or not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("Expected nonempty action values and GAE discounts in [0, 1]")
    values = values.float()
    # No discount for observation/prompt tokens. Only the last action earns the reward.
    advantages = torch.cat((gamma * values[1:], values.new_tensor([reward]))) - values
    # Parallel suffix scan avoids a Python loop over individual CUDA tokens.
    stride = 1
    decay = gamma * gae_lambda
    while stride < values.numel():
        advantages = torch.cat((advantages[:-stride] + decay * advantages[stride:], advantages[-stride:]))
        decay *= decay
        stride *= 2
    return advantages, advantages + values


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
