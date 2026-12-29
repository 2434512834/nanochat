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
    # Policy rollouts use detached scores. Reduce these small groups in
    # double precision, rounding only the final advantage. Preserve the
    # native differentiable loss and gradient contract for trainable rewards.
    dtype = rewards.dtype
    if not rewards.requires_grad and rewards.device.type in ("cpu", "cuda") and rewards.is_floating_point():
        rewards = rewards.double()
    # When rewards are close, rounding the mean can erase one side of the
    # signal. Subtraction is exact for same-sign values within a factor of two.
    # Translate before both reductions, without a CUDA host-side decision.
    lo, hi = torch.aminmax(rewards.detach())
    offset = torch.where((lo >= hi * 0.5) | (hi <= lo * 0.5), lo, 0)
    rewards = rewards - offset
    centered = rewards - rewards.mean()
    if method == "grpo":
        centered = centered / rewards.std(unbiased=False).clamp_min(1e-6)
    elif method == "rloo" and rewards.numel() > 1:
        centered = centered * (rewards.numel() / (rewards.numel() - 1))
    elif method != "center":
        raise ValueError(f"Invalid method or group size: {method}")
    return centered.to(dtype)


def verifiable_group_signal(raw, shaped):
    """Auxiliary scores cannot activate a group with no verifier contrast."""
    if raw.shape != shaped.shape or not raw.numel():
        raise ValueError("Verifier and shaped reward groups must align")
    if not torch.isfinite(raw).all() or not torch.isfinite(shaped).all():
        raise ValueError("Nonfinite reward group")
    flat = bool(raw.max() == raw.min())
    return (raw if flat else shaped), flat
