"""Convert sampled RL trajectories to masked policy targets."""

import torch


def policy_logp(model, inputs, targets, *, sampled_tokens=None):
    """Keep the full context and restore a logp for every input position.

    sampled_tokens, when provided, is the exact host count from the same
    validated masks that built this microbatch. Do not recount on the GPU.
    """
    if sampled_tokens is not None and 0 < sampled_tokens < targets.numel():
        losses = model(inputs, targets, loss_reduction="none",
                       sparse_lm_head_capacity=sampled_tokens,
                       sparse_lm_head_targets_verified=True)
    else:
        # Preserve the connected zero loss for empty passes in a mixed group.
        losses = model(inputs, targets, loss_reduction="none")
    return -losses.view_as(inputs)


def tensorize_rollouts(prompt_tokens, metadata, pad_token, device, *, transfer=None):
    """Include sampled terminal tokens and exclude prompt/tool/padding targets.

    The Engine's user-visible sequence omits EOS/BOS, but the policy sampled
    that terminal decision. Its log-probability belongs to the trajectory.
    """
    if not prompt_tokens or not metadata:
        raise ValueError("RL rollout requires a prompt and at least one sample")
    sequences, sample_masks = [], []
    for index, item in enumerate(metadata):
        if item["finish_reason"] not in ("eos", "bos", "length"):
            raise ValueError(f"RL rollout {index} has no valid finish reason")
        generated = item["generated_token_ids"]
        sampled = item["generated_sample_masks"]
        if (not generated or len(generated) != item["generated_count"]
                or len(sampled) != len(generated) or any(mask not in (0, 1) for mask in sampled)):
            raise ValueError(f"RL rollout {index} has mismatched tokens and masks")
        if item["last_token_id"] != generated[-1]:
            raise ValueError(f"RL rollout {index} has a mismatched last token")
        if item["finish_reason"] in ("eos", "bos") and item["terminal_token_id"] != generated[-1]:
            raise ValueError(f"RL rollout {index} has a mismatched terminal token")
        if item["finish_reason"] == "length" and item["terminal_token_id"] is not None:
            raise ValueError(f"RL rollout {index} fabricated a terminal token on truncation")
        if item["finish_reason"] != "length" and not sampled[-1]:
            raise ValueError(f"RL rollout {index} terminal decision was not sampled")
        sequences.append(prompt_tokens + generated)
        sample_masks.append([0] * len(prompt_tokens) + sampled)
    max_length = max(map(len, sequences))
    padded = [seq + [pad_token] * (max_length - len(seq)) for seq in sequences]
    masks = [mask + [0] * (max_length - len(mask)) for mask in sample_masks]
    destination = "cpu" if transfer is not None else device
    ids = torch.tensor(padded, dtype=torch.long, device=destination)
    mask_ids = torch.tensor(masks, dtype=torch.bool, device=destination)
    if transfer is not None:
        ids, mask_ids = transfer.stage((ids, mask_ids))
    inputs = ids[:, :-1]
    targets = ids[:, 1:].clone()
    targets[~mask_ids[:, 1:]] = -1
    return sequences, inputs, targets
