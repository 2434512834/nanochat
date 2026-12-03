"""Validation metrics for the RM training loop."""

import torch

from nanochat.post_training.preference import build_preference_batch
from nanochat.post_training.reward_model import reward_pair_loss
from tasks.reward_model_eval import reward_pair_metrics


@torch.no_grad()
def evaluate_reward_model(
    model,
    tokenizer,
    dataset,
    *,
    max_seq_len,
    examples_per_step,
    max_examples,
    allow_response_truncation,
    device,
    calibration_bins=10,
    margin=0.0,
    pinned_host_transfer=False,
):
    model.eval()
    total = min(
        dataset.num_examples(), max_examples if max_examples > 0 else dataset.num_examples()
    )
    losses = []
    chosen_rewards = []
    rejected_rewards = []
    cursor = 0
    while cursor < total:
        examples = [
            dataset.get_example(i) for i in range(cursor, min(total, cursor + examples_per_step))
        ]
        batch = build_preference_batch(
            tokenizer,
            examples,
            max_seq_len=max_seq_len,
            device=device,
            allow_response_truncation=allow_response_truncation,
            pinned_host_transfer=pinned_host_transfer,
        )
        result = reward_pair_loss(model, batch, margin=margin)
        if not bool(torch.isfinite(result.loss.detach()).item()):
            raise FloatingPointError("non-finite RM validation loss")
        losses.append(float(result.loss.item()) * len(examples))
        chosen_rewards.append(result.chosen_rewards.detach().cpu())
        rejected_rewards.append(result.rejected_rewards.detach().cpu())
        cursor += len(examples)
    denom = max(total, 1)
    pair_metrics = reward_pair_metrics(
        torch.cat(chosen_rewards),
        torch.cat(rejected_rewards),
        num_bins=calibration_bins,
        target_margin=margin,
    )
    model.train()
    return {
        "loss": sum(losses) / denom,
        **pair_metrics,
    }
