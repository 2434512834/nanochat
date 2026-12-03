"""Validation metrics for the PRM training loop."""

import torch

from nanochat.post_training.process_reward import build_process_step_batch, process_step_loss


@torch.no_grad()
def evaluate_process_reward_model(
    model,
    tokenizer,
    dataset,
    *,
    max_seq_len,
    examples_per_step,
    max_examples,
    allow_response_truncation,
    device,
    pinned_host_transfer=False,
):
    model.eval()
    total = min(len(dataset), max_examples if max_examples > 0 else len(dataset))
    losses = []
    accuracies = []
    positives = []
    cursor = 0
    while cursor < total:
        examples = dataset[cursor : min(total, cursor + examples_per_step)]
        batch = build_process_step_batch(
            tokenizer,
            examples,
            max_seq_len=max_seq_len,
            device=device,
            allow_response_truncation=allow_response_truncation,
            pinned_host_transfer=pinned_host_transfer,
        )
        result = process_step_loss(model, batch)
        if not bool(torch.isfinite(result.loss.detach()).item()):
            raise FloatingPointError("non-finite PRM validation loss")
        losses.append(float(result.loss.item()) * len(examples))
        accuracies.append(float(result.accuracy.mean().item()) * len(examples))
        positives.append(float(batch.labels.mean().item()) * len(examples))
        cursor += len(examples)
    denom = max(total, 1)
    model.train()
    return {
        "loss": sum(losses) / denom,
        "accuracy": sum(accuracies) / denom,
        "positive_rate": sum(positives) / denom,
        "examples": total,
    }
