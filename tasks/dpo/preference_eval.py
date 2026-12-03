"""Evaluate policy preferences against a frozen reference model."""

import torch

from nanochat.post_training.preference import build_preference_batch, compute_dpo_loss, shard_indices


@torch.no_grad()
def evaluate_preferences(
    dataset,
    max_examples,
    *,
    args,
    policy_model,
    reference_model,
    tokenizer,
    device,
    ddp_rank,
    ddp_world_size,
    reference_cache,
    reduce_weighted_mean,
    reduce_sum,
):
    if dataset is None or max_examples == 0:
        return None
    limit = len(dataset) if max_examples < 0 else min(max_examples, len(dataset))
    if limit <= 0:
        return None
    losses = []
    accuracies = []
    local_indices = shard_indices(limit, ddp_rank, ddp_world_size)
    truncated_responses = 0
    for start in range(0, len(local_indices), args.device_batch_size):
        indices = local_indices[start : start + args.device_batch_size]
        examples = [dataset[index] for index in indices]
        batch = build_preference_batch(
            tokenizer,
            examples,
            max_seq_len=args.max_seq_len,
            device=device,
            allow_response_truncation=args.allow_response_truncation,
        )
        truncated_responses += batch.truncated_response_count
        cached_reference = (
            (None, None)
            if reference_cache is None
            else reference_cache.get_many(indices, batch.example_fingerprints, device=device)
        )
        result = compute_dpo_loss(
            policy_model,
            reference_model,
            batch,
            beta=args.beta,
            label_smoothing=args.dpo_label_smoothing,
            length_normalize=args.length_normalize,
            loss_impl=args.loss_impl,
            loss_chunk_size=args.loss_chunk_size,
            reference_chosen_logps=cached_reference[0],
            reference_rejected_logps=cached_reference[1],
        )
        losses.extend(result.losses.detach().cpu().tolist())
        accuracies.extend(result.accuracy.detach().cpu().tolist())
    local_count = len(losses)
    mean_loss, global_count = reduce_weighted_mean(sum(losses), local_count)
    mean_accuracy, _ = reduce_weighted_mean(sum(accuracies), local_count)
    global_truncated = int(reduce_sum(truncated_responses))
    return {
        "loss": mean_loss,
        "accuracy": mean_accuracy,
        "count": global_count,
        "response_truncation_rate": global_truncated / (2 * global_count),
    }
