"""
A number of functions that help with evaluating a base model.
"""

import math

import torch
import torch.distributed as dist

from nanochat.tokenizer.tokenizer import get_token_bytes_for_tokenizer as load_token_bytes_for_tokenizer


def token_bytes_to_tensor(token_bytes, device="cpu"):
    """Convert validated token byte lengths to the tensor used by BPB evaluation."""
    return torch.tensor(token_bytes, dtype=torch.int32, device=device)


def get_token_bytes_for_tokenizer(tokenizer, device="cpu"):
    """Load validated token byte lengths and convert them at the torch boundary."""
    token_bytes = load_token_bytes_for_tokenizer(tokenizer)
    return token_bytes_to_tensor(token_bytes, device=device)


@torch.no_grad()
def evaluate_bpb(
    model, batches, steps, token_bytes, loss_impl="full", loss_chunk_size=1024, *, counts=None
):
    """
    Instead of the naive 'mean loss', this function returns the bits per byte (bpb),
    which is a tokenization vocab size-independent metric, meaning you are still comparing
    apples:apples if you change the vocab size. The way this works is that instead of just
    calculating the average loss as usual, you calculate the sum loss, and independently
    also the sum bytes (of all the target tokens), and divide. This normalizes the loss by
    the number of bytes that the target tokens represent.

    The added complexity is so that:
    1) All "normal" tokens are normalized by the length of the token in bytes
    2) Structural special tokens (e.g. <|im_start|>) are excluded. Atomic text
       controls such as <think> count their UTF-8 bytes like visible text.
    3) No actively masked tokens (using ignore_index of e.g. -1) are included in the metric.

    In addition to evaluate_loss, we need the token_bytes tensor:
    It is a 1D tensor of shape (vocab_size,), indicating the number of bytes for
    each token id, or 0 if the token is to not be counted (e.g. structural specials).
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")

    # record the losses
    device = torch.device(model.get_device())
    # Accumulate in the wider type before either the local sum or the global
    # reduction can overflow on individually finite token losses.
    nats_dtype = torch.float32 if device.type == "mps" else torch.float64
    total_nats = torch.zeros((), dtype=nats_dtype, device=device)
    total_bytes = torch.zeros((), dtype=torch.int64, device=device)
    if counts is not None:
        input_slots = 0
        batch_counts = torch.zeros(5, dtype=torch.int64, device=device)
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        # Compare in int32 for MPS, which lacks this int64 comparison.
        valid_targets = (y.int() if y.device.type == "mps" else y) >= 0
        if counts is not None:
            input_slots += x.numel()
            batch_counts[1] += valid_targets.sum()
            batch_counts[2] += valid_targets.any(dim=1).sum()
        loss2d = model(
            x,
            y,
            loss_reduction="none",
            loss_impl=loss_impl,
            loss_chunk_size=loss_chunk_size,
        ).reshape(y.shape)
        safe_targets = y.masked_fill(~valid_targets, 0)
        target_bytes = token_bytes[safe_targets].masked_fill(~valid_targets, 0)
        scored_targets = target_bytes > 0
        if counts is not None:
            batch_counts[3] += scored_targets.sum()
            batch_counts[4] += scored_targets.any(dim=1).sum()
        total_nats += loss2d.masked_fill(~scored_targets, 0).sum(dtype=nats_dtype)
        total_bytes += target_bytes.sum()
    # sum reduce across all ranks
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # move both to cpu, calculate bpb and return
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if not math.isfinite(total_nats):
        raise FloatingPointError("BPB evaluation measured non-finite loss on scored targets")
    if total_bytes == 0:
        raise RuntimeError(
            "BPB evaluation measured zero target bytes; check the evaluation "
            "budget, target masks, and token byte table"
        )
    if counts is not None:
        batch_counts[0] = input_slots
        if world_size > 1:
            dist.all_reduce(batch_counts, op=dist.ReduceOp.SUM)
        input_slots, supervised_tokens, supervised_rows, scored_tokens, scored_rows = batch_counts.tolist()
        counts.update(
            input_token_slots=input_slots,
            supervised_tokens=supervised_tokens,
            supervised_rows=supervised_rows,
            scored_tokens=scored_tokens,
            scored_rows=scored_rows,
            scored_bytes=total_bytes,
        )
    return total_nats / (math.log(2) * total_bytes)
