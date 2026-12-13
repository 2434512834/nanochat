"""
A number of functions that help with evaluating a base model.
"""
import math
import torch
import torch.distributed as dist
import torch.nn.functional as F


def _require_finite_scored_losses(losses, label):
    """Fail every evaluation rank together when a scored loss is nonfinite."""
    failed = (~torch.isfinite(losses).all()).to(dtype=torch.int32)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if bool(failed.item()):
        raise ValueError(f"{label} has NaN or Inf at a scored target position")

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes, *, reset_document_positions=False):
    """
    Instead of the naive 'mean loss', this function returns the bits per byte (bpb),
    which is a tokenization vocab size-independent metric, meaning you are still comparing
    apples:apples if you change the vocab size. The way this works is that instead of just
    calculating the average loss as usual, you calculate the sum loss, and independently
    also the sum bytes (of all the target tokens), and divide. This normalizes the loss by
    the number of bytes that the target tokens represent.

    The added complexity is so that:
    1) All "normal" tokens are normalized by the length of the token in bytes
    2) No special tokens (e.g. <|bos|>) are included in the metric - they are masked out.
    3) No actively masked tokens (using ignore_index of e.g. -1) are included in the metric.

    In addition to evaluate_loss, we need the token_bytes tensor:
    It is a 1D tensor of shape (vocab_size,), indicating the number of bytes for
    each token id, or 0 if the token is to not be counted (e.g. special tokens).
    """
    if steps <= 0:
        raise ValueError("BPB evaluation requires at least one batch; increase the evaluation token budget.")
    # record the losses
    total_nats = torch.tensor(0.0, dtype=torch.float64, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        batch = next(batch_iter)
        if len(batch) == 2:
            x, y = batch
            document_ids = None
        elif len(batch) == 3:
            x, y, document_ids = batch
        elif len(batch) == 4:
            # SFT evaluation also carries logical exposure IDs for coverage.
            x, y, _, document_ids = batch
        else:
            raise ValueError("BPB batches must contain (x, y), (x, y, document_ids), or SFT (x, y, count, document_ids).")
        if document_ids is None and reset_document_positions:
            raise ValueError("RoPE position reset requires document_ids in every BPB batch.")
        if document_ids is None:
            loss2d = model(x, y, loss_reduction='none') # (B, T)
        elif reset_document_positions:
            loss2d = model(x, y, loss_reduction='none', document_ids=document_ids,
                           reset_document_positions=True)
        else:
            loss2d = model(x, y, loss_reduction='none', document_ids=document_ids)
        loss2d = loss2d.view(-1) # flatten
        y = y.view(-1) # flatten
        # Select score-bearing positions *before* reduction. NaN multiplied by
        # a zero mask remains NaN, so a masked multiplication is not sufficient.
        valid = y >= 0
        y_safe = torch.where(valid, y, torch.zeros_like(y))
        num_bytes2d = torch.where(valid, token_bytes[y_safe], 0)
        scored = num_bytes2d > 0
        selected = loss2d[scored]
        _require_finite_scored_losses(selected, "BPB evaluation")
        total_nats += selected.sum(dtype=torch.float64)
        total_bytes += num_bytes2d.sum(dtype=torch.int64)
    # sum reduce across all ranks
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # move both to cpu, calculate bpb and return
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if total_bytes <= 0:
        raise ValueError("BPB evaluation has zero valid target bytes across all ranks.")
    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb


@torch.no_grad()
def evaluate_sft_metrics(model, batches, steps, token_bytes, assistant_end_id, *,
                         reset_document_positions=False):
    """Evaluate byte-normalized text plus all supervised and stop-token targets.

    A local rank may have no examples. All validity checks happen only after
    global reduction so that unequal finite SFT splits remain synchronized.
    """
    if steps <= 0:
        raise ValueError("SFT evaluation requires at least one batch.")
    nats = torch.zeros(2, dtype=torch.float64, device=model.get_device())
    counts = torch.zeros(4, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        batch = next(batch_iter)
        if len(batch) == 4:
            x, y, _, document_ids = batch
        elif len(batch) == 3:
            x, y, document_ids = batch
        else:
            raise ValueError("SFT evaluation batches require targets and document IDs.")
        if document_ids is None and reset_document_positions:
            raise ValueError("RoPE position reset requires document IDs in every SFT batch.")
        kwargs = {}
        if document_ids is not None:
            kwargs["document_ids"] = document_ids
        if reset_document_positions:
            kwargs["reset_document_positions"] = True
        logits = model(x, **kwargs)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1),
            ignore_index=-1, reduction="none",
        ).reshape_as(y)
        valid = y >= 0
        safe_targets = torch.where(valid, y, torch.zeros_like(y))
        byte_lengths = torch.where(valid, token_bytes[safe_targets], 0)
        text_targets = byte_lengths > 0
        stop_targets = y == assistant_end_id
        _require_finite_scored_losses(losses[valid], "SFT evaluation")
        nats[0] += losses[text_targets].sum(dtype=torch.float64)
        nats[1] += losses[valid].sum(dtype=torch.float64)
        counts[0] += byte_lengths.sum()
        counts[1] += valid.sum()
        counts[2] += stop_targets.sum()
        counts[3] += ((logits.argmax(dim=-1) == assistant_end_id) & stop_targets).sum()
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    bytes_total, targets_total, stop_total, stop_correct = (int(value) for value in counts.tolist())
    if bytes_total <= 0 or targets_total <= 0:
        raise ValueError("SFT evaluation has zero valid target bytes or supervised targets across all ranks.")
    return {
        "bpb": float(nats[0].item() / (math.log(2) * bytes_total)),
        "target_ce": float(nats[1].item() / targets_total),
        "assistant_end_accuracy": (stop_correct / stop_total if stop_total else None),
        "assistant_end_count": stop_total,
        "valid_targets": targets_total,
        "valid_bytes": bytes_total,
    }
