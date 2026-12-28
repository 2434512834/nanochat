import torch
from torch.nn import functional as F
from .loss_chunk import recompute


def chunked_row_mean(evaluate, size, states, labels, *fixed):
    """Combine means over aligned student/label/teacher rows without keeping logits."""
    count = labels.numel()
    if (type(size) is not int or size < 1 or not count or labels.ndim != 1
            or any(len(rows) != count for rows in (states, *fixed))):
        raise ValueError("Expected aligned nonempty supervised rows and a positive chunk size")
    parts = []
    chunks = [tensor.split(size) for tensor in (states, labels, *fixed)]
    for rows, targets, *teacher_rows in zip(*chunks, strict=True):
        # Pass slices as arguments so checkpoint replay cannot capture a later block.
        if torch.is_grad_enabled():
            loss = recompute(evaluate, rows, targets, *teacher_rows)
        else:
            loss = evaluate(rows, targets, *teacher_rows)
        parts.append(loss * (targets.numel() / count))
    return torch.stack(parts).sum()


def chunked_action_logps(project, states, targets, size, temperature):
    """One ordered log probability per selected action, regardless of block boundaries."""
    if (states.ndim != 2 or targets.shape != (len(states),) or not len(states)
            or type(size) is not int or size < 1):
        raise ValueError("Expected aligned nonempty action rows and a positive chunk size")

    def evaluate(rows, labels, reduction):
        logits = project(rows).float()
        if temperature != 1.:
            logits = logits / temperature
        return F.cross_entropy(logits, labels, reduction=reduction)

    return -projected_loss(project, states.unsqueeze(0), targets, size, "none", loss_fn=evaluate)


def supervised_mean(losses, labels):
    """Keep the zero-target graph and divide before rounding to the loss dtype."""
    count = labels.ne(-1).sum().clamp_min(1)
    if losses.device.type == "mps":
        return (losses / count).sum()
    return (losses.sum(dtype=torch.float64) / count).to(losses.dtype)


def projected_loss(project, states, targets, size, reduction, *, loss_fn=None):
    """Recompute projections so backward doesn't retain all chunks of logits."""
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("Unknown reduction")
    # A block sum can overflow before a representable global mean is computed.
    mode = "sum" if reduction == "sum" else "none"

    def evaluate(x, y):
        if loss_fn is not None:
            return loss_fn(x, y, mode)
        logits = project(x).masked_fill(y[:, None].eq(-1), 0)
        return F.cross_entropy(logits, y, ignore_index=-1, reduction=mode)

    labels = targets.flatten()
    parts = []
    for x, y in zip(states.flatten(0, 1).split(size), labels.split(size), strict=True):
        parts.append(recompute(evaluate, x, y) if torch.is_grad_enabled() else evaluate(x, y))
    if reduction == "sum":
        return torch.stack(parts).sum()
    losses = torch.cat(parts)
    return losses if reduction == "none" else supervised_mean(losses, labels)
