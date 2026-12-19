import torch
from torch.nn import functional as F
from .recompute import recompute


def projected_loss(project, states, targets, size, reduction, *, loss_fn=None):
    """Recompute projections so backward doesn't retain all chunks of logits."""
    def evaluate(x, y):
        if loss_fn is not None:
            return loss_fn(x, y, "none" if reduction == "none" else "sum")
        return F.cross_entropy(project(x), y, ignore_index=-1,
                               reduction="none" if reduction == "none" else "sum")

    labels = targets.flatten()
    parts = []
    for x, y in zip(states.flatten(0, 1).split(size), labels.split(size), strict=True):
        parts.append(recompute(evaluate, x, y) if torch.is_grad_enabled() else evaluate(x, y))
    if reduction == "none":
        return torch.cat(parts)
    total = torch.stack(parts).sum()
    if reduction == "sum":
        return total
    if reduction != "mean":
        raise ValueError("Unknown reduction")
    return total / labels.ne(-1).sum().clamp_min(1)
