"""Recurrent auxiliary predictions using the final FFN and tied output projection."""
import torch
import torch.nn.functional as F
from .chunked_loss import projected_loss


def resolve_depth(enabled, depth, *, explicit=False, resume=False):
    """Legacy positive depths enable MTP. Never silently change a resumed objective."""
    if enabled is True and not explicit and not resume:
        return 1
    if depth < 0 or (enabled is not None and enabled != (depth > 0)):
        raise ValueError("--mtp/--no-mtp conflicts with --mtp-depth or saved MTP objective")
    return depth


def future_labels(labels, depth, bos):
    # A shifted prediction must not use any ignored label or enter a new document.
    valid = labels.ne(-1) & labels.ne(bos)
    for offset in range(1, depth + 1):
        future = labels[:, offset:]
        valid = valid[:, :-1] & future.ne(-1) & future.ne(bos)
        yield future.masked_fill(~valid, -1)


def auxiliary_loss(model, states, labels, depth, bos):
    total = 0
    for offset, targets in enumerate(future_labels(labels, depth, bos), start=1):
        previous = labels[:, offset - 1:-1].clamp_min(0)
        teacher = model.transformer.wte(previous).to(states.dtype)
        hidden = F.rms_norm(states[:, :-1] + teacher, (states.size(-1),))
        states = F.rms_norm(hidden + model.transformer.h[-1].mlp(hidden), (states.size(-1),))
        size = model.loss_chunk_size or targets.numel()
        total = total + projected_loss(model._project_logits, states, targets, size, "sum",
                                       loss_fn=model._training_loss)
    return total / depth
