"""Objectives for checkpoint-initialized language-model training."""

import torch.nn.functional as F


def completion_logps(logits, targets, *, flat_ce=False):
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("Expected [batch, time, vocab] logits and matching [batch, time] targets")
    # Ignoring NLL alone leaves 0 * NaN in the log-softmax backward pass.
    mask = targets.eq(-100)
    if flat_ce:
        # Keep vocabulary rows contiguous. The 2D kernel can change reduction order.
        safe = logits.masked_fill(mask.unsqueeze(-1), 0)
        token_nll = F.cross_entropy(safe.flatten(0, 1).float(), targets.flatten(), reduction="none").view_as(targets)
    else:
        safe = logits.transpose(1, 2).masked_fill(mask.unsqueeze(1), 0)
        token_nll = F.cross_entropy(safe.float(), targets, reduction="none")
    return -token_nll.sum(dim=1)


def dpo_loss(policy_logps, reference_logps, beta):
    return dpo_margin_loss(policy_logps[0] - policy_logps[1],
                           reference_logps[0] - reference_logps[1], beta)


def dpo_margin_loss(policy_gap, reference_gap, beta):
    margin = beta * (policy_gap - reference_gap)
    return -F.logsigmoid(margin), margin.detach()


def distillation_loss(student_logits, teacher_logits, targets, temperature, weight, *, metrics=None):
    active = targets != -100
    student = student_logits[active].float()
    if student.size(0) == 0:
        # An empty sum keeps the student graph connected without averaging zero tokens.
        return student.sum()
    teacher = teacher_logits.detach()[active].float() if weight or metrics is not None else None
    return active_distillation_loss(student, teacher, targets[active], temperature, weight, metrics=metrics)


def active_distillation_loss(student, teacher, labels, temperature, weight, *,
                             method="forward", top_k=None, metrics=None):
    """Mean over preselected supervised rows. Never multiply a disabled loss by zero."""
    if method not in ("forward", "reverse", "topk"):
        raise ValueError(f"Unknown KD objective {method}")
    if weight == 0 and metrics is None:
        return F.cross_entropy(student, labels)
    p = F.log_softmax(student / temperature, dim=-1)
    q = F.log_softmax(teacher / temperature, dim=-1)
    if method == "reverse":
        p, q = q, p
    elif method == "topk":
        values, indices = q.topk(top_k)
        p, q = p.gather(-1, indices), values.log_softmax(-1)
    kl = F.kl_div(p, q, reduction="batchmean", log_target=True)
    soft_loss = kl * temperature**2
    if weight == 1 and metrics is None:
        return soft_loss
    hard_loss = F.cross_entropy(student, labels)
    if metrics is not None:
        metrics.update(kl=kl.detach(), ce=hard_loss.detach())
    if weight == 0:
        return hard_loss
    if weight == 1:
        return soft_loss
    return (1 - weight) * hard_loss + weight * soft_loss
