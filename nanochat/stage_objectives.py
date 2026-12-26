"""Objectives for checkpoint-initialized language-model training."""

import torch
import torch.nn.functional as F


def _completion_nll(logits, targets, flat_ce, *, preselected=False):
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("Expected [batch, time, vocab] logits and matching [batch, time] targets")
    if not flat_ce:
        logits = logits.transpose(1, 2)
    if not preselected:
        # Ignoring NLL alone leaves 0 * NaN in the log-softmax backward pass.
        # Compact rows have already excluded every ignored position.
        logits = logits.masked_fill(targets.eq(-100).unsqueeze(-1 if flat_ce else 1), 0)
    if flat_ce:
        # Keep vocabulary rows contiguous. The 2D kernel can change reduction order.
        return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction="none").view_as(targets)
    return F.cross_entropy(logits.float(), targets, reduction="none")


def completion_logps(logits, targets, *, flat_ce=False):
    return -_completion_nll(logits, targets, flat_ce).sum(dim=1)


def paired_logps(logits, targets, lengths, *, flat_ce=False):
    """Score one compact row of chosen then rejected targets, with separate sequence sums."""
    if (logits.ndim != 3 or logits.size(0) != 1 or len(lengths) != 2
            or min(lengths) <= 0 or sum(lengths) != logits.size(1)):
        raise ValueError("Expected two nonempty response spans covering the projected row")
    nll = _completion_nll(logits, targets, flat_ce, preselected=True).squeeze(0)
    return -torch.stack([part.sum() for part in nll.split(lengths)])


def chunked_completion_logps(project, states, targets, lengths, size, *, flat_ce=False):
    """Project a compact row, then sum by response even when a block straddles the pair."""
    from .training_routes.chunked_loss import projected_loss

    if (states.ndim != 3 or states.size(0) != 1 or states.shape[:2] != targets.shape
            or len(lengths) not in (1, 2) or min(lengths) <= 0 or sum(lengths) != targets.size(1)):
        raise ValueError("Expected nonempty responses covering all selected preference positions")

    def evaluate(rows, labels, reduction):
        logits = project(rows.unsqueeze(0))
        return _completion_nll(logits, labels.unsqueeze(0), flat_ce, preselected=True).squeeze(0)

    nll = projected_loss(project, states, targets, size, "none", loss_fn=evaluate)
    return -torch.stack([part.sum() for part in nll.split(lengths)])


def dpo_loss(policy_logps, reference_logps, beta):
    return dpo_margin_loss(policy_logps[0] - policy_logps[1],
                           reference_logps[0] - reference_logps[1], beta)


def checked_preference_margin(margin):
    # Sigmoid or logsigmoid can map infinity to a finite loss and bypass
    # the training loop's rank-synchronized finite-loss check.
    return margin.masked_fill(~torch.isfinite(margin), torch.nan)


def dpo_margin_loss(policy_gap, reference_gap, beta):
    margin = checked_preference_margin(beta * (policy_gap - reference_gap))
    return -F.logsigmoid(margin), margin.detach()


def distillation_loss(student_logits, teacher_logits, targets, temperature, weight, *, metrics=None):
    active = targets != -100
    student = student_logits[active].float()
    if student.size(0) == 0:
        # An empty sum keeps the student graph connected without averaging zero tokens.
        return student.sum()
    teacher = teacher_logits.detach()[active].float() if weight or metrics is not None else None
    return active_distillation_loss(student, teacher, targets[active], temperature, weight, metrics=metrics)


def teacher_topk_log_probs(teacher, temperature, top_k):
    # Choose from normalized scores as before. Selecting raw logits can change
    # rounded ties or hide a nonfinite value outside the selected set.
    values, indices = F.log_softmax(teacher / temperature, dim=-1).topk(top_k)
    return values.log_softmax(-1), indices


def active_distillation_loss(student, teacher, labels, temperature, weight, *,
                             method="forward", top_k=None, metrics=None, topk_target=None):
    """Mean over preselected supervised rows. Never multiply a disabled loss by zero."""
    if method not in ("forward", "reverse", "topk"):
        raise ValueError(f"Unknown KD objective {method}")
    if topk_target is not None and (method != "topk" or teacher is not None):
        raise ValueError("A prepared Top-K target replaces the dense teacher for Top-K KD only")
    if weight == 0 and metrics is None:
        return F.cross_entropy(student, labels)
    p = F.log_softmax(student / temperature, dim=-1)
    if method == "topk":
        if topk_target is None:
            topk_target = teacher_topk_log_probs(teacher, temperature, top_k)
        q, indices = topk_target
        # The student still normalizes over the full vocabulary.
        p = p.gather(-1, indices)
    else:
        q = F.log_softmax(teacher / temperature, dim=-1)
        if method == "reverse":
            p, q = q, p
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
