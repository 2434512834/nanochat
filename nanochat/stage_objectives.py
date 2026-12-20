"""Objectives for checkpoint-initialized language-model training."""

import torch
import torch.nn.functional as F


def completion_logps(logits, targets):
    token_nll = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")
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
    teacher = teacher_logits.detach()[active].float()
    soft_loss = F.kl_div(
        F.log_softmax(student / temperature, dim=-1),
        F.log_softmax(teacher / temperature, dim=-1),
        reduction="batchmean",
        log_target=True,
    ) * temperature**2
    hard_loss = F.cross_entropy(student, targets[active])
    if metrics is not None:
        metrics.update(kl=soft_loss.detach() / temperature**2, ce=hard_loss.detach())
    return (1 - weight) * hard_loss + weight * soft_loss
