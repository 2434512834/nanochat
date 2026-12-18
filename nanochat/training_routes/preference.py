import torch.nn.functional as F
from nanochat.stage_objectives import dpo_loss


def preference_loss(kind, policy, reference, beta, lengths, margin):
    if kind == "dpo":
        return dpo_loss(policy, reference, beta)
    scores = policy / lengths
    if kind == "simpo":
        gap = beta * (scores[0] - scores[1]) - margin
        return -F.logsigmoid(gap), gap.detach()
    if kind == "ipo":
        scores = scores - reference / lengths
        gap = scores[0] - scores[1]
        return (gap - 0.5 / beta).square(), gap.detach()
    raise ValueError(kind)
