import torch.nn.functional as F
from nanochat.stage_objectives import distillation_loss


def kd_loss(student, teacher, labels, args):
    if args.kd_loss == "forward":
        return distillation_loss(student, teacher, labels, args.temperature, args.soft_weight)
    active = labels.ne(-100)
    s = student[active].float()
    if s.size(0) == 0 and args.kd_loss in ("reverse", "topk"):
        return s.sum()
    t = teacher.detach()[active].float()
    temp = args.temperature
    p = F.log_softmax(s / temp, dim=-1)
    q = F.log_softmax(t / temp, dim=-1)
    if args.kd_loss == "reverse":
        soft = F.kl_div(q, p, reduction="batchmean", log_target=True)
    elif args.kd_loss == "topk":
        values, indices = q.topk(args.teacher_top_k)
        soft = F.kl_div(p.gather(-1, indices), values.log_softmax(-1),
                        reduction="batchmean", log_target=True)
    else:
        raise ValueError(args.kd_loss)
    hard = F.cross_entropy(s, labels[active])
    return (1 - args.soft_weight) * hard + args.soft_weight * temp**2 * soft
