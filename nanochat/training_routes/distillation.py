import torch

from nanochat.stage_objectives import active_distillation_loss, teacher_topk_log_probs


def prepare_topk_teacher(teacher, args):
    """Keep only the smaller representation alive through the student forward."""
    k = args.teacher_top_k
    # One FP32 log probability and one int64 index per retained vocabulary item.
    if (4 + 8) * k >= teacher.element_size() * teacher.size(-1):
        return teacher, None
    return None, teacher_topk_log_probs(teacher.detach().float(), args.temperature, k)


def kd_loss(student, teacher, labels, args, *, preselected=False, topk_target=None):
    if topk_target is not None and (not preselected or teacher is not None):
        raise ValueError("Prepared Top-K KD requires aligned supervised rows and no dense teacher")
    if not preselected:
        active = labels.ne(-100)
        student, labels = student[active], labels[active]
        if args.soft_weight:
            teacher = teacher.detach()[active]
    if not labels.numel():
        return student.float().sum()
    return active_distillation_loss(
        student.float(), teacher.detach().float() if args.soft_weight and topk_target is None else None,
        labels, args.temperature, args.soft_weight,
        method=args.kd_loss, top_k=getattr(args, "teacher_top_k", None), topk_target=topk_target,
    )
