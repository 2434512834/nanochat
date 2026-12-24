from nanochat.stage_objectives import active_distillation_loss


def kd_loss(student, teacher, labels, args, *, preselected=False):
    if not preselected:
        active = labels.ne(-100)
        student, labels = student[active], labels[active]
        if args.soft_weight:
            teacher = teacher.detach()[active]
    if not labels.numel():
        return student.float().sum()
    return active_distillation_loss(
        student.float(), teacher.detach().float() if args.soft_weight else None,
        labels, args.temperature, args.soft_weight,
        method=args.kd_loss, top_k=getattr(args, "teacher_top_k", None),
    )
