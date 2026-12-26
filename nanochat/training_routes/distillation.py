import torch

from nanochat.stage_objectives import active_distillation_loss, teacher_topk_log_probs
from .chunked_loss import chunked_row_mean
from .teachers import TeacherMixture, selected_states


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


def chunked_kd_loss(model, reference, inputs, positions, labels, teacher_inputs, teacher_positions, args):
    """Keep selected hidden rows and recompute both heads, never the causal trunks."""
    size = args.kd_chunk_size
    mixture = isinstance(reference, TeacherMixture)
    fixed = []
    if args.soft_weight:
        teachers = [t for t, _ in reference.teachers] if mixture else [reference]
        with torch.no_grad():
            fixed = [selected_states(t, teacher_inputs, teacher_positions) for t in teachers]
    states = selected_states(model, inputs, positions)

    def evaluate(student_rows, targets, *teacher_rows):
        teacher = topk = None
        if teacher_rows:
            # Project *inside* the checkpoint so even reverse KL doesn't retain
            # one full target distribution per supervised row until backward.
            with torch.no_grad():
                if mixture:
                    teacher = reference.mix(lambda t, i: t._project_logits(teacher_rows[i]))
                else:
                    teacher = reference._project_logits(teacher_rows[0])
                if args.kd_loss == "topk":
                    teacher, topk = prepare_topk_teacher(teacher, args)
        return kd_loss(model._project_logits(student_rows), teacher, targets, args,
                       preselected=True, topk_target=topk)

    return chunked_row_mean(evaluate, size, states, labels, *fixed)
