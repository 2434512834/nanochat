"""Mix teacher probabilities at the same temperature as the student loss."""
import math
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model, tokenizer_sha256


def project_positions(model, inputs, positions):
    if positions is None:
        return model(inputs)
    states = model(inputs, logits_mode="hidden").flatten(0, 1)
    return model._project_logits(states.index_select(0, positions))


class TeacherMixture:
    def __init__(self, teachers, temperature, routes=None):
        self.teachers = teachers
        self.temperature = temperature
        self.capacity = min(model.config.sequence_len for model, _ in teachers)
        self.routes = {task: TeacherMixture([teachers[i] for i in indices], temperature)
                       for task, indices in (routes or {}).items()}
        try:
            self.log_total = math.log(math.fsum(weight for _, weight in teachers))
        except OverflowError:
            scale = max(weight for _, weight in teachers)
            self.log_total = math.log(scale) + math.log(math.fsum(weight / scale for _, weight in teachers))

    @torch.no_grad()
    def __call__(self, inputs, *, positions=None, task=None):
        if self.routes:
            if task not in self.routes:
                raise ValueError(f"No teacher route for task {task!r}")
            return self.routes[task](inputs, positions=positions)
        mixture = None
        for teacher, weight in self.teachers:
            logits = project_positions(teacher, inputs, positions).float()
            log_p = (logits / self.temperature).log_softmax(-1) + (math.log(weight) - self.log_total)
            mixture = log_p if mixture is None else torch.logaddexp(mixture, log_p)
            del logits
        return mixture * self.temperature


def load_mixture(args, primary, tokenizer, device, precision):
    teachers = [(primary, 1.0)]
    records = []
    seen = {(args.teacher_dir.resolve(), args.teacher_step)}
    for directory, step, weight in args.extra_teacher:
        path, step, weight = Path(directory).resolve(), int(step), float(weight)
        if not math.isfinite(weight) or weight <= 0 or step < 0:
            raise ValueError("Invalid teacher step or weight")
        if path == args.output_dir.resolve() or (path, step) in seen:
            raise ValueError("Duplicate teacher or teacher in output directory")
        seen.add((path, step))
        model, tok, meta = build_model(path, step, device, "eval", attention_backend=args.attention_backend or "auto", precision_policy=precision)
        if (tokenizer_sha256(tok) != tokenizer_sha256(tokenizer)
                or model.config.vocab_size != primary.config.vocab_size):
            raise ValueError("Teacher vocabulary or tokenizer differs")
        model.requires_grad_(False)
        teachers.append((model, weight))
        records.append((meta, weight))
    return TeacherMixture(teachers, args.temperature, getattr(args, "teacher_route", None)), records
