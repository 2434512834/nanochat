"""Mix teacher probabilities at the same temperature as the student loss."""
import math
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model, tokenizer_sha256


def selected_states(model, inputs, positions):
    states = model(inputs, logits_mode="hidden").flatten(0, 1)
    return states.index_select(0, positions)


def project_positions(model, inputs, positions):
    if positions is None:
        return model(inputs)
    return model._project_logits(selected_states(model, inputs, positions))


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

    def for_task(self, task):
        if not self.routes:
            return self
        if task not in self.routes:
            raise ValueError(f"No teacher route for task {task!r}")
        return self.routes[task]

    def __call__(self, inputs, *, positions=None, task=None):
        return self.for_task(task).mix(lambda teacher, _: project_positions(teacher, inputs, positions))

    @torch.no_grad()
    def mix(self, project):
        """Stream one teacher projection at a time in the selected route's weight order."""
        mixture = None
        for i, (teacher, weight) in enumerate(self.teachers):
            logits = project(teacher, i).float()
            # A float32 projection can alias teacher-owned storage. Only reuse
            # the private log_softmax result inside this no-grad calculation.
            log_p = (logits / self.temperature).log_softmax(-1)
            del logits
            log_p.add_(math.log(weight) - self.log_total)
            if mixture is None:
                mixture = log_p
            else:
                if log_p.shape != mixture.shape:
                    raise ValueError("Teacher distributions must cover the same positions and vocabulary")
                torch.logaddexp(mixture, log_p, out=mixture)
            del log_p
        return mixture.mul_(self.temperature)


def load_mixture(args, primary, tokenizer, device, precision, *, attention_backend=None):
    teachers = [(primary, 1.0)]
    records = []
    seen = {(args.teacher_dir.resolve(), args.teacher_step)}
    backend = attention_backend or args.attention_backend or "auto"
    for directory, step, weight in args.extra_teacher:
        path, step, weight = Path(directory).resolve(), int(step), float(weight)
        if not math.isfinite(weight) or weight <= 0 or step < 0:
            raise ValueError("Invalid teacher step or weight")
        if path == args.output_dir.resolve() or (path, step) in seen:
            raise ValueError("Duplicate teacher or teacher in output directory")
        seen.add((path, step))
        model, tok, meta = build_model(
            path, step, device, "eval", attention_backend=backend, precision_policy=precision,
        )
        if (tokenizer_sha256(tok) != tokenizer_sha256(tokenizer)
                or model.config.vocab_size != primary.config.vocab_size):
            raise ValueError("Teacher vocabulary or tokenizer differs")
        model.requires_grad_(False)
        teachers.append((model, weight))
        records.append((meta, weight))
    return TeacherMixture(teachers, args.temperature, getattr(args, "teacher_route", None)), records
