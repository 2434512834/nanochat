import torch

from nanochat.stage_objectives import completion_logps
from .distillation import kd_loss
from .byte_distillation import ByteTeacher
from .preference import preference_loss
from .teachers import TeacherMixture, project_positions


def make_objective(mode, model, reference, args, device):
    def score(net, x, y, start):
        if start:
            # Keep the complete causal context, slicing only the final states.
            states = net(x, logits_mode="hidden")
            logits = net._project_logits(states[:, start:])
        else:
            logits = net(x)
        flat_ce = getattr(args, "flat_completion_ce", False)
        return completion_logps(logits, y[:, start:], flat_ce=flat_ce).squeeze(0)

    def objective(example, prepared=None):
        if mode == "dpo":
            if args.preference == "kto":
                from .preference import kto_feedback
                # Training is unary. Held-out pairs use both utilities to measure strict wins.
                signs = (example.info["desirable"],) if len(example) == 1 else (True, False)
                results = []
                for i, ((ids, targets), positive) in enumerate(zip(example, signs, strict=True)):
                    x, y = (prepared[i] if prepared is not None else
                            (torch.tensor([ids], device=device), torch.tensor([targets], device=device)))
                    start = next(j for j, label in enumerate(targets) if label != -100) if args.skip_prompt_logits else 0
                    def project(net):
                        return net._project_logits(net(x, logits_mode="hidden")[:, start:]) if start else net(x)
                    with torch.no_grad():
                        fixed = project(reference)
                    results.append(kto_feedback(project(model), fixed, y[:, start:], positive, args.beta))
                if len(results) == 1:
                    return results[0]
                good, bad = results
                return (good[0] + bad[0]) * .5, good[1] - bad[1]
            scores, baseline = [], []
            for i, (ids, targets) in enumerate(example):
                if prepared is None:
                    x, y = torch.tensor([ids], device=device), torch.tensor([targets], device=device)
                else:
                    x, y = prepared[i]
                start = 0
                if getattr(args, "skip_prompt_logits", False):
                    start = next((j for j, label in enumerate(targets) if label != -100), None)
                    if start is None:
                        raise ValueError("Preference example has no supervised targets")
                if reference is not None:
                    with torch.no_grad():
                        baseline.append(score(reference, x, y, start))
                scores.append(score(model, x, y, start))
            lengths = None
            if args.preference != "dpo":
                lengths = scores[0].new_tensor([sum(t != -100 for t in labels) for _, labels in example])
            return preference_loss(args.preference, torch.stack(scores),
                                   torch.stack(baseline) if baseline else None,
                                   args.beta, lengths, args.simpo_margin)

        ids, targets = example[0]
        if prepared is None:
            x, y = torch.tensor([ids], device=device), torch.tensor([targets], device=device)
        else:
            x, y = prepared[0]
        if reference is not None:
            positions = None
            if getattr(args, "kd_active_only", False):
                # The stage loader preserves the host labels. Avoid CUDA nonzero
                # and its data-dependent synchronization in the projection path.
                active = [i for i, token in enumerate(targets) if token != -100]
                if not active:
                    raise ValueError("KD example has no supervised targets")
                positions = torch.tensor(active, dtype=torch.long, device=x.device)
                y = y.flatten().index_select(0, positions)
            if isinstance(reference, ByteTeacher):
                return reference.loss(model, x, positions, example.info, args), None
            teacher_logits = None
            if args.soft_weight:
                with torch.no_grad():
                    if getattr(args, "self_distill", None):
                        prefix = example.info["teacher_prefix"]
                        reply = ids[example.info["student_prefix_len"]:]
                        teacher_x = torch.tensor([prefix + reply], device=x.device)
                        teacher_pos = positions + (len(prefix) - example.info["student_prefix_len"])
                        teacher_logits = project_positions(reference, teacher_x, teacher_pos)
                    elif isinstance(reference, TeacherMixture):
                        task = getattr(example, "info", {}).get("teacher_task")
                        teacher_logits = reference(x, positions=positions, task=task)
                    else:
                        teacher_logits = project_positions(reference, x, positions)
            logits = project_positions(model, x, positions)
            return kd_loss(logits, teacher_logits, y, args, preselected=positions is not None), None
        # GPT's native supervised loss uses -1 for ignored targets.
        labels = y.masked_fill(y == -100, -1)
        if mode == "distill" and getattr(args, "response_active_only", False):
            # pair_plan transfers this exact host label vector. Counting here
            # keeps CUDA nonzero and its synchronization out of the hot path.
            count = sum(t != -100 for t in targets)
            if not count:
                raise ValueError("Text teacher example has no supervised targets")
            if count < len(targets):
                return model(x, labels, sparse_lm_head_capacity=count,
                             sparse_lm_head_targets_verified=True), None
        return model(x, labels), None
    return objective
