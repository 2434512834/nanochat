import torch

from nanochat.stage_objectives import completion_logps
from .distillation import kd_loss
from .preference import preference_loss


def make_objective(mode, model, reference, args, device):
    def objective(example, prepared=None):
        if mode == "dpo":
            scores, baseline = [], []
            for i, (ids, targets) in enumerate(example):
                if prepared is None:
                    x, y = torch.tensor([ids], device=device), torch.tensor([targets], device=device)
                else:
                    x, y = prepared[i]
                if reference is not None:
                    with torch.no_grad():
                        baseline.append(completion_logps(reference(x), y).squeeze(0))
                scores.append(completion_logps(model(x), y).squeeze(0))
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
            with torch.no_grad():
                teacher_logits = reference(x)
            return kd_loss(model(x), teacher_logits, y, args), None
        # GPT's native supervised loss uses -1 for ignored targets.
        return model(x, y.masked_fill(y == -100, -1)), None
    return objective
