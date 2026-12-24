"""Fixed-window evaluation shared across all arms."""

import torch

from .dataset import batch


@torch.no_grad()
def evaluate(model, data, starts, cfg, device):
    model.eval()
    losses = []
    sizes = []
    for offsets in starts.split(cfg["batch"]):
        x, y = batch(data, offsets, cfg["context"], device)
        losses.append(model(x, y).float() * len(offsets))
        sizes.append(len(offsets))
    score = torch.stack(losses).sum().item() / sum(sizes)
    model.train()
    return score


def fixed_offsets(train, val, cfg):
    generator = torch.Generator().manual_seed(cfg["seed"] + 2)
    context = cfg["context"]
    training = torch.randint(len(train) - context, (cfg["batch"] * cfg["train_eval_batches"],),
                             generator=generator)
    validation = torch.arange(0, len(val) - context, context)
    return training, validation
