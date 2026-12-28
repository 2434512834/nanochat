"""Optimizer and update mechanics; loss and sampling remain experiment-specific."""

import torch

from nanochat.training_routes.mixed_optimizer import mixed_optimizer


def optimizer(model, lr, *, steps=None, eta_min=None):
    opt = mixed_optimizer(model, lr=lr)
    if steps is None:
        return opt, None
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)


def update(model, opt, loss, *, scheduler=None, clip=1.0):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    opt.step()
    if scheduler is not None:
        scheduler.step()
