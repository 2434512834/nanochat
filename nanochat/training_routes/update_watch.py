"""Bounded, read-only diagnostics for parameter writes at small learning rates."""

import warnings

import torch


def watch_updates(optimizer):
    """Monitor real writes without serializing probes or changing checkpoint state.

    Read only a bounded sample from each active group. A missing change in
    that sample is a diagnostic, never a reason to mutate or skip a step.
    """
    pending = []
    step = 0
    previous = set()

    @torch.no_grad()
    def before(opt, args, kwargs):
        nonlocal step
        pending.clear()
        step += 1
        for index, group in enumerate(opt.param_groups):
            lr = group["lr"]
            params = group["params"]
            if not lr or not params:
                continue
            # Probe the first update and periodically, also on entering the
            # low-resolution range even if this occurs late in warmdown.
            small = lr <= torch.finfo(params[0].dtype).eps
            if step != 1 and step % 128 and (not small or index in previous):
                if not small:
                    previous.discard(index)
                continue
            if small:
                previous.add(index)
            else:
                previous.discard(index)
            samples = []
            width = max(1, 4096 // len(params))
            for p in params:
                if p.grad is None or not p.numel() or not p.is_contiguous() or not p.grad.is_contiguous():
                    continue
                stride = max(1, (p.numel() + width - 1) // width)
                samples.append((p.view(-1)[::stride], p.grad.view(-1)[::stride]))
            if samples:
                values, grads = zip(*samples)
                pending.append((index, lr, values, torch.cat(values), torch.cat(grads).ne(0).any()))

    @torch.no_grad()
    def after(opt, args, kwargs):
        if not pending:
            return
        # No rank-local failure or new collective. A local gradient can cancel
        # during reduction. A sparse or rounded update can miss the sample.
        stalled = torch.stack([active & (torch.cat(values) == original).all()
                               for _, _, values, original, active in pending]).tolist()
        for (index, lr, _, _, _), flag in zip(pending, stalled, strict=True):
            if flag:
                warnings.warn(f"Optimizer group {index} has nonzero sampled gradients but no sampled "
                              f"parameter change (lr={lr:.6g}). Check rounding, FP32 master weights "
                              "and gradient cancellation.", RuntimeWarning, stacklevel=3)
        pending.clear()

    optimizer.register_step_pre_hook(before)
    optimizer.register_step_post_hook(after)
