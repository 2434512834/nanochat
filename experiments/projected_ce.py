"""Experimental chunked linear + softcap CE with early gradient computation.

The scalar path materializes only a tile of logits. Arbitrary upstream vectors
use the existing recompute path. No training dispatch is changed.
"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from nanochat.training_routes.chunked_loss import projected_loss


def baseline(x, w, labels, chunk, reduction):
    from nanochat.training_routes.softcap_ce import softcap_ce

    def project(h):
        return F.linear(h, w)

    def loss(h, y, mode):
        return softcap_ce(project(h), y, mode)

    return projected_loss(project, x, labels, chunk, reduction, loss_fn=loss)


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, y, weights, chunk):
        from nanochat.training_routes.softcap_ce import softcap_ce
        # Compute dX/dW while each tile is resident. Only scalar losses allow
        # factoring an unknown upstream scalar out of these derivatives.
        dx = torch.empty_like(x)
        dw = torch.zeros_like(w, dtype=torch.float32)
        total = torch.zeros((), device=x.device)
        for a, b, c, d in zip(x.split(chunk), y.split(chunk), weights.split(chunk), dx.split(chunk), strict=True):
            with torch.enable_grad():
                logits = F.linear(a.detach(), w.detach()).requires_grad_()
                loss = (softcap_ce(logits, b, "none")*c).sum()
                grad, = torch.autograd.grad(loss, logits)
            total.add_(loss.detach())
            torch.mm(grad, w, out=d)
            dw.add_(grad.T @ a)
        ctx.save_for_backward(dx, dw.to(w.dtype))
        return total

    @staticmethod
    def backward(ctx, scale):
        dx, dw = ctx.saved_tensors
        return dx*scale, dw*scale, None, None, None


def linear_ce(x, w, labels, chunk, reduction, weights=None):
    if reduction not in ("sum", "none", "mean") or chunk <= 0:
        raise ValueError("invalid CE options")
    y = labels.flatten()
    coeff = torch.ones_like(y, dtype=torch.float32) if weights is None else weights.flatten().float()
    if coeff.shape != y.shape or coeff.requires_grad or x.shape[:-1] != labels.shape:
        raise ValueError("need one fixed weight per target")
    if reduction == "none":
        return baseline(x, w, labels, chunk, reduction)*coeff
    result = _LinearCE.apply(x.flatten(0, 1), w, y, coeff, chunk)
    if reduction == "sum":
        return result
    denom = coeff.masked_fill(y == -1, 0).sum()
    return result / torch.where(denom > 0, denom, 1.)


def trial(arm):
    torch.manual_seed(42)
    x = torch.randn(2, 512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(13056, 256, device="cuda", dtype=x.dtype)/16).requires_grad_()
    y = torch.randint(0, len(w), x.shape[:-1], device="cuda")
    y[:, ::3] = -1
    method = dict(existing=baseline, candidate=linear_ce)[arm]
    events = []
    for i in range(200):
        if i == 100:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        x.grad = w.grad = None
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        loss = method(x, w, y, 256, "mean")
        loss.backward()
        b.record()
        if i >= 100:
            events.append((a, b))
    torch.cuda.synchronize()
    duration = time.perf_counter()-start
    print(json.dumps(dict(arm=arm, step_ms=duration*10, allocated=torch.cuda.max_memory_allocated(),
                          reserved=torch.cuda.max_memory_reserved(), input_s=100*y.numel()/duration,
                          supervised_s=100*int((y >= 0).sum())/duration, ce=loss.item(),
                          compute_ms=sum(a.elapsed_time(b) for a, b in events)/100), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("existing", "candidate"))
    trial(p.parse_args().arm)
