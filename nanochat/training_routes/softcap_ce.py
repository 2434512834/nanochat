"""Fused 15*tanh(logits/15) and supervised CE with a tiled large-vocabulary path."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _loss(X, T, Loss, Grad, V: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(T + row)
    c = tl.arange(0, B)
    i = row * V + c
    x = tl.load(X + i, c < V, 0.).to(tl.float32)
    a = libdevice.tanh(x / 15.)
    z = tl.where(c < V, 15. * a, -float("inf"))
    m = tl.max(z, 0)
    e = tl.exp(z - m)
    s = tl.sum(e, 0)
    chosen = tl.sum(tl.where(c == target, z, 0.), 0)
    tl.store(Loss + row, tl.where(target == -1, 0., (m - chosen) + tl.log(s)))
    grad = (e / s - (c == target).to(tl.float32)) * (1. - a * a)
    tl.store(Grad + i, tl.where(target == -1, 0., grad), c < V)


@triton.jit
def _large_loss(X, T, Loss, Grad, V: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(T + row)
    base = row * V
    m = -float("inf")
    s = 0.
    for j in range(tl.cdiv(V, B)):
        c = j * B + tl.arange(0, B)
        x = tl.load(X + base + c, c < V, 0.).to(tl.float32)
        z = tl.where(c < V, 15. * libdevice.tanh(x / 15.), -float("inf"))
        new_m = tl.maximum(m, tl.max(z, 0))
        s = s * tl.exp(m - new_m) + tl.sum(tl.exp(z - new_m), 0)
        m = new_m
    chosen = tl.load(X + base + target, (target >= 0) & (target < V), 0.).to(tl.float32)
    loss = (m - 15. * libdevice.tanh(chosen / 15.)) + tl.log(s)
    tl.store(Loss + row, tl.where(target == -1, 0., loss))
    for j in range(tl.cdiv(V, B)):
        c = j * B + tl.arange(0, B)
        x = tl.load(X + base + c, c < V, 0.).to(tl.float32)
        a = libdevice.tanh(x / 15.)
        grad = (tl.exp(15. * a - m) / s - (c == target).to(tl.float32)) * (1. - a * a)
        tl.store(Grad + base + c, tl.where(target == -1, 0., grad), c < V)


@triton.jit
def _scale_cast(Grad, Scale, Out, Stride, V: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    i = row * V + c
    scale = tl.load(Scale + row * Stride)
    grad = tl.load(Grad + i, c < V, 0.)
    tl.store(Out + i, grad * scale, c < V)


class _SoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        n, v = logits.shape
        loss = logits.new_empty(n, dtype=torch.float32)
        grad = torch.empty_like(logits, dtype=torch.float32)
        with torch.cuda.device(logits.device):
            if v > 16384:
                _large_loss[(n,)](logits, targets, loss, grad, v, 4096, num_warps=4)
            else:
                _loss[(n,)](logits, targets, loss, grad, v, triton.next_power_of_2(v), num_warps=8)
        ctx.save_for_backward(grad)
        ctx.dtype = logits.dtype
        return loss

    @staticmethod
    def backward(ctx, upstream):
        grad, = ctx.saved_tensors
        dx = torch.empty_like(grad, dtype=ctx.dtype)
        n, v = grad.shape
        with torch.cuda.device(grad.device):
            _scale_cast[(n, triton.cdiv(v, 1024))](grad, upstream, dx, upstream.stride(0), v, 1024)
        return dx, None


def softcap_ce(logits, targets, reduction):
    targets = targets.reshape(-1).contiguous()
    v = logits.size(-1)
    torch._assert_async(((targets >= -1) & (targets < v)).all(), "invalid CE target")
    losses = _SoftcapCE.apply(logits.reshape(-1, v).contiguous(), targets)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / (targets != -1).sum().clamp_min(1)
