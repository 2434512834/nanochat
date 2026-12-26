"""Fused 15*tanh(logits/15) and supervised CE with a tiled large-vocabulary path."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _loss(X, T, Loss, Grad, V: tl.constexpr, P: tl.constexpr, B: tl.constexpr, RECOMPUTE: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(T + row)
    c = tl.arange(0, B)
    i = row * V + c
    x = tl.load(X + row * P + c, c < V, 0.).to(tl.float32)
    a = libdevice.tanh(x / 15.)
    z = tl.where(c < V, 15. * a, -float("inf"))
    # The soft cap bounds every logit difference by 30. Even 2**31
    # exponentials fit in FP32, so shift by the target and keep its unit
    # mass separate. This preserves a small positive loss and its gradient.
    chosen = tl.sum(tl.where(c == target, z, 0.), 0)
    e = tl.exp(z - chosen)
    rest = tl.sum(tl.where(c == target, 0., e), 0)
    tl.store(Loss + row, tl.where(target == -1, 0., libdevice.log1p(rest)))
    if RECOMPUTE:
        # Save the row's two FP32 statistics instead of a full FP32 gradient.
        tl.store(Grad + 2 * row, chosen)
        tl.store(Grad + 2 * row + 1, rest)
    else:
        grad = (tl.where(c == target, -rest, e) / (1. + rest)) * (1. - a * a)
        tl.store(Grad + i, tl.where(target == -1, 0., grad), c < V)


@triton.jit
def _recompute(X, T, Stats, Scale, Out, Stride, V: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, B)
    i = row * P + c
    target = tl.load(T + row)
    chosen = tl.load(Stats + 2 * row)
    rest = tl.load(Stats + 2 * row + 1)
    scale = tl.load(Scale + row * Stride)
    x = tl.load(X + i, c < V, 0.).to(tl.float32)
    a = libdevice.tanh(x / 15.)
    # Match the forward row layout, including the partially masked final tile,
    # so the compiler contracts the same multiply-subtract operations.
    z = tl.where(c < V, 15. * a, -float("inf"))
    e = tl.exp(z - chosen)
    grad = (tl.where(c == target, -rest, e) / (1. + rest)) * (1. - a * a)
    grad = tl.where(target == -1, 0., grad)
    tl.store(Out + i, tl.where(c < V, grad * scale, 0.), c < P)


@triton.jit
def _large_loss(X, T, Loss, Grad, V: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(T + row)
    base = row * P
    x_target = tl.load(X + base + target, (target >= 0) & (target < V), 0.).to(tl.float32)
    chosen = 15. * libdevice.tanh(x_target / 15.)
    rest = 0.
    for j in range(tl.cdiv(V, B)):
        c = j * B + tl.arange(0, B)
        x = tl.load(X + base + c, c < V, 0.).to(tl.float32)
        z = tl.where(c < V, 15. * libdevice.tanh(x / 15.), -float("inf"))
        rest += tl.sum(tl.where(c == target, 0., tl.exp(z - chosen)), 0)
    tl.store(Loss + row, tl.where(target == -1, 0., libdevice.log1p(rest)))
    for j in range(tl.cdiv(V, B)):
        c = j * B + tl.arange(0, B)
        x = tl.load(X + base + c, c < V, 0.).to(tl.float32)
        a = libdevice.tanh(x / 15.)
        e = tl.exp(15. * a - chosen)
        grad = (tl.where(c == target, -rest, e) / (1. + rest)) * (1. - a * a)
        tl.store(Grad + row * V + c, tl.where(target == -1, 0., grad), c < V)


@triton.jit
def _scale_cast(Grad, Scale, Out, Stride, V: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    i = row * V + c
    scale = tl.load(Scale + row * Stride)
    grad = tl.load(Grad + i, c < V, 0.)
    # Write the exact zero gradient of the excluded vocabulary columns.
    tl.store(Out + row * P + c, tl.where(c < V, grad * scale, 0.), c < P)


class _SoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, v):
        n, padded = logits.shape
        loss = logits.new_empty(n, dtype=torch.float32)
        # If padding fills the entire block, a masked forward and an unmasked
        # output can use different FP32 contraction patterns. Keep the saved
        # gradient for those layouts and for unaligned / multi-block rows.
        ctx.recompute = (
            logits.dtype == torch.bfloat16 and 8 <= v <= 16384
            and v % 8 == padded % 8 == 0
            and (v == padded or padded < triton.next_power_of_2(v))
        )
        grad = logits.new_empty((n, 2 if ctx.recompute else v), dtype=torch.float32)
        with torch.cuda.device(logits.device):
            if v > 16384:
                _large_loss[(n,)](logits, targets, loss, grad, v, padded, 4096, num_warps=4)
            else:
                _loss[(n,)](logits, targets, loss, grad, v, padded, triton.next_power_of_2(v),
                            ctx.recompute, num_warps=8)
        if ctx.recompute:
            ctx.save_for_backward(logits, targets, grad)
            ctx.v = v
        else:
            ctx.save_for_backward(grad)
        ctx.dtype = logits.dtype
        ctx.padded = padded
        return loss

    @staticmethod
    def backward(ctx, upstream):
        if ctx.recompute:
            logits, targets, stats = ctx.saved_tensors
            dx = torch.empty_like(logits)
            with torch.cuda.device(logits.device):
                _recompute[(logits.size(0),)](
                    logits, targets, stats, upstream, dx, upstream.stride(0),
                    ctx.v, ctx.padded, triton.next_power_of_2(ctx.v), num_warps=8,
                )
            return dx, None, None
        grad, = ctx.saved_tensors
        n, v = grad.shape
        dx = grad.new_empty((n, ctx.padded), dtype=ctx.dtype)
        with torch.cuda.device(grad.device):
            _scale_cast[(n, triton.cdiv(ctx.padded, 1024))](
                grad, upstream, dx, upstream.stride(0), v, ctx.padded, 1024,
            )
        return dx, None, None


def softcap_ce(logits, targets, reduction, *, vocab_size=None):
    """Use the full LM head stride without copying its unpadded prefix."""
    targets = targets.reshape(-1).contiguous()
    padded = logits.size(-1)
    v = padded if vocab_size is None else vocab_size
    if type(v) is not int or not 0 < v <= padded:
        raise ValueError("vocab_size must be within the LM head width")
    if logits.numel() != targets.numel() * padded:
        raise ValueError("Expected one target per logits row")
    # The Triton kernels use signed 32-bit row offsets. Preserve the previous
    # compact path when only padding would exceed the indexing limit.
    if logits.numel() >= 2**31:
        if targets.numel() * v >= 2**31:
            raise ValueError("Fused CE exceeds the 32-bit indexing limit")
        logits = logits[..., :v]
        padded = v
    torch._assert_async(((targets >= -1) & (targets < v)).all(), "invalid CE target")
    losses = _SoftcapCE.apply(logits.reshape(-1, padded).contiguous(), targets, v)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / (targets != -1).sum().clamp_min(1)
