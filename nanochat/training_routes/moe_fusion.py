"""Inverse routing for sorted single-device MoE. One program per original token."""
import torch
import triton
import triton.language as tl


@triton.jit
def _combine(X, Inv, W, Y, DY, DX, DW, D: tl.constexpr, K: tl.constexpr,
             B: tl.constexpr, BACKWARD: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, B)
    if BACKWARD:
        dy = tl.load(DY + t * D + c, c < D, 0.)
    else:
        y = tl.full((B,), 0., tl.float32)
    for j in tl.static_range(K):
        i = t * K + j
        row = tl.load(Inv + i).to(tl.int32)
        x = tl.load(X + row * D + c, c < D, 0.)
        w = tl.load(W + i).to(x.dtype)
        if BACKWARD:
            tl.store(DX + row * D + c, dy * w, c < D)
            if x.dtype == tl.float16:
                # Match the FP32 routing gradient in weight_expert_output.
                dw = tl.sum(dy.to(tl.float32) * x.to(tl.float32), 0)
            else:
                dw = tl.sum((dy * x).to(tl.float32), 0).to(x.dtype)
            tl.store(DW + i, dw)
        else:
            y += (x * w).to(tl.float32)
    if not BACKWARD:
        tl.store(Y + t * D + c, y, c < D)


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, weights):
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device=x.device))
        ctx.save_for_backward(x, inv, weights)
        d = x.size(1)
        y = x.new_empty(len(weights), d)
        with torch.cuda.device(x.device):
            _combine[(len(weights),)](x, inv, weights, y, None, None, None, d, weights.size(1),
                                      triton.next_power_of_2(d), False)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, inv, weights = ctx.saved_tensors
        dx, dw = torch.empty_like(x), torch.empty_like(weights)
        d = x.size(1)
        with torch.cuda.device(x.device):
            _combine[(len(weights),)](x, inv, weights, None, dy.contiguous(), dx, dw, d,
                                      weights.size(1), triton.next_power_of_2(d), True)
        return dx, None, dw


@triton.jit
def _relu2(X, DY, Out, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i).to(tl.float32)
    r = tl.maximum(x, 0.)
    if DY is None:
        out = r * r
    else:
        out = 2. * r * tl.load(DY + i).to(tl.float32)
    tl.store(Out + i, out)


class ReLU2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # Grouped linear returns contiguous rows with widths divisible by 64.
        ctx.save_for_backward(x)
        y = torch.empty_like(x)
        block = min(1024, x.numel() & -x.numel())
        _relu2[(x.numel() // block,)](x, None, y, block)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        block = min(1024, x.numel() & -x.numel())
        with torch.cuda.device(x.device):
            _relu2[(x.numel() // block,)](x, dy.contiguous(), dx, block)
        return dx
