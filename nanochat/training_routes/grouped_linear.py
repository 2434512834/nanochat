"""Single-GPU grouped linear for sorted tokens. Keep individual expert parameters."""
import torch
import triton
import triton.language as tl


@triton.jit
def _linear(X, W, Y, Ends, E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            DX: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Each expert gets ceil(count/BM) tiles. The grid includes at most E-1 spare tiles.
    tile = tl.program_id(0) // (N // BN)
    col = tl.program_id(0) % (N // BN) * BN + tl.arange(0, BN)
    start = 0
    base = 0
    stop = 0
    weight = W[0]
    prev = 0
    for i in tl.static_range(E):
        end = tl.load(Ends + i).to(tl.int32)
        active = tile >= base
        start = tl.where(active, prev + (tile - base) * BM, start)
        stop = tl.where(active, end, stop)
        weight = tl.where(active, W[i], weight)
        base += tl.cdiv(end - prev, BM)
        prev = end
    if tile >= base:
        return
    row = start + tl.arange(0, BM)
    acc = tl.full((BM, BN), 0., tl.float32)
    for j in range(K // BK):
        k = j * BK + tl.arange(0, BK)
        a = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < stop, 0.)
        if DX:
            b = tl.load(weight + k[:, None] * N + col[None, :])
        else:
            b = tl.load(weight + col[None, :] * K + k[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(Y + row[:, None] * N + col[None, :], acc, row[:, None] < stop)


@triton.jit
def _dw(X, DY, DW, Ends, E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        B: tl.constexpr, BK: tl.constexpr):
    e = tl.program_id(1)
    start = tl.load(Ends + e - 1, e > 0, 0).to(tl.int32)
    end = tl.load(Ends + e).to(tl.int32)
    out = DW[0]
    for i in tl.static_range(1, E):
        out = tl.where(e == i, DW[i], out)
    n = tl.program_id(0) // (K // B) * B + tl.arange(0, B)
    k = tl.program_id(0) % (K // B) * B + tl.arange(0, B)
    acc = tl.full((B, B), 0., tl.float32)
    for j in range(tl.cdiv(end - start, BK)):
        row = start + j * BK + tl.arange(0, BK)
        a = tl.load(DY + row[None, :] * N + n[:, None], row[None, :] < end, 0.)
        b = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < end, 0.)
        acc = tl.dot(a, b, acc)
    tl.store(out + n[:, None] * K + k[None, :], acc)


def _apply(x, weights, ends, transpose, tile=None):
    n = weights[0].shape[int(transpose)]
    y = x.new_empty((len(x), n))
    bm, bn = tile or (64, 64)
    if n % bn:
        raise ValueError("Incompatible grouped linear output tile")
    grid = ((triton.cdiv(len(x), bm) + len(weights) - 1) * (n // bn),)
    options = {} if (bm, bn) == (64, 64) else dict(num_warps=8 if bm * bn == 16384 else 4, num_stages=2)
    _linear[grid](x, weights, y, ends, len(weights), n, x.size(1), transpose, bm, bn, 32, **options)
    return y


class GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ends, tile, *weights):
        ctx.tile = tile
        ctx.save_for_backward(x, ends, *weights)
        return _apply(x, weights, ends, False, tile)

    @staticmethod
    def backward(ctx, dy):
        x, ends, *weights = ctx.saved_tensors
        dy = dy.contiguous()
        dx = _apply(dy, tuple(weights), ends, True, ctx.tile)
        dw = tuple(torch.empty_like(w) for w in weights)
        n, k = weights[0].shape
        _dw[(n // 64 * (k // 64), len(weights))](x, dy, dw, ends, len(weights), n, k, 64, 32)
        return dx, None, None, *dw


def grouped_dispatch(experts, tokens, counts, fused=False, tile=None):
    ends = counts.cumsum(0)

    def project(x, name):
        weights = [getattr(expert, name).weight.to(x.dtype) for expert in experts]
        return GroupedLinear.apply(x, ends, tile, *weights)

    with torch.cuda.device(tokens.device):
        value = project(tokens, "c_fc")
        if experts[0].c_gate is None:
            if fused and experts[0].activation == "relu2":
                from .moe_fusion import ReLU2
                hidden = ReLU2.apply(value)
            else:
                hidden = experts[0].activate(value)
        else:
            hidden = experts[0].gated_product(project(tokens, "c_gate"), value)
        return project(hidden, "c_proj")
