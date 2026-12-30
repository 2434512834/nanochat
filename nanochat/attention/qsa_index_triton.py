"""Optional fused score reduction and stable Top-K for QSA, after the FP32 GEMM."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score_topk(Dots, First, Starts, Tail, Values, Ids, Scale, DotStride,
                FirstBatch, FirstStride, StartBatch, StartStride, TailBatch, TailStride, T, S, Limit,
                H: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    batch = row // T
    index = row % T
    cols = tl.arange(0, N)
    begin = tl.load(Starts + batch * StartBatch + index * StartStride)
    end = tl.load(Tail + batch * TailBatch + index * TailStride)
    pos = tl.load(First + batch * FirstBatch + cols * FirstStride, cols < S, other=0)
    live = (cols < S) & (pos >= begin) & (pos < end)
    terms = ()
    for head in tl.static_range(H):
        dot = tl.load(Dots + (row * H + head) * DotStride + cols, live, other=0.)
        terms += (tl.maximum(dot, 0., propagate_nan=tl.PropagateNan.ALL),)
    total = terms[0]
    for head in tl.static_range(1, H):
        total += terms[head]
    # Only a single-key GEMM reduces the contiguous head dimension.
    if H == 3:
        total = tl.where(DotStride == 1, (terms[0] + terms[2]) + terms[1], total)
    elif H == 4:
        total = tl.where(DotStride == 1, (terms[0] + terms[1]) + (terms[2] + terms[3]), total)
    score = total * Scale
    # As in sparse_cuda._select, use the column number as a secondary key.
    # QSA scores are nonnegative FP32 so *all* mantissa bits must survive.
    # Code zero is reserved for -inf. Real zero ranks above masked entries.
    # A visible NaN must never become a valid zero-scored group. Use the
    # same NaN-first order as descending PyTorch argsort, even for -NaN.
    bits = tl.where(score != score, 0x7fc00000, score.to(tl.int32, bitcast=True)).to(tl.int64)
    code = tl.where(live, bits + 1, 0)
    packed = (code << 16) | (65535 - cols).to(tl.int64)
    best = tl.topk(packed, K)
    chosen = 65535 - (best & 65535)
    high = (best >> 16).to(tl.int32)
    value = tl.where(high == 0, -float("inf"), (high - 1).to(tl.float32, bitcast=True))
    rank = tl.arange(0, K)
    tl.store(Values + row * Limit + rank, value, rank < Limit)
    tl.store(Ids + row * Limit + rank, chosen, rank < Limit)


def score_topk(dots, first, starts, tail, scale, budget):
    if dots.ndim != 4:
        raise ValueError("Triton QSA index requires a [batch, query, heads, groups] score tensor")
    b, t, heads, count = dots.shape
    if not 1 <= count <= 4096:
        raise ValueError("Triton QSA index requires 1..4096 groups per tile. Use streaming Top-K.")
    if (not dots.is_cuda or torch.version.hip is not None or torch.cuda.get_device_capability(dots.device)[0] < 8
            or dots.dtype != torch.float32 or not 1 <= heads <= 4 or not b or not t
            or type(budget) is not int or budget <= 0
            or b * t * heads * dots.stride(2) >= 2**31 or dots.stride(3) != 1
            or dots.stride(1) != heads * dots.stride(2) or dots.stride(0) != t * dots.stride(1)):
        raise ValueError("Triton QSA index requires CUDA FP32 dots, 1..4 heads and 32-bit offsets")
    for bound, width in ((first, count), (starts, t), (tail, t)):
        if (bound.device != dots.device or bound.dtype not in (torch.int32, torch.int64)
                or bound.ndim != 2 or bound.size(0) not in (1, b) or bound.size(1) not in (1, width)):
            raise ValueError("Triton QSA bounds must be integer tensors broadcastable on the index device")
    limit = min(count, budget)
    values = dots.new_empty((b, t, limit))
    ids = torch.empty_like(values, dtype=torch.long)
    with torch.cuda.device(dots.device):
        _score_topk[(b*t,)](
            dots, first, starts, tail, values, ids, scale, dots.stride(2),
            *first.expand(b, count).stride(), *starts.expand(b, t).stride(), *tail.expand(b, t).stride(),
            # Triton 3.5.1's topk(k=1) loses the vector dimension.
            t, count, limit, heads, max(2, triton.next_power_of_2(count)), max(2, triton.next_power_of_2(limit)),
        )
    return values, ids
