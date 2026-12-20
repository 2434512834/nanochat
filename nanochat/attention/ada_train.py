"""Ada kernels for continuous BF16 full-sequence training."""
import torch
import triton
import triton.language as tl


@triton.jit
def _stable_topk(scores, result, width: tl.constexpr, count: tl.constexpr,
                 tile: tl.constexpr, top: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, tile)
    val = tl.load(scores + row * width + col, col < width, other=-float("inf"))
    raw = tl.where(val == 0., 0., val).to(tl.int32, bitcast=True)
    ordered = tl.where(raw < 0, raw ^ 0x7fffffff, raw)
    ordered = tl.where(val != val, 0x7fffffff, ordered)
    key = (ordered.to(tl.int64) << 32) | (0x7fffffff - col).to(tl.int64)
    best = tl.topk(key, top)
    j = tl.arange(0, top)
    tl.store(result + row * count + j, 0x7fffffff - (best & 0x7fffffff), j < count)


def stable_topk(scores, budget):
    width = scores.size(-1)
    count = min(budget, width)
    result = torch.empty((*scores.shape[:-1], count), device=scores.device, dtype=torch.long)
    _stable_topk[(scores.numel() // width,)](
        scores.contiguous(), result, width, count,
        triton.next_power_of_2(width), triton.next_power_of_2(count))
    return result


@triton.jit
def _selected_bias_grad(Q, K, V, DY, Ids, Bias, DB,
                        T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    j = tl.arange(0, N)
    d = tl.arange(0, D)
    qi = (row * H + head) * D + d
    ids = tl.load(Ids + row * N + j).to(tl.int32)
    bias = tl.load(Bias + row * N + j)
    kv = (((row // T * T + ids) * H + head) * D)[:, None] + d[None, :]
    k = tl.load(K + kv).to(tl.float32)
    q = tl.load(Q + qi).to(tl.float32)
    logits = tl.sum(q[None, :] * k, 1) * D ** -.5 + bias
    prob = tl.exp(logits - tl.max(logits, 0))
    prob = prob / tl.sum(prob, 0)
    dy = tl.load(DY + qi).to(tl.float32)
    values = tl.load(V + kv).to(tl.float32)
    dp = tl.sum(values * dy[None, :], 1)
    tl.store(DB + (row * H + head) * N + j, prob * (dp - tl.sum(prob * dp, 0)))


class SelectedBiasGradient(torch.autograd.Function):
    """Pass SDPA's gradient through and compute the sparse indexer's bias gradient."""
    @staticmethod
    def forward(ctx, y, q, k, v, ids, bias):
        ctx.save_for_backward(q, k, v, ids, bias)
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, ids, bias = ctx.saved_tensors
        b, t, heads, dim = q.shape
        db = q.new_empty((b, t, heads, ids.size(-1)))
        _selected_bias_grad[(b*t, heads)](
            q, k, v, dy.contiguous(), ids, bias, db, t, heads, dim, ids.size(-1))
        return dy, None, None, None, None, db.sum(2)
