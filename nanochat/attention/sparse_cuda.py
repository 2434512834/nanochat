"""Optional Triton kernels for full-sequence BF16 DSA training."""
import torch
import triton
import triton.language as tl


@triton.jit
def _select(Dot, W, Visible, Id, Score, S: tl.constexpr, K: tl.constexpr,
            N: tl.constexpr, BATCH_MASK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, N)
    off = (row if BATCH_MASK else row % S) * S
    valid = tl.load(Visible + off + col, col < S, other=0).to(tl.int1)
    total = tl.full((N,), 0., tl.float32)
    for h in tl.static_range(4):
        dot = tl.load(Dot + (row * 4 + h) * S + col, col < S, other=0.)
        weight = tl.load(W + row * 4 + h)
        term = (tl.maximum(dot.to(tl.float32), 0.) * weight.to(tl.float32)).to(tl.bfloat16)
        total += term.to(tl.float32)
    score = tl.where(valid, total.to(tl.bfloat16).to(tl.float32), -float("inf"))
    # BF16 leaves 16 spare bits in the FP32 representation. Use these
    # for an exact position tie break, including masked and zero scores.
    bits = tl.where(score == 0., 0., score).to(tl.int32, bitcast=True)
    bits = tl.where(score != score, 0x7fc00000, bits)
    ordered = tl.where(bits < 0, bits ^ 0x7fff0000, bits)
    packed = ordered | (65535 - col)
    best = tl.topk(packed, K)
    ids = 65535 - (best & 65535)
    upper = best & -65536
    value = tl.where(upper < 0, upper ^ 0x7fff0000, upper).to(tl.float32, bitcast=True)
    out = row * K + tl.arange(0, K)
    tl.store(Id + out, ids)
    tl.store(Score + out, value)


@triton.jit
def _selected_backward(Q, Keys, W, Dots, Id, Values, DS, DQ, DK, DW,
                       S: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                       SCALE: tl.constexpr, COMPACT: tl.constexpr = False):
    row = tl.program_id(0)
    j = tl.arange(0, K)
    d = tl.arange(0, D)
    idx = tl.load(Id + row * K + j).to(tl.int32)
    ds = tl.load(DS + row * K + j).to(tl.float32)
    score = tl.load(Values + row * K + j).to(tl.float32)
    active = (idx >= 0) & (idx < S) & (score > -float("inf")) & (score < float("inf"))
    ds = tl.where(active, ds, 0.)
    ptr = ((row // S) * S + idx[:, None]) * D + d[None, :]
    key = tl.load(Keys + ptr, active[:, None], 0.).to(tl.float32)
    dk = tl.full((K, D), 0., tl.float32)
    for h in tl.static_range(4):
        head = row * 4 + h
        loc = head * K + j if COMPACT else head * S + idx
        dot = tl.load(Dots + loc, active, 0.).to(tl.float32)
        q = tl.load(Q + head * D + d).to(tl.float32)
        w = tl.load(W + head).to(tl.float32)
        dw = (ds * tl.maximum(dot, 0.)).to(tl.bfloat16).to(tl.float32)
        tl.store(DW + head, tl.sum(dw, 0))
        dd = tl.where(dot > 0., ds * w, 0.).to(tl.bfloat16).to(tl.float32)
        dd = (dd * SCALE).to(tl.bfloat16).to(tl.float32)
        tl.store(DQ + head * D + d, tl.sum(key * dd[:, None], 0))
        dk += tl.where(active[:, None], dd[:, None] * q[None, :], 0.)
    tl.atomic_add(DK + ptr, dk, active[:, None], sem="relaxed")


class SelectDSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, keys, weights, visible, budget, compact=False):
        b, s, heads, d = q.shape
        scale = d ** -0.5
        dots = (torch.bmm(q.flatten(1, 2), keys.transpose(1, 2)) * scale).contiguous()
        ids = torch.empty((b, s, budget), device=q.device, dtype=torch.long)
        values = torch.empty_like(ids, dtype=torch.float32)
        _select[(b*s,)](dots, weights, visible.contiguous(), ids, values, s, budget,
                         triton.next_power_of_2(s), visible.numel() > s*s, num_warps=4)
        ctx.compact = compact
        if compact:
            dots = dots.view(b, s, heads, s).gather(-1, ids.unsqueeze(2).expand(-1, -1, heads, -1))
        ctx.save_for_backward(q, keys, weights, dots, ids, values)
        return ids, values

    @staticmethod
    def backward(ctx, _, grad):
        q, keys, weights, dots, ids, values = ctx.saved_tensors
        b, s, heads, d = q.shape
        dq = torch.empty_like(q)
        dk = torch.zeros_like(keys, dtype=torch.float32)
        dw = torch.empty_like(weights)
        _selected_backward[(b*s,)](q, keys, weights, dots, ids, values, grad.contiguous(),
                                    dq, dk, dw, s, ids.size(-1), d, d ** -0.5, COMPACT=ctx.compact, num_warps=4)
        return dq, dk.to(keys.dtype), dw, None, None, None


@triton.jit
def _mqa(Q, K, V, Id, Bias, Out, DY, DQ, DK, DV, DB,
         T: tl.constexpr, S: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
         COUNT: tl.constexpr, N: tl.constexpr, BACK: tl.constexpr):
    row = tl.program_id(0)
    h = tl.arange(0, 16)
    d = tl.arange(0, D)
    j = tl.arange(0, N)
    loc = row * COUNT + j
    ids = tl.load(Id + loc, j < COUNT, other=0).to(tl.int32)
    bias = tl.load(Bias + loc, j < COUNT, other=-float("inf")).to(tl.float32)
    qi = (row * H + h[:, None]) * D + d[None, :]
    ki = ((row // T) * S + ids[:, None]) * D + d[None, :]
    q = tl.load(Q + qi, h[:, None] < H, 0.)
    valid = ((j < COUNT) & (bias != -float("inf")))[:, None]
    k = tl.load(K + ki, valid, 0.)
    v = tl.load(V + ki, valid, 0.)
    logits = tl.dot(q, tl.trans(k)) * (D ** -0.5) + bias[None, :]
    max_logit = tl.max(logits, 1)[:, None]
    empty = tl.sum(valid.to(tl.int32), 0) == 0
    p = tl.exp(logits - tl.where(empty, 0., max_logit))
    p = p / tl.where(empty, 1., tl.sum(p, 1)[:, None])
    if not BACK:
        y = tl.dot(p.to(tl.bfloat16), v)
        tl.store(Out + qi, y, h[:, None] < H)
    else:
        dy = tl.load(DY + qi, h[:, None] < H, 0.)
        dp = tl.dot(dy, tl.trans(v))
        ds = p * (dp - tl.sum(dp * p, 1)[:, None])
        tl.store(DB + loc, tl.sum(ds, 0), j < COUNT)
        scaled = (ds * (D ** -0.5)).to(tl.bfloat16)
        dq = tl.dot(scaled, k)
        dk = tl.dot(tl.trans(scaled), q)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), dy)
        tl.store(DQ + qi, dq, h[:, None] < H)
        tl.atomic_add(DK + ki, dk, valid, sem="relaxed")
        tl.atomic_add(DV + ki, dv, valid, sem="relaxed")


class IndexedMQA(torch.autograd.Function):
    """Attend to selected single-head KV directly, without a B x T x K x D gather."""
    @staticmethod
    def forward(ctx, q, k, v, ids, bias):
        b, t, h, d = q.shape
        ctx.args = (t, k.size(1), h, d, ids.size(-1), triton.next_power_of_2(ids.size(-1)))
        ctx.save_for_backward(q, k, v, ids, bias)
        y = torch.empty_like(q)
        _mqa[(b*t,)](q, k, v, ids, bias, y, None, None, None, None, None, *ctx.args, False)
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, ids, bias = ctx.saved_tensors
        dq, db = torch.empty_like(q), torch.empty_like(bias)
        dk, dv = torch.zeros_like(k, dtype=torch.float32), torch.zeros_like(v, dtype=torch.float32)
        _mqa[(q.size(0)*q.size(1),)](q, k, v, ids, bias, None, dy.contiguous(), dq, dk, dv, db,
                                      *ctx.args, True)
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, db
