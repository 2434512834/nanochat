"""Indexed sparse readout. Each program owns one query and a set of Q heads.

Like sparse_cuda._mqa and indexed_train._indexed, gather directly in registers
and scatter repeated KV gradients in FP32. Unlike those kernels, keep a running
softmax across tiles, allow cached prefixes with a batch stride, and optionally
consume four-token block starts followed by three individual causal tail slots.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _product(x, y):
    # Avoid a mostly empty 16-row matrix multiply for MHA and small GQA.
    if x.shape[1] == 1:
        return x.to(tl.float32) * y.to(tl.float32)
    elif x.shape[1] == 2:
        # Prevent Triton's sum-of-products pass from emitting an invalid
        # tensor-core dot instruction with a two-element reduction.
        a, b = tl.split(x)
        c, d = tl.split(tl.trans(y).to(tl.float32))
        return a[:, None] * c[None, :] + b[:, None] * d[None, :]
    elif x.shape[0] <= 2:
        return tl.sum(x.to(tl.float32)[:, :, None] * y.to(tl.float32)[None, :, :], 1)
    else:
        return tl.dot(x.to(y.dtype), y, input_precision="ieee")


@triton.jit(do_not_specialize=["S", "T", "N"])
def _qsa_indexed(Q, K, V, Ids, Bias, Y, Saved, Stats, DY, DQ, DK, DV, DB,
                 T, S, N, stride_k, stride_v,
                 HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                 PROGRAMS_PER_KV: tl.constexpr, ROUTES: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                 BLOCK: tl.constexpr, BACK: tl.constexpr):
    row, program = tl.program_id(0), tl.program_id(1)
    kv = program // PROGRAMS_PER_KV
    batch = (row // T).to(tl.int64)
    h = tl.arange(0, BM)
    d = tl.arange(0, BD)
    head = (row * HK * PROGRAMS_PER_KV + program) * G + h
    qptr = head[:, None] * D + d[None, :]
    qmask = (h[:, None] < G) & (d[None, :] < D)
    q = tl.load(Q + qptr, qmask, 0.)
    if BACK:
        dy = tl.load(DY + qptr, qmask, 0.)
        out = tl.load(Saved + qptr, qmask, 0.)
        delta = tl.sum(dy.to(tl.float32) * out, 1)
        peak = tl.load(Stats + 2 * head, h < G, 0.)
        inv = tl.load(Stats + 2 * head + 1, h < G, 0.)
    else:
        peak = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.full((BM,), 0., tl.float32)
        visible = 0
    acc = tl.full((BM, BD), 0., tl.float32)
    count = (N - 3) * 4 + 3 if BLOCK else N
    for start in range(0, count, BN):
        j = start + tl.arange(0, BN)
        if BLOCK:
            grouped = j < count - 3
            slot = tl.where(grouped, j // 4, j - count + N)
            offset = tl.where(grouped, j % 4, 0)
        else:
            slot = j
            offset = 0
        loc = (row * ROUTES + (program if ROUTES > 1 else 0)) * N + slot
        idx = tl.load(Ids + loc, j < count, 0) + offset
        bias = tl.load(Bias + loc, j < count, -float("inf")).to(tl.float32)
        # A masked slot can address an unwritten or poisoned KV page.
        live = (bias != -float("inf")) & (idx >= 0) & (idx < S)
        ptr = ((idx.to(tl.int32) * HK + kv) * D)[:, None] + d[None, :]
        kmask = live[:, None] & (d[None, :] < D)
        k = tl.load(K + batch * stride_k + ptr, kmask, 0.)
        v = tl.load(V + batch * stride_v + ptr, kmask, 0.)
        logits = _product(q, tl.trans(k)) * (D ** -0.5)
        logits += tl.where(live, bias, -float("inf"))[None, :]
        if BACK:
            p = tl.exp(logits - peak[:, None]) * tl.abs(inv)[:, None]
            dp = _product(dy, tl.trans(v))
            ds = tl.where(inv[:, None] < 0., 0., p * (dp - delta[:, None]))
            if DB is not None:
                # A shared route also accumulates contributions across programs.
                tl.atomic_add(DB + loc, tl.sum(ds, 0), live, sem="relaxed")
            ds *= D ** -0.5
            acc += _product(ds, k)
            dk = _product(tl.trans(ds), q)
            dv = _product(tl.trans(p), dy)
            dst = batch * S * HK * D + ptr
            tl.atomic_add(DK + dst, dk, kmask, sem="relaxed")
            tl.atomic_add(DV + dst, dv, kmask, sem="relaxed")
        else:
            if Stats is not None:
                visible += tl.sum(live.to(tl.int32), 0)
            new_peak = tl.maximum(peak, tl.max(logits, 1))
            # Leave the running peak at -inf until a visible tile arrives.
            origin = tl.where(new_peak == -float("inf"), 0., new_peak)
            alpha = tl.exp(peak - origin)
            p = tl.exp(logits - origin[:, None])
            denom = denom * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + _product(p, v)
            peak = new_peak
    if BACK:
        tl.store(DQ + qptr, acc, qmask)
    else:
        inv = 1. / tl.where(denom == 0., 1., denom)
        out = acc * inv[:, None]
        tl.store(Y + qptr, out, qmask)
        if Stats is not None:
            tl.store(Stats + 2 * head, tl.where(denom == 0., 0., peak), h < G)
            # A one-token softmax has exactly zero score gradient. Mark it
            # with a negative reciprocal so dp and delta roundoff cannot
            # create a spurious update on a document's first token.
            tl.store(Stats + 2 * head + 1, tl.where(visible == 1, -inv, inv), h < G)
            if Saved is not None:
                tl.store(Saved + qptr, out, qmask)


class _QSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, bias, block, save):
        b, t, h, d = q.shape
        hk = k.size(2)
        routes = ids.size(2) if ids.ndim == 4 else 1
        programs = max(hk, routes)
        group = h // programs
        args = (t, k.size(1), ids.size(-1), k.stride(0), v.stride(0), hk, group, d,
                programs // hk, routes,
                group if group <= 2 else 16, 32 if d <= 128 else 16,
                max(16, triton.next_power_of_2(d)), block)
        y = torch.empty_like(q)
        stats = q.new_empty((b, t, h, 2), dtype=torch.float32) if save else None
        saved = torch.empty_like(q, dtype=torch.float32) if save and q.dtype != torch.float32 else None
        with torch.cuda.device(q.device):
            _qsa_indexed[(b*t, programs)](q, k, v, ids, bias, y, saved, stats,
                                    None, None, None, None, None, *args, False)
        if save:
            ctx.args = args
            ctx.grid = b*t, programs
            ctx.save_for_backward(q, k, v, ids, bias, y if saved is None else saved, stats)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        if torch.are_deterministic_algorithms_enabled():
            raise ValueError("Triton QSA backward uses non-deterministic FP32 atomics")
        q, k, v, ids, bias, saved, stats = ctx.saved_tensors
        dq = torch.empty_like(q)
        dk = k.new_zeros(k.shape, dtype=torch.float32)
        dv = v.new_zeros(v.shape, dtype=torch.float32)
        db = torch.zeros_like(bias, dtype=torch.float32) if ctx.needs_input_grad[4] else None
        with torch.cuda.device(q.device):
            _qsa_indexed[ctx.grid](
                q, k, v, ids, bias, None, saved, stats, dy.contiguous(), dq, dk, dv, db, *ctx.args, True)
        return (dq, dk.to(k.dtype), dv.to(v.dtype), None,
                db.to(bias.dtype) if db is not None else None, None, None)


def _kv_layout(x):
    # Preserve the physical capacity of cache[:, :end] without copying the prefix.
    return x if x[0].is_contiguous() else x.contiguous()


def triton_attention(q, k, v, ids, bias, *, block=False):
    """Attend to compact slots shared globally, per KV group, or per query head."""
    if (not q.is_cuda or torch.version.hip is not None or torch.cuda.get_device_capability(q.device)[0] < 8
            or any(x.device != q.device for x in (k, v, ids, bias))):
        raise ValueError("Triton QSA requires NVIDIA SM80+ CUDA tensors on one device")
    if (q.dtype not in (torch.float32, torch.bfloat16)
            or k.dtype != q.dtype or v.dtype != q.dtype or bias.dtype not in (q.dtype, torch.float32)
            or ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Triton QSA requires matching FP32/BF16 QKV, float bias and integer IDs")
    if (q.ndim != 4 or k.ndim != 4 or ids.ndim not in (3, 4) or v.shape != k.shape
            or ids.shape != bias.shape or ids.shape[:2] != q.shape[:2]
            or (ids.ndim == 4 and ids.size(2) not in (1, k.size(2), q.size(2)))
            or k.size(0) != q.size(0) or k.size(3) != q.size(3)
            or any(not 0 < x.numel() < 2**31 for x in (q, k, ids))
            or q.size(3) > 256 or q.size(2) % k.size(2) or q.size(2) > 16 * k.size(2)
            or (block and (ids.ndim != 3 or ids.size(-1) < 3))):
        raise ValueError("Unsupported Triton QSA shape (D <= 256, 1..16 queries per KV head)")
    save = torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, bias))
    if save and torch.are_deterministic_algorithms_enabled():
        raise ValueError("Triton QSA backward uses non-deterministic FP32 atomics")
    return _QSA.apply(q.contiguous(), _kv_layout(k), _kv_layout(v), ids.contiguous(),
                      bias.contiguous(), block, save)
