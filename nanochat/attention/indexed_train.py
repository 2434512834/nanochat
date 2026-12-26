"""Opt-in single-GPU BF16 DSA experiment, with no change to inference dispatch."""
from functools import partial

import torch
import triton
import triton.language as tl

from .selection import stable_indices
from .sparse_cuda import _select, _selected_backward


class TiledSelect(torch.autograd.Function):
    """Bound score workspace by query rows, save only selected BF16 dot products."""

    @staticmethod
    def forward(ctx, q, keys, weights, documents, window, budget, block):
        b, t, heads, d = q.shape
        pos = torch.arange(t, device=q.device)
        ids = torch.empty((b, t, budget), device=q.device, dtype=torch.long)
        scores = torch.empty_like(ids, dtype=torch.float32)
        counts = torch.empty((b, t, 1), device=q.device, dtype=torch.int32)
        saved = q.new_empty((b, t, heads, budget))
        for start in range(0, t, block):
            end = min(start + block, t)
            rows = end - start
            # Keep a fixed number of keys per query even in the first short tile.
            s = max(budget, end)
            sl = slice(start, end)
            visible = pos[:s] <= pos[sl, None]
            if window >= 0:
                visible = visible & (pos[:s] >= pos[sl, None] - window)
            if isinstance(documents, tuple):
                segments = documents[1]
                visible = visible & (segments[:, sl, None] == segments[:, None, :s])
            elif documents is not None:
                visible = visible & documents[:, 0, sl, :s]
            counts[:, sl] = visible.sum(-1, keepdim=True, dtype=torch.int32)
            dots = torch.bmm(q[:, sl].flatten(1, 2), keys[:, :s].transpose(1, 2))
            dots = dots.view(b, rows, heads, s).mul_(d ** -0.5)
            w = weights[:, sl]
            if s <= 4096:
                chosen = ids.new_empty((b, rows, budget))
                values = scores.new_empty(chosen.shape)
                _select[(b*rows,)](dots, w.contiguous(), visible.contiguous(), chosen, values,
                                   s, budget, triton.next_power_of_2(s), visible.numel() > rows*s,
                                   ROWS=rows, num_warps=4)
            else:
                # Long rows exceed the audited Triton top-k tile. Use the repository's
                # stable selection only on this bounded tile, without an autograd tape.
                all_scores = (dots.relu() * w.unsqueeze(-1)).sum(2).float()
                all_scores.masked_fill_(~visible, -torch.inf)
                chosen = stable_indices(all_scores, budget).contiguous()
                values = all_scores.gather(-1, chosen)
                del all_scores
            ids[:, sl] = chosen
            scores[:, sl] = values
            saved[:, sl] = dots.gather(-1, chosen.unsqueeze(2).expand(-1, -1, heads, -1))
            del dots
        ctx.save_for_backward(q, keys, weights, saved, ids)
        return ids, scores, counts

    @staticmethod
    def backward(ctx, _, grad, _counts):
        q, keys, weights, saved, ids = ctx.saved_tensors
        b, t, _, d = q.shape
        dq, dw = torch.empty_like(q), torch.empty_like(weights)
        dk = torch.zeros_like(keys, dtype=torch.float32)
        _selected_backward[(b*t,)](q, keys, weights, saved, ids, grad.contiguous(), dq, dk, dw,
                                    t, ids.size(-1), d, d ** -0.5, COMPACT=True, num_warps=4)
        return dq, dk.to(keys.dtype), dw, None, None, None, None


@triton.jit
def _indexed(Q, K, V, Ids, Bias, Y, DY, DQ, DK, DV, DB,
             T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
             BACK: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    j = tl.arange(0, N)
    d = tl.arange(0, D)
    qi = (row * H + head) * D + d
    loc = row * N + j
    bias = tl.load(Bias + loc).to(tl.float32)
    live = bias != -float("inf")
    ids = tl.load(Ids + loc).to(tl.int32)
    ptr = (((row // T * T + ids) * H + head) * D)[:, None] + d[None, :]
    # Do not load even a masked K/V slot from another document.
    k = tl.load(K + ptr, live[:, None], 0.).to(tl.float32)
    q = tl.load(Q + qi).to(tl.float32)
    logits = tl.sum(q[None, :] * k, 1) * (D ** -0.5) + bias
    peak = tl.max(logits, 0)
    numer = tl.exp(logits - tl.where(peak == -float("inf"), 0., peak))
    denom = tl.sum(numer, 0)
    p = numer / tl.where(denom == 0., 1., denom)
    v = tl.load(V + ptr, live[:, None], 0.).to(tl.float32)
    if not BACK:
        tl.store(Y + qi, tl.sum(p[:, None] * v, 0))
    else:
        dy = tl.load(DY + qi).to(tl.float32)
        dp = tl.sum(v * dy[None, :], 1)
        ds = p * (dp - tl.sum(p * dp, 0))
        tl.store(DB + (row * H + head) * N + j, ds)
        ds = ds * (D ** -0.5)
        tl.store(DQ + qi, tl.sum(ds[:, None] * k, 0))
        # Repeated keys, both within and across rows, contribute independently.
        tl.atomic_add(DK + ptr, ds[:, None] * q[None, :], live[:, None], sem="relaxed")
        tl.atomic_add(DV + ptr, p[:, None] * dy[None, :], live[:, None], sem="relaxed")


class _IndexedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, bias, warps, stages):
        b, t, h, d = q.shape
        ctx.save_for_backward(q, k, v, ids, bias)
        ctx.options = dict(num_warps=warps, num_stages=stages)
        y = torch.empty_like(q)
        _indexed[(b*t, h)](q, k, v, ids, bias, y, None, None, None, None, None,
                           t, h, d, ids.size(-1), False, **ctx.options)
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, ids, bias = ctx.saved_tensors
        b, t, h, d = q.shape
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
        db = torch.empty((b, t, h, ids.size(-1)), device=q.device, dtype=torch.float32)
        _indexed[(b*t, h)](q, k, v, ids, bias, None, dy.contiguous(), dq, dk, dv, db,
                           t, h, d, ids.size(-1), True, **ctx.options)
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, db.sum(2).to(bias.dtype), None, None


def _training(layer, q, k, v, iq, ik, weights, window, documents, *, block, warps, stages):
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("Indexed DSA uses non-deterministic FP32 atomic accumulation")
    b, t, h, d = q.shape
    if (not q.is_cuda or torch.cuda.get_device_capability(q.device) not in ((8, 0), (8, 9))
            or any(x.dtype != torch.bfloat16 or x.device != q.device for x in (q, k, v, iq, ik, weights))
            or k.shape != q.shape or v.shape != q.shape or d not in (64, 128)
            or iq.shape != (b, t, 4, 32) or ik.shape != (b, t, 32) or weights.shape != (b, t, 4)
            or layer.top_k not in (32, 64, 128, 256) or not layer.top_k <= t <= 12288
            or b < 1 or h not in (4, 8, 16, 32) or b*t*h*max(d, layer.top_k) >= 2**31):
        raise ValueError("Unsupported indexed DSA device, dtype or shape")
    ids, scores, counts = TiledSelect.apply(iq.contiguous(), ik.contiguous(), weights.contiguous(),
                                           documents, window, layer.top_k, block)
    scores = layer._selection_scores(scores, count=counts)
    bias = layer._selected_bias(scores, q.dtype)
    return _IndexedAttention.apply(q.contiguous(), k.contiguous(), v.contiguous(), ids, bias, warps, stages)


def indexed_training(block=256, warps=4, stages=2):
    """Install on a DSA instance only for explicit experiments. No global dispatch change."""
    if block not in (16, 32, 64, 128, 256) or warps not in (2, 4, 8) or stages not in (2, 3, 4, 5):
        raise ValueError("Unsupported indexed DSA launch configuration")
    return partial(_training, block=block, warps=warps, stages=stages)


def enable_experiment(model, backend, batch, length):
    """Validate every layer before activating the explicitly selected BASE experiment."""
    device = next(model.parameters()).device
    if (device.type != "cuda" or torch.cuda.get_device_capability(device) not in ((8, 0), (8, 9))
            or model.compute_dtype != torch.bfloat16 or torch.are_deterministic_algorithms_enabled()):
        raise ValueError("Experimental DSA requires non-deterministic BF16 on SM80 or SM89")
    layers = [block.attn for block in model.transformer.h]
    for layer in layers:
        if (layer.reuse or layer.latent_projection or (layer.index_heads, layer.index_dim) != (4, 32)
                or not layer.top_k <= length <= 12288 or layer.top_k not in (32, 64, 128, 256)
                or layer.n_kv_head != layer.n_head):
            raise ValueError("Unsupported DSA experiment shape or selector")
        if backend == "experimental-compact":
            if (length > 4096 or batch * length**2 * layer.index_heads > 2**26
                    or layer.top_k == 256 or not getattr(layer, "fast_full", True)):
                raise ValueError("Compact DSA requires the full Triton selector")
        elif (backend != "experimental-indexed" or layer.head_dim not in (64, 128)
              or layer.n_head not in (4, 8, 16, 32)):
            raise ValueError("Unsupported indexed DSA launch or geometry")
    for layer in layers:
        if backend == "experimental-indexed":
            layer.indexed_training = indexed_training()
        else:
            layer.compact_selector = True
