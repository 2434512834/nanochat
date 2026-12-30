"""Opt-in exact QSA group selection. The caller owns the incomplete token tail."""

import torch

from .selection import stable_indices


def _heads(ids, count):
    return ids.unsqueeze(2).expand(-1, -1, count, -1)


class _SelectedScores(torch.autograd.Function):
    """Differentiate only the winning groups, using the *forward* ReLU decisions."""

    @staticmethod
    def forward(ctx, query, keys, ids, active, values):
        ctx.save_for_backward(query, keys, ids, active)
        return values

    @staticmethod
    def backward(ctx, grad):
        query, keys, ids, active = ctx.saved_tensors
        b, _, _, d = query.shape
        rows = torch.arange(b, device=ids.device)[:, None, None]
        # Multiple queries can select the same key. Reduce into FP32 before
        # casting back once, just like the original FP32 matmul in each tile.
        weights = torch.where(active, grad.unsqueeze(2) * (d ** -0.5), 0.)
        selected_active = active.any(2)[..., None]
        selected = keys[rows, ids].float().masked_fill(~selected_active, 0.)
        dq = torch.matmul(weights, selected)
        active_query = query.float().masked_fill(~active.any(-1)[..., None], 0.)
        dk_rows = torch.matmul(weights.transpose(-1, -2), active_query).masked_fill_(~selected_active, 0.)
        dk = torch.zeros_like(keys, dtype=torch.float32)
        dk.scatter_add_(1, ids.reshape(b, -1, 1).expand(-1, -1, d), dk_rows.reshape(b, -1, d))
        return dq.to(query.dtype), dk.to(keys.dtype), None, None, None


def _torch_scores(dots, first, starts, tail, scale, reuse):
    visible = (first[:, None] >= starts.unsqueeze(-1)) & (first[:, None] < tail.unsqueeze(-1))
    terms = dots.relu_() if reuse else dots.relu()
    if terms.is_cuda and terms.size(-1) == 1 and dots.stride(2) > 1:
        # CUDA uses a different reduction tree when a one-column tail becomes
        # contiguous along H. Match the full row's left-to-right sum.
        total = sum(terms.unbind(2))
    else:
        total = terms.sum(2)
    return (total * scale).masked_fill(~visible, -torch.inf)


def _choose(scores, budget, upstream):
    if upstream:
        return scores.topk(min(scores.size(-1), budget)).indices
    # An argsort slice can own the entire S-wide storage until backward.
    ids = stable_indices(scores, budget)
    return ids.clone() if ids.numel() < scores.size(-1) else ids.contiguous()


def _merge(previous, current, budget):
    """All ties within a tile are ordered. Every previous ID precedes the new IDs."""
    if previous is None:
        return current
    old, old_ids = previous
    new, new_ids = current
    candidates = torch.cat((old, new), -1)
    keep = _choose(candidates, budget, False)
    ids = torch.cat((old_ids, new_ids), -1).gather(-1, keep)
    return candidates.gather(-1, keep), ids


def _rank_tiles(layer, dots, first, starts, tail):
    count = dots.size(-1)
    budget = layer.budget // layer.group
    streaming = layer.streaming_topk
    fused = layer.index_backend == "triton"
    width = min(count, layer.index_tile) if streaming or layer.index_backend == "tiled" else count
    scale = layer.index_dim ** -0.5
    if fused:
        if not dots.is_cuda:
            raise ValueError("Triton QSA index requires CUDA")
        from .qsa_index_triton import score_topk

    # Scratch is private to the current forward. The ReLU leaves every saved
    # derivative bit (dot > 0) intact. Don't mutate an active autograd tape.
    reuse = layer.index_reuse and not torch.is_grad_enabled()
    scores = []
    winners = None
    for offset in range(0, count, width):
        sl = slice(offset, offset + width)
        part = dots[..., sl]
        if fused:
            values, local = score_topk(part, first[:, sl], starts, tail, scale, budget)
        else:
            tile = _torch_scores(part, first[:, sl], starts, tail, scale, reuse)
            if not streaming:
                scores.append(tile)
                continue
            local = _choose(tile, budget, False)
            values = tile.gather(-1, local)
        winners = _merge(winners, (values, local + offset if offset else local), budget)

    if winners is not None:
        return winners
    # Key tiling bounds the ReLU workspace. Only streaming also bounds
    # aggregate score storage and the number of candidates per sort.
    full = scores[0] if len(scores) == 1 else torch.cat(scores, -1)
    ids = _choose(full, budget, layer.upstream_ties)
    return full.gather(-1, ids), ids


def select_groups(layer, query, keys, first, starts, tail):
    """Return selected scores and absolute group IDs for one query tile."""
    if layer.index_backend == "legacy" and not (layer.streaming_topk or layer.selected_backward):
        scores, ids = layer._rank(query, keys, first, starts, tail)
        return scores.gather(-1, ids), ids
    if layer.multiscale:
        raise ValueError("Optimized QSA selection does not implement multiscale score gradients")
    if layer.upstream_ties and (layer.streaming_topk or layer.index_backend == "triton"):
        raise ValueError("Streaming and Triton QSA selection require stable tie ordering")
    if torch.is_autocast_enabled(query.device.type):
        raise ValueError("Optimized QSA selection requires FP32 matmul without external autocast")
    train = (torch.is_grad_enabled() and not layer.reference_graph
             and (query.requires_grad or keys.requires_grad))
    selected = train and layer.selected_backward
    with torch.set_grad_enabled(train and not selected):
        # Keep exactly the reference GEMM geometry inside the caller's bounded
        # query tile. A narrower final K tile can change BLAS/TF32 dispatch,
        # even making two identical keys on different tiles compare unequal.
        dots = torch.einsum("bthd,bsd->bths", query.float(), keys.float())
        values, ids = _rank_tiles(layer, dots, first, starts, tail)
    if selected:
        active = dots.gather(-1, _heads(ids, query.size(2))) > 0.
        active &= values.isfinite().unsqueeze(2)
        values = _SelectedScores.apply(query, keys, ids, active, values)
    elif train and layer.index_backend == "triton":
        # The discrete kernel emits detached values. Attach ordinary autograd
        # after ranking so a one-element reduction never changes a merge tie.
        picked = dots.gather(-1, _heads(ids, query.size(2)))
        proxy = (picked.relu().sum(2) * layer.index_dim ** -0.5).masked_fill(~values.isfinite(), 0.)
        values = values + (proxy - proxy.detach())
    return values, ids
