"""DeepSeek V4.1 Flash style compressed sparse attention, scaled reference implementation."""
import torch
import torch.nn.functional as F
from torch import nn

from .dense import Linear, apply_rotary_emb
from .selection import stable_indices, stable_sort_limit


@torch.no_grad()
def _cached_shortlist(scores, positions, count, starts=None):
    """Sort group ends and the earliest possible padding after the full GEMM."""
    # Consecutive group ends are at least four columns apart, even across
    # documents. The prefix supplies enough -inf ties to fill the shortlist.
    prefix = 4 * ((count + 2) // 3)
    rows = positions[-scores.size(1):, None]
    if starts is None:
        columns = torch.cat((positions[:prefix], positions[prefix + 3::4]))
        packed = torch.cat((scores[..., :prefix], scores[..., prefix + 3::4]), -1)
        eligible = (columns % 4 == 3) & (columns <= rows - 4)
    else:
        # Each batch row can have different group ends. Pad to a static
        # upper bound without reading a device-side count back to the host.
        length = positions.numel()
        width = prefix + (length - prefix + 3) // 4
        ends = (positions - starts) % 4 == 3
        candidates = torch.where((positions < prefix) | ends, positions, length)
        columns = candidates.sort(-1).values[:, :width]
        complete = (columns < length) & ends.gather(1, columns.clamp_max(length - 1))
        columns = columns.clamp_max(length - 1)[:, None, :].expand(-1, scores.size(1), -1)
        eligible = complete[:, None, :] & (columns >= starts[:, -scores.size(1):, None]) & (columns <= rows - 4)
        packed = scores.gather(-1, columns)
    packed.masked_fill_(~eligible, -torch.inf)
    ranked = stable_indices(packed, count)
    valid = packed.gather(-1, ranked).isfinite()
    order = columns[ranked] if starts is None else columns.gather(-1, ranked)
    shortlist, permutation = order.sort(-1)
    return order, shortlist, valid, valid.gather(-1, permutation)


class CompressedSparseAttention(nn.Module):
    """Repeat Full, Reindex and Reuse within a single model forward."""
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.mode = layer_idx % 3
        self.heads = config.n_head
        c = config.n_embd
        self.dim = d = c // config.n_head
        self.budget = config.sparse_budget
        # All three layers must agree on the layout built by the Full layer.
        self.learned_pool = config.csa_learned_pool
        self.c_q = Linear(c, c, bias=False)
        self.c_proj = Linear(c, c, bias=False)
        if self.mode == 0:
            self.kv = Linear(c, 2 * d, bias=False)
            if self.learned_pool:
                self.pool = Linear(d, 1, bias=False)
            self.index_k = Linear(d, d, bias=False)
        if self.mode != 2:
            self.index_q = Linear(c, d, bias=False)

    def project(self, x, cos_sin):
        return apply_rotary_emb(self.c_q(x).unflatten(-1, (self.heads, self.dim)), *cos_sin)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, shared=None, _store_only=False):
        b, t, c = x.shape
        full = kv_cache is None and not self.learned_pool and getattr(self, "full_sequence_backend", None)
        stride = t if full else 64
        if _store_only:
            if kv_cache is None or _validated_pos is None:
                raise ValueError("CSA2 cache writes require a validated cache position")
            if self.mode != 0:
                return None  # Reindex and Reuse only consume this call's shared state.
        else:
            if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
                q = self.compiled_projection(self, x, cos_sin)
            else:
                q = self.project(x, cos_sin)
            if full and document_mask is None and getattr(self, "fast_full", True) and t >= 8:
                return self._whole(x, q, cos_sin, shared)
        if self.mode == 0:
            k, v = self.kv(x).chunk(2, -1)
            k = apply_rotary_emb(k.unsqueeze(2), *cos_sin).squeeze(2)
            if kv_cache is not None:
                start = _validated_pos
                end = start + t
                kc, vc = kv_cache.get_layer_cache(self.layer_idx)
                kc[:, start:end, 0].copy_(k)
                vc[:, start:end, 0].copy_(v)
                if _store_only:
                    return None
                k, v = kc[:, :end, 0], vc[:, :end, 0]
            shared.clear()
            s = k.size(1)
            compact = s > 128
            cached = kv_cache is not None and not self.training and not torch.is_grad_enabled()
            pos = torch.arange(s, device=x.device)
            # Keep stable_indices' long-row topk path unchanged, including its
            # behavior when a nonfinite score makes the boundary ambiguous.
            sort_limit = stable_sort_limit(x.is_cuda, 2 * self.budget)
            shorten = compact and (cached or kv_cache is None) and 4 * self.budget <= s <= sort_limit
            rows = pos[-t:]
            starts = None
            if document_mask is None:
                local_start = (((rows - 3).clamp_min(0) // 4) * 4).expand(b, -1)
                if not shorten:
                    eligible = (pos % 4 == 3) & (pos <= rows[:, None] - 4)
            else:
                if isinstance(document_mask, tuple):
                    segments = document_mask[1]
                    changes = segments[:, 1:] != segments[:, :-1]
                else:
                    changes = ~document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
                starts = (F.pad(changes, (1, 0)) * pos).cummax(1).values
                if not shorten:
                    ends = (pos - starts) % 4 == 3
                    same = pos >= starts[:, -t:, None]
                    eligible = same & ends[:, None] & (pos <= rows[:, None] - 4)
                available = (rows - starts[:, -t:] - 3).clamp_min(0)
                local_start = starts[:, -t:] + (available // 4) * 4

            # Full and Reindex use the same local remainder, at most seven tokens.
            recent = rows[:, None] - torch.arange(7, device=x.device)
            shared["recent"] = (recent.clamp_min(0) + s).expand(b, -1, -1)
            shared["local_valid"] = recent >= local_start.unsqueeze(-1)
            if not compact:
                shared["local"] = (pos >= local_start.unsqueeze(-1)) & (pos <= rows[:, None])

            pooling = None
            if hasattr(self, "pool"):
                logits = self.pool(k).float().squeeze(-1)
                pooling = F.pad(logits, (3, 0)).unfold(1, 4, 1).softmax(-1)

            def compress(a):
                frames = F.pad(a, (0, 0, 3, 0)).unfold(1, 4, 1)
                if pooling is not None:
                    return (frames.float() * pooling.unsqueeze(2)).sum(-1).to(a.dtype)
                return frames.mean(-1)

            ck, cv = compress(k), compress(v)
            index = self.index_k(ck)
            shared.update(keys=torch.cat((ck, k), 1), values=torch.cat((cv, v), 1),
                          index=index.float() if cached else index,
                          batch=torch.arange(b, device=x.device)[:, None, None])
            # Only the concatenated KV and projected index are needed during ranking.
            del ck, cv, index
        else:
            # The Full layer owns the layout even in mixed train/eval mode.
            compact = "local" not in shared
        if self.mode != 2:
            selected_scores = None
            query = self.index_q(x).float()
            if self.mode == 0:
                scores = query @ shared["index"].float().transpose(1, 2)
                if shorten:
                    order, shared["shortlist"], valid, shared["short_valid"] = _cached_shortlist(
                        scores, pos, 2 * self.budget, starts)
                    valid = valid[..., :self.budget]
                    if scores.requires_grad:
                        # Advanced indexing saves only the indices for backward.
                        # The validity mask above also excludes finite padding.
                        selected_scores = scores[shared["batch"], pos[:t, None], order[..., :self.budget]]
                else:
                    scores.masked_fill_(~eligible, -torch.inf)
                    order = stable_indices(scores, 2 * self.budget)
                    shared["shortlist"] = order.sort(-1).values
                    if compact:
                        shared["short_valid"] = scores.gather(-1, shared["shortlist"]).isfinite()
                        # Gather backward saves its indices. A view into the
                        # full argsort would pin all S columns until backward.
                        top = order[..., :self.budget]
                        selected_scores = scores.gather(-1, top.contiguous() if scores.requires_grad else top)
                        valid = selected_scores.isfinite()
                if compact:
                    del scores
            else:
                # Reindex only the previous 2*K candidates in position order.
                # Never expand the full historical index over query rows.
                ids = shared["shortlist"]
                batch = shared["batch"]
                index = shared["index"].float()
                chunks = []
                for start in range(0, t, stride):
                    keys = index[batch, ids[:, start:start+stride]]
                    chunks.append((query[:, start:start+stride, None] @ keys.transpose(-1, -2)).squeeze(-2))
                    del keys
                allowed = shared["short_valid"] if compact else shared["candidates"].gather(-1, ids)
                short = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 1)
                short = short.masked_fill(~allowed, -torch.inf)
                ranked = stable_indices(short, self.budget)
                order = ids.gather(-1, ranked)
                if compact:
                    selected_scores = short.gather(-1, ranked)
                    valid = selected_scores.isfinite()
                else:
                    scores = short.new_full(shared["candidates"].shape, -torch.inf).scatter(-1, ids, short)
            selected = order[..., :self.budget]
            shared["ids"] = torch.cat((selected, shared["recent"]), -1)
            if compact:
                # Each ranked column is unique. Apply the straight-through
                # gradient on those columns without scattering back to B x T x S.
                if selected_scores is not None and selected_scores.requires_grad:
                    proxy = selected_scores.masked_fill(~valid, 0)
                    sparse = (proxy - proxy.detach()).masked_fill(~valid, -torch.inf)
                    tail = torch.zeros_like(shared["local_valid"], dtype=sparse.dtype)
                    tail.masked_fill_(~shared["local_valid"], -torch.inf)
                    shared["compact"] = torch.cat((sparse, tail), -1).to(q.dtype)
                else:
                    visible = torch.cat((valid, shared["local_valid"]), -1)
                    shared["compact"] = q.new_zeros(visible.shape).masked_fill_(~visible, -torch.inf)
            else:
                def select(count):
                    return torch.zeros_like(scores, dtype=torch.bool).scatter(
                        -1, order[..., :count], True) & scores.isfinite()
                chosen = select(self.budget)
                if self.mode == 0:
                    shared["candidates"] = select(2 * self.budget)
                proxy = scores.masked_fill(~chosen, 0)
                sparse = (proxy - proxy.detach()).masked_fill(~chosen, -torch.inf)
                local = torch.zeros_like(scores).masked_fill(~shared["local"], -torch.inf)
                local_bias = torch.zeros_like(shared["local_valid"], dtype=local.dtype)
                local_bias.masked_fill_(~shared["local_valid"], -torch.inf)
                shared["mask"] = torch.cat((sparse, local), -1).to(q.dtype)
                shared["compact"] = torch.cat((sparse.gather(-1, selected), local_bias), -1).to(q.dtype)
        rows = shared["batch"]
        ids, bias = shared["ids"], shared["compact"]
        if full and compact and 16 <= ids.size(-1) <= 135 and self._can_tile_indexed(q):
            attended = self._tiled_indexed(q, shared, ids, bias)
        elif t <= stride:
            # Reuse reads the same selection as Reindex. Only retain the
            # single-step gather, and never share its backward scatter.
            if self.mode == 2 and "gathered" in shared and not torch.is_grad_enabled():
                keys, values = shared.pop("gathered")
            else:
                keys, values = shared["keys"][rows, ids], shared["values"][rows, ids]
                if (self.mode == 1 and t == 1 and kv_cache is not None
                        and not self.training and not torch.is_grad_enabled()):
                    shared["gathered"] = (keys, values)
            attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias.unsqueeze(-2))
        else:
            out = []
            for start in range(0, t, stride):
                ids = shared["ids"][:, start:start+stride]
                out.append(F.scaled_dot_product_attention(
                    q[:, start:start+stride], shared["keys"][rows, ids], shared["values"][rows, ids],
                    attn_mask=shared["compact"][:, start:start+stride, None]))
            attended = torch.cat(out, 1)
        return self.c_proj(attended.reshape(b, t, c))

    def _can_tile_indexed(self, q):
        return (q.is_cuda and torch.version.hip is None and q.dtype == torch.bfloat16
                and self.heads <= 16 and self.dim == 64
                and not torch.are_deterministic_algorithms_enabled()
                and torch.cuda.get_device_capability(q.device)[0] >= 8)

    @staticmethod
    @torch.compiler.disable
    def _tiled_indexed(q, shared, ids, bias):
        # Normalize compressed and local slots together without an expanded
        # gather. The indexed kernel also masks loads for absent slots.
        from .qsa_triton import triton_attention
        return triton_attention(q, shared["keys"].unsqueeze(2), shared["values"].unsqueeze(2), ids, bias)

    # Inductor 2.9 cannot lower the mixed compressed/local index bounds.
    @torch.compiler.disable
    def _whole(self, x, q, cos_sin, shared):
        """Unpacked sequences have aligned groups. Materialize one KV per group only."""
        b, t, c = x.shape
        n = t // 4
        if self.mode == 0:
            shared.clear()
            k, v = self.kv(x).chunk(2, -1)
            k = apply_rotary_emb(k.unsqueeze(2), *cos_sin).squeeze(2)

            def pool(a):
                return a[:, :4*n].reshape(b, n, 4, self.dim).mean(2)

            ck = pool(k)
            pos = torch.arange(t, device=x.device)
            # A four-token block can enter the index after four more tokens.
            completed = ((pos + 1 - 4) // 4).clamp_min(0)
            shared.update(keys=torch.cat((ck, k), 1), values=torch.cat((pool(v), v), 1),
                          index=self.index_k(ck), completed=completed)
        if self.mode != 2:
            query = self.index_q(x).float()
            scores = query @ shared["index"].float().transpose(1, 2)
            select = stable_indices
            if self.training and getattr(self, "local_4060_kernels", False) and 512 <= n <= 1024:
                from .ada_train import stable_topk
                select = stable_topk
            if self.mode == 0:
                eligible = torch.arange(n, device=x.device) < shared["completed"][:, None]
                scores = scores.masked_fill(~eligible, -torch.inf)
                order = select(scores, 2 * self.budget)
                candidates = scores.gather(-1, order).isfinite()
                shared["candidates"] = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, order, candidates)
            else:
                scores = scores.masked_fill(~shared["candidates"], -torch.inf)
                order = select(scores, self.budget)
            ids = order[..., :self.budget]
            selected = scores.gather(-1, ids)
            valid = selected.isfinite()
            proxy = selected.masked_fill(~valid, 0.)
            bias = (proxy - proxy.detach()).masked_fill(~valid, -torch.inf)
            recent = torch.arange(t, device=x.device)[:, None] - torch.arange(7, device=x.device)
            local = recent >= shared["completed"][:, None] * 4
            tail = bias.new_zeros((b, t, 7)).masked_fill(~local, -torch.inf)
            shared["ids"] = torch.cat((ids, (recent.clamp_min(0) + n).expand(b, -1, -1)), -1)
            shared["compact"] = torch.cat((bias, tail), -1).to(q.dtype)
        ids, bias = shared["ids"], shared["compact"]
        fused = (q.is_cuda and q.dtype == torch.bfloat16 and self.heads <= 16 and self.dim == 64
                 and not torch.are_deterministic_algorithms_enabled())
        slots = ids.size(-1)
        if fused and 16 <= slots <= 128:
            from .sparse_cuda import IndexedMQA
            out = IndexedMQA.apply(q.contiguous(), shared["keys"], shared["values"], ids, bias)
        elif 128 < slots <= 135 and self._can_tile_indexed(q):
            out = self._tiled_indexed(q, shared, ids, bias)
        else:
            rows = torch.arange(b, device=x.device)[:, None, None]
            hidden = torch.isneginf(bias)[..., None]
            keys = shared["keys"][rows, ids].masked_fill_(hidden, 0)
            values = shared["values"][rows, ids].masked_fill_(hidden, 0)
            out = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias[:, :, None])
        return self.c_proj(out.reshape(b, t, c))
