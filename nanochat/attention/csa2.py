"""DeepSeek V4.1 Flash style compressed sparse attention, scaled reference implementation."""
import torch
import torch.nn.functional as F
from torch import nn

from .selection import stable_indices
from nanochat.attention_common import Linear, apply_rotary_emb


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
        self.c_q = Linear(c, c, bias=False)
        self.c_proj = Linear(c, c, bias=False)
        if self.mode == 0:
            self.kv = Linear(c, 2 * d, bias=False)
            if config.csa_learned_pool:
                self.pool = Linear(d, 1, bias=False)
            self.index_k = Linear(d, d, bias=False)
        if self.mode != 2:
            self.index_q = Linear(c, d, bias=False)

    def project(self, x, cos_sin):
        return apply_rotary_emb(self.c_q(x).unflatten(-1, (self.heads, self.dim)), *cos_sin)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, shared=None):
        b, t, c = x.shape
        stride = t if kv_cache is None and getattr(self, "full_sequence_backend", None) else 64
        d = self.dim
        if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
            q = self.compiled_projection(self, x, cos_sin)
        else:
            q = self.project(x, cos_sin)
        if (kv_cache is None and document_mask is None and getattr(self, "full_sequence_backend", None)
                and getattr(self, "fast_full", True) and t >= 8 and not hasattr(self, "pool")):
            return self._whole(x, q, cos_sin, shared)
        if self.mode == 0:
            shared.clear()
            k, v = self.kv(x).chunk(2, -1)
            k = apply_rotary_emb(k.unsqueeze(2), *cos_sin).squeeze(2)
            if kv_cache is not None:
                start = _validated_pos
                end = start + t
                kc, vc = kv_cache.get_layer_cache(self.layer_idx)
                kc[:, start:end, 0].copy_(k)
                vc[:, start:end, 0].copy_(v)
                k, v = kc[:, :end, 0], vc[:, :end, 0]
            s = k.size(1)
            pos = torch.arange(s, device=x.device)
            if document_mask is None:
                starts = pos.new_zeros(b, s)
            else:
                if isinstance(document_mask, tuple):
                    segments = document_mask[1]
                    changes = segments[:, 1:] != segments[:, :-1]
                else:
                    changes = ~document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
                starts = (F.pad(changes, (1, 0)) * pos).cummax(1).values
            # Only include complete, document-aligned groups preceding the local window.
            ends = (pos - starts) % 4 == 3
            distance = pos[-t:, None] - pos
            same = pos >= starts[:, -t:, None]
            eligible = same & ends[:, None] & (distance >= 4)
            # Keep the uncompressed remainder adjacent to the four local tokens.
            available = (pos[-t:] - starts[:, -t:] + 1 - 4).clamp_min(0)
            local_start = starts[:, -t:] + (available // 4) * 4
            local = (pos >= local_start.unsqueeze(-1)) & (distance >= 0)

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
            shared.update(keys=torch.cat((ck, k), 1), values=torch.cat((cv, v), 1),
                          index=self.index_k(ck), candidates=eligible, local=local)
        if self.mode != 2:
            query = self.index_q(x).float()
            if self.mode == 0:
                scores = query @ shared["index"].float().transpose(1, 2)
                scores = scores.masked_fill(~shared["candidates"], -torch.inf)
                order = stable_indices(scores, 2 * self.budget)
                shared["shortlist"] = order.sort(-1).values
            else:
                # Reindex only the previous 2*K candidates in position order.
                # Never expand the full historical index over query rows.
                ids = shared["shortlist"]
                batch = torch.arange(b, device=x.device)[:, None, None]
                index = shared["index"].float()
                chunks = []
                for start in range(0, t, stride):
                    keys = index[batch, ids[:, start:start+stride]]
                    chunks.append((query[:, start:start+stride, None] @ keys.transpose(-1, -2)).squeeze(-2))
                short = torch.cat(chunks, 1).masked_fill(~shared["candidates"].gather(-1, ids), -torch.inf)
                order = ids.gather(-1, stable_indices(short, self.budget))
                scores = short.new_full(shared["candidates"].shape, -torch.inf).scatter(-1, ids, short)
            def select(n):
                return torch.zeros_like(scores, dtype=torch.bool).scatter(
                    -1, order[..., :n], True) & scores.isfinite()
            chosen = select(self.budget)
            if self.mode == 0:
                shared["candidates"] = select(2 * self.budget)
            proxy = scores.masked_fill(~chosen, 0)
            sparse = (proxy - proxy.detach()).masked_fill(~chosen, -torch.inf)
            local = torch.zeros_like(scores).masked_fill(~shared["local"], -torch.inf)
            # Each query has at most seven uncompressed positions. Keep only
            # selected entries for SDPA instead of attending to 2*S masked keys.
            n = scores.size(-1)
            recent = torch.arange(n-t, n, device=x.device)[:, None] - torch.arange(7, device=x.device)
            recent = recent.clamp_min(0).expand(b, -1, -1)
            local_bias = local.gather(-1, recent)
            pad = torch.arange(7, device=x.device) > torch.arange(n-t, n, device=x.device)[:, None]
            selected = order[..., :self.budget]
            shared["ids"] = torch.cat((selected, recent + n), -1)
            # Keep the full diagnostic mask for small reference comparisons only.
            if n <= 128:
                shared["mask"] = torch.cat((sparse, local), -1).to(q.dtype)
            shared["compact"] = torch.cat((sparse.gather(-1, selected),
                                        local_bias.masked_fill(pad, -torch.inf)), -1).to(q.dtype)
        rows = torch.arange(b, device=x.device)[:, None, None]
        out = []
        for start in range(0, t, stride):
            ids = shared["ids"][:, start:start+stride]
            out.append(F.scaled_dot_product_attention(
                q[:, start:start+stride], shared["keys"][rows, ids], shared["values"][rows, ids],
                attn_mask=shared["compact"][:, start:start+stride, None]))
        return self.c_proj(torch.cat(out, 1).reshape(b, t, c))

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
        if (q.is_cuda and q.dtype == torch.bfloat16 and self.heads <= 16 and self.dim == 64
                and 16 <= ids.size(-1) <= 128 and not torch.are_deterministic_algorithms_enabled()):
            from .sparse_cuda import IndexedMQA
            out = IndexedMQA.apply(q.contiguous(), shared["keys"], shared["values"], ids, bias)
        else:
            rows = torch.arange(b, device=x.device)[:, None, None]
            out = F.scaled_dot_product_attention(q, shared["keys"][rows, ids], shared["values"][rows, ids],
                                                  attn_mask=bias[:, :, None])
        return self.c_proj(out.reshape(b, t, c))
