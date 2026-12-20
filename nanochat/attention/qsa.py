"""Qwen-style micro-block selection with a masked PyTorch SDPA reference path."""
import torch
import torch.nn.functional as F

from nanochat.training_routes.recompute import recompute
from .selection import stable_indices
from nanochat.attention_common import CausalSelfAttention, Linear, apply_rotary_emb


class QwenSparseAttention(CausalSelfAttention):
    group = 4

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.budget = config.qsa_budget
        self.multiscale = config.qsa_multiscale
        self.adaptive = config.qsa_adaptive
        self.index_dim = config.qsa_index_dim or self.head_dim
        self.rotary_dim = config.qsa_rope_dim or self.head_dim
        self.index_heads = min(4, self.n_head)
        self.index_q = Linear(self.n_embd, self.index_heads * self.index_dim, bias=False)
        self.index_k = Linear(self.n_embd, self.index_dim, bias=False)
        self.gate = Linear(self.n_embd, self.n_embd, bias=False)

    def _mask(self, iq, ik, cos, sin, document_mask, *, compact=False, chunk_size=64):
        b, s, d = ik.shape
        t = iq.size(1)
        pos = torch.arange(s, device=iq.device)
        if (not compact and document_mask is None and s == t and s % self.group == 0
                and getattr(self, "full_sequence_backend", None) and getattr(self, "fast_full", True)):
            return self._aligned_mask(iq, ik, cos, sin, pos)
        if document_mask is None:
            starts = torch.zeros((b, s), device=iq.device, dtype=torch.long)
        else:
            if isinstance(document_mask, tuple):
                segments = document_mask[1]
                change = segments[:, 1:] != segments[:, :-1]
            else:
                change = ~document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
            starts = (F.pad(change, (1, 0)) * pos).cummax(1).values
        # Start a fresh group at each packed document boundary.
        local = pos - starts
        groups = (local % self.group == 0).long().cumsum(1) - 1
        count = s if document_mask is not None else (s + self.group - 1) // self.group
        pooled = ik.new_zeros(b, count, d).scatter_add(
            1, groups.unsqueeze(-1).expand_as(ik), ik / self.group)
        first = groups.new_full((b, count), s).scatter_reduce(
            1, groups, pos.expand(b, s), reduce="amin")
        rows = torch.arange(b, device=iq.device)[:, None]
        idx = first.clamp_max(s - 1)
        keys = apply_rotary_emb(F.rms_norm(pooled, (d,)).unsqueeze(2),
                                cos[rows, idx], sin[rows, idx]).squeeze(2)
        tail = starts[:, -t:] + ((local[:, -t:] + 1) // self.group) * self.group
        if compact:
            parts = []
            for start in range(0, t, chunk_size):
                sl = slice(start, start+chunk_size)
                args = (iq[:, sl], keys, first, starts[:, -t:][:, sl], tail[:, sl], pos[-t:][sl], s)
                if self.training and torch.is_grad_enabled():
                    parts.append(recompute(self._select_compact, *args))
                else:
                    parts.append(self._select_compact(*args))
            return parts
        scores, chosen = self._rank(iq, keys, first, starts[:, -t:], tail)
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, chosen, True) & scores.isfinite()
        token_groups = groups[:, None].expand(b, t, s)
        unfinished = (pos >= tail.unsqueeze(-1)) & (pos <= pos[-t:, None])
        visible = selected.gather(-1, token_groups) | unfinished
        proxy = scores.masked_fill(~selected, 0).gather(-1, token_groups)
        return (proxy - proxy.detach()).masked_fill(~visible, -torch.inf)

    def _select_compact(self, query, keys, first, starts, tail, positions, length):
        scores, chosen = self._rank(query, keys, first, starts, tail)
        return self._compact_indices(scores, chosen, first, tail, positions, length)

    def _compact_indices(self, scores, chosen, first, tail, positions, length):
        rows = torch.arange(chosen.size(0), device=chosen.device)[:, None, None]
        base = first.expand(chosen.size(0), -1)[rows, chosen]
        offsets = torch.arange(self.group, device=chosen.device)
        ids = (base[..., None] + offsets).flatten(-2).clamp_max(length - 1)
        logits = scores.gather(-1, chosen).repeat_interleave(self.group, -1)
        proxy = logits.masked_fill(~logits.isfinite(), 0.)
        bias = (proxy - proxy.detach()).masked_fill(~logits.isfinite(), -torch.inf)
        suffix = tail.unsqueeze(-1) + offsets[:-1]
        suffix_bias = torch.zeros_like(suffix, dtype=bias.dtype).masked_fill(
            suffix > positions[:, None], -torch.inf)
        return torch.cat((ids, suffix.clamp_max(length - 1)), -1), torch.cat((bias, suffix_bias), -1)

    def _cached_parts(self, iq, ik, cos, sin, cache, start, chunk_size):
        end = start + iq.size(1)
        keys = ik[:, :0]
        if start:
            keys, pending, old_cos, old_sin = cache.hybrid[self.layer_idx]
            ik = torch.cat((pending, ik), 1)
            cos, sin = torch.cat((old_cos, cos), 1), torch.cat((old_sin, sin), 1)
        complete = ik.size(1) // self.group * self.group
        if complete:
            pooled = ik[:, :complete].reshape(ik.size(0), -1, self.group, self.index_dim).mean(2)
            new = apply_rotary_emb(F.rms_norm(pooled, (self.index_dim,)).unsqueeze(2),
                                   cos[:, :complete:self.group], sin[:, :complete:self.group])
            keys = torch.cat((keys, new.squeeze(2)), 1)
        cache.pending_hybrid[self.layer_idx] = (keys, ik[:, complete:].clone(),
                                                cos[:, complete:].clone(), sin[:, complete:].clone())
        # A masked dummy block permits top-k when the first group is incomplete.
        if not keys.size(1):
            keys = ik[:, :1]
        first = (torch.arange(keys.size(1), device=iq.device) * self.group)[None]
        for offset in range(0, iq.size(1), chunk_size):
            query = iq[:, offset:offset+chunk_size]
            positions = torch.arange(start+offset, start+offset+query.size(1), device=iq.device)
            tail = ((positions + 1) // self.group * self.group)[None].expand(iq.size(0), -1)
            scores, ids = self._rank(query, keys, first, torch.zeros_like(tail), tail)
            yield self._compact_indices(scores, ids, first, tail, positions, end)

    def _aligned_mask(self, iq, ik, cos, sin, pos):
        """Contiguous sequences need neither per-token group IDs nor scatter pooling."""
        b, t, d = ik.shape
        n = t // self.group
        pooled = ik.view(b, n, self.group, d).float().mean(2).to(ik.dtype)
        keys = apply_rotary_emb(F.rms_norm(pooled, (d,)).unsqueeze(2),
                                cos[:, ::self.group], sin[:, ::self.group]).squeeze(2)
        first = pos[::self.group].unsqueeze(0)
        tail = ((pos + 1) // self.group * self.group).unsqueeze(0)
        scores, ids = self._rank(iq, keys, first, pos.new_zeros(1, 1), tail)
        selected = scores.gather(-1, ids)
        valid = selected.isfinite()
        proxy = selected.masked_fill(~valid, 0)
        bias = (proxy - proxy.detach()).masked_fill(~valid, -torch.inf)
        mask = iq.new_full((b, t, n), -torch.inf).scatter(-1, ids, bias.to(iq.dtype))
        # Unfinished tokens are always visible and do not carry index gradients.
        mask = mask.repeat_interleave(self.group, -1)
        unfinished = (pos >= tail.unsqueeze(-1)) & (pos <= pos[:, None])
        return mask.masked_fill(unfinished, 0)

    def _rank(self, iq, keys, first, starts, tail):
        scores = torch.einsum("bthd,bsd->bths", iq.float(), keys.float())
        scores = scores.relu().sum(2) * self.index_dim ** -0.5
        complete = (first[:, None] >= starts.unsqueeze(-1)) & (first[:, None] < tail.unsqueeze(-1))
        if self.multiscale:
            # Blend micro-block relevance with the mean over the last four
            # completed blocks. No future blocks or cross-document pooling.
            context = F.pad(scores.masked_fill(~complete, 0), (3, 0)).unfold(-1, 4, 1)
            full = F.pad(complete, (3, 0)).unfold(-1, 4, 1).all(-1)
            # Let isolated peaks retain their fine-scale score. Smooth uniform blocks.
            blend = 0.5
            if self.adaptive:
                spread = context.amax(-1) - context.amin(-1)
                blend = 0.5 / (1. + spread)
            scores = torch.where(full, scores.lerp(context.mean(-1), blend), scores)
        scores = scores.masked_fill(~complete, -torch.inf)
        chosen = stable_indices(scores, self.budget // self.group)
        return scores, chosen

    def _attend_selected(self, query, keys, values, ids, bias):
        batch = torch.arange(query.size(0), device=query.device)[:, None, None]
        return F.scaled_dot_product_attention(
            query.unsqueeze(-2), keys[batch, ids].transpose(2, 3), values[batch, ids].transpose(2, 3),
            enable_gqa=self.n_head != self.n_kv_head, attn_mask=bias[:, :, None, None].to(query.dtype)
        ).squeeze(-2)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None):
        b, t, c = x.shape
        q, k, v = self.project(x, cos_sin)
        iq = self.index_q(x).view(b, t, self.index_heads, self.index_dim)
        cos_sin = tuple(a[..., :self.index_dim // 2] for a in cos_sin)
        iq = apply_rotary_emb(F.rms_norm(iq, (self.index_dim,)), *cos_sin)
        ik = self.index_k(x)
        cos, sin = (a.expand(b, -1, -1, -1) for a in cos_sin)
        if kv_cache is not None:
            start = kv_cache.get_pos() if _validated_pos is None else _validated_pos
            end = start + t
            kc, vc = kv_cache.get_layer_cache(self.layer_idx)
            kc[:, start:end].copy_(k)
            vc[:, start:end].copy_(v)
            k, v = kc[:, :end], vc[:, :end]
        if kv_cache is not None or k.size(1) > 2 * self.budget:
            selected = min(k.size(1), self.budget + self.group - 1)
            chunk = max(1, min(64, 4194304 // (b * self.n_head * self.head_dim * selected)))
            if kv_cache is not None:
                parts = self._cached_parts(iq, ik, cos, sin, kv_cache, start, chunk)
            else:
                parts = self._mask(iq, ik, cos, sin, document_mask, compact=True, chunk_size=chunk)
            output = []
            for query, (ids, bias) in zip(q.split(chunk, 1), parts):
                if kv_cache is None and self.training and torch.is_grad_enabled():
                    output.append(recompute(self._attend_selected, query, k, v, ids, bias))
                else:
                    output.append(self._attend_selected(query, k, v, ids, bias))
            return self.c_proj(torch.cat(output, 1).reshape_as(x) * self.gate(x).sigmoid())
        mask = self._mask(iq, ik, cos, sin, document_mask).to(q.dtype)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), attn_mask=mask[:, None], enable_gqa=self.n_head != self.n_kv_head)
        return self.c_proj(y.transpose(1, 2).reshape(b, t, c) * self.gate(x).sigmoid())
