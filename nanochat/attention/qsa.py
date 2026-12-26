"""Qwen-style micro-block selection with a masked PyTorch SDPA reference path."""
import torch
import torch.nn.functional as F

from nanochat.training_routes.recompute import recompute

from .dense import CausalSelfAttention, Linear, apply_rotary_emb
from .selection import stable_indices


class QwenSparseAttention(CausalSelfAttention):
    group = 4

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.budget = config.qsa_budget
        self.multiscale = config.qsa_multiscale
        self.adaptive = config.qsa_adaptive
        self.index_dim = config.qsa_index_dim or (self.head_dim // 2 if config.text_profile == "qwen4" else self.head_dim)
        self.rotary_dim = config.qsa_rope_dim or (max(2, 2 * (self.head_dim // 8)) if config.text_profile == "qwen4" else self.head_dim)
        self.index_heads = min(4, self.n_head)
        self.index_q = Linear(self.n_embd, self.index_heads * self.index_dim, bias=False)
        self.index_k = Linear(self.n_embd, self.index_dim, bias=False)
        self.gate = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.upstream_ties = config.qsa_tie_policy == "upstream"
        self.reference_selection = config.text_profile == "qwen4"
        # Public HF Qwen4 forward uses discrete TopK without an LM-loss score
        # surrogate. The training route keeps its historical proxy by default.
        self.reference_graph = config.qsa_reference_graph
        if self.reference_selection:
            self.attention_q_scale = torch.nn.Parameter(torch.ones(1, self.head_dim))
            self.attention_k_scale = torch.nn.Parameter(torch.ones(1, self.head_dim))
            self.query_scale = torch.nn.Parameter(torch.ones(1, self.index_dim))
            self.key_scale = torch.nn.Parameter(torch.ones(1, self.index_dim))

    def _rotate(self, x, cos, sin):
        if not self.reference_selection:
            return apply_rotary_emb(x, cos, sin)
        dim = min(self.rotary_dim, x.size(-1))
        head = apply_rotary_emb(x[..., :dim], cos[..., :dim // 2], -sin[..., :dim // 2])
        return torch.cat((head, x[..., dim:]), -1)

    def project(self, x, cos_sin):
        if not self.reference_selection:
            return super().project(x, cos_sin)
        q = self.c_q(x).unflatten(-1, (self.n_head, self.head_dim))
        k = self.c_k(x).unflatten(-1, (self.n_kv_head, self.head_dim))
        v = self.c_v(x).unflatten(-1, (self.n_kv_head, self.head_dim))
        q = (F.rms_norm(q.float(), (self.head_dim,), eps=1e-6) * self.attention_q_scale).to(x.dtype)
        k = (F.rms_norm(k.float(), (self.head_dim,), eps=1e-6) * self.attention_k_scale).to(x.dtype)
        return self._rotate(q, *cos_sin), self._rotate(k, *cos_sin), v

    def _index_norm(self, x, query=False):
        if self.reference_selection:
            weight = self.query_scale if query else self.key_scale
            return (F.rms_norm(x.float(), (self.index_dim,), eps=1e-6) * weight).to(x.dtype)
        return F.rms_norm(x, (self.index_dim,))

    def _mask(self, iq, ik, cos, sin, document_mask, *, compact=False, chunk_size=64):
        b, s, d = ik.shape
        t = iq.size(1)
        pos = torch.arange(s, device=iq.device)
        if (not compact and document_mask is None and s == t and s <= 2 * self.budget and s % self.group == 0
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
        # Qwen4 compresses in FP32 and rounds only after the group mean.
        # Keep the historical reduction for the other experimental routes.
        if self.reference_selection:
            pooled = (ik.float().new_zeros(b, count, d).scatter_add(
                1, groups.unsqueeze(-1).expand_as(ik), ik.float()) / self.group).to(ik.dtype)
        else:
            pooled = ik.new_zeros(b, count, d).scatter_add(
                1, groups.unsqueeze(-1).expand_as(ik), ik / self.group)
        first = groups.new_full((b, count), s).scatter_reduce(
            1, groups, pos.expand(b, s), reduce="amin")
        rows = torch.arange(b, device=iq.device)[:, None]
        idx = first.clamp_max(s - 1)
        keys = self._rotate(self._index_norm(pooled).unsqueeze(2),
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
        if (document_mask is None and s == t and s > 2 * self.budget and s % self.group == 0
                and getattr(self, "full_sequence_backend", None) and getattr(self, "fast_full", True)):
            return self._group_mask(iq, scores, chosen, tail, pos)
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, chosen, True) & scores.isfinite()
        token_groups = groups[:, None].expand(b, t, s)
        unfinished = (pos >= tail.unsqueeze(-1)) & (pos <= pos[-t:, None])
        visible = selected.gather(-1, token_groups) | unfinished
        if self.reference_graph:
            # The reference selector passes integer TopK indices to attention;
            # its language-model loss has no score-gradient surrogate.
            return torch.zeros_like(scores).gather(-1, token_groups).masked_fill(~visible, -torch.inf)
        proxy = scores.masked_fill(~selected, 0).gather(-1, token_groups)
        return (proxy - proxy.detach()).masked_fill(~visible, -torch.inf)

    def _select_compact(self, query, keys, first, starts, tail, positions, length):
        scores, chosen = self._rank(query, keys, first, starts, tail)
        return self._compact_indices(scores, chosen, first, tail, positions, length)

    def _compact_indices(self, scores, chosen, first, tail, positions, length):
        base = first.unsqueeze(1).expand_as(scores).gather(-1, chosen)
        offsets = torch.arange(self.group, device=chosen.device)
        ids = (base[..., None] + offsets).flatten(-2).clamp_max(length - 1)
        selected = scores.gather(-1, chosen)
        if self.reference_graph or torch.is_inference_mode_enabled():
            # Only the validity bit matters here. Expand after masking the groups.
            bias = torch.zeros_like(selected).masked_fill_(~selected.isfinite(), -torch.inf)
            bias = bias.repeat_interleave(self.group, -1)
        else:
            logits = selected.repeat_interleave(self.group, -1)
            invalid = ~logits.isfinite()
            proxy = logits.masked_fill(invalid, 0.)
            bias = (proxy - proxy.detach()).masked_fill(invalid, -torch.inf)
        suffix = tail.unsqueeze(-1) + offsets[:-1]
        suffix_bias = torch.zeros_like(suffix, dtype=bias.dtype).masked_fill(
            suffix > positions[:, None], -torch.inf)
        return torch.cat((ids, suffix.clamp_max(length - 1)), -1), torch.cat((bias, suffix_bias), -1)

    def _append_index(self, ik, cos, sin, cache, start):
        keys = ik[:, :0]
        if start:
            keys, pending, old_cos, old_sin = cache.hybrid[self.layer_idx]
            ik = torch.cat((pending, ik), 1)
            cos, sin = torch.cat((old_cos, cos), 1), torch.cat((old_sin, sin), 1)
        complete = ik.size(1) // self.group * self.group
        if complete:
            groups = ik[:, :complete].reshape(ik.size(0), -1, self.group, self.index_dim)
            pooled = (groups.float().mean(2).to(ik.dtype) if self.reference_selection
                      else groups.mean(2))
            new = self._rotate(self._index_norm(pooled).unsqueeze(2),
                                   cos[:, :complete:self.group], sin[:, :complete:self.group])
            keys = torch.cat((keys, new.squeeze(2)), 1)
        cache.pending_hybrid[self.layer_idx] = (keys, ik[:, complete:].clone(),
                                                cos[:, complete:].clone(), sin[:, complete:].clone())
        # A masked dummy block permits top-k when the first group is incomplete.
        return keys if keys.size(1) else ik[:, :1]

    def _cached_parts(self, iq, keys, start, chunk_size):
        end = start + iq.size(1)
        keys = keys.float()
        first = (torch.arange(keys.size(1), device=iq.device) * self.group)[None]
        positions = torch.arange(start, end, device=iq.device)
        tail = ((positions + 1) // self.group * self.group)[None].expand(iq.size(0), -1)
        starts = torch.zeros_like(tail)
        for offset in range(0, iq.size(1), chunk_size):
            sl = slice(offset, offset + chunk_size)
            scores, ids = self._rank(iq[:, sl], keys, first, starts[:, sl], tail[:, sl])
            yield self._compact_indices(scores, ids, first, tail[:, sl], positions[sl], end)

    def _aligned_mask(self, iq, ik, cos, sin, pos):
        """Contiguous sequences need neither per-token group IDs nor scatter pooling."""
        b, t, d = ik.shape
        n = t // self.group
        pooled = ik.view(b, n, self.group, d).float().mean(2).to(ik.dtype)
        keys = self._rotate(self._index_norm(pooled).unsqueeze(2),
                                cos[:, ::self.group], sin[:, ::self.group]).squeeze(2)
        first = pos[::self.group].unsqueeze(0)
        tail = ((pos + 1) // self.group * self.group).unsqueeze(0)
        scores, ids = self._rank(iq, keys, first, pos.new_zeros(1, 1), tail)
        return self._group_mask(iq, scores, ids, tail, pos)

    def _group_mask(self, iq, scores, ids, tail, pos):
        selected = scores.gather(-1, ids)
        valid = selected.isfinite()
        if self.reference_graph:
            bias = torch.zeros_like(selected).masked_fill(~valid, -torch.inf)
        else:
            proxy = selected.masked_fill(~valid, 0)
            bias = (proxy - proxy.detach()).masked_fill(~valid, -torch.inf)
        mask = iq.new_full(scores.shape, -torch.inf).scatter(-1, ids, bias.to(iq.dtype))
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
        if self.upstream_ties:
            chosen = scores.topk(min(scores.size(-1), self.budget // self.group)).indices
        else:
            chosen = stable_indices(scores, self.budget // self.group)
        return scores, chosen

    def _attend_selected(self, query, keys, values, ids, bias):
        batch = torch.arange(query.size(0), device=query.device)[:, None, None]
        return F.scaled_dot_product_attention(
            query.unsqueeze(-2), keys[batch, ids].transpose(2, 3), values[batch, ids].transpose(2, 3),
            enable_gqa=self.n_head != self.n_kv_head, attn_mask=bias[:, :, None, None].to(query.dtype)
        ).squeeze(-2)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, _store_only=False):
        b, t, c = x.shape
        if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
            q, k, v = self.compiled_projection(self, x, cos_sin)
        else:
            q, k, v = self.project(x, cos_sin)
        cos_sin = tuple(a[..., :self.index_dim // 2] for a in cos_sin)
        if not _store_only:
            iq = self.index_q(x).view(b, t, self.index_heads, self.index_dim)
            iq = self._rotate(self._index_norm(iq, query=True), *cos_sin)
        ik = self.index_k(x)
        cos, sin = (a.expand(b, -1, -1, -1) for a in cos_sin)
        if kv_cache is not None:
            start = kv_cache.get_pos() if _validated_pos is None else _validated_pos
            end = start + t
            kc, vc = kv_cache.get_layer_cache(self.layer_idx)
            kc[:, start:end].copy_(k)
            vc[:, start:end].copy_(v)
            keys = self._append_index(ik, cos, sin, kv_cache, start)
            if _store_only:
                return None
            k, v = kc[:, :end], vc[:, :end]
        # Bound full-sequence bias and index scores for continuous training.
        whole = (self.training and kv_cache is None and document_mask is None and x.is_cuda
                 and x.dtype == torch.bfloat16 and t % self.group == 0
                 and b * t * t <= 8 * 1024 * 1024 and not self.reference_selection
                 and not self.upstream_ties and getattr(self, "local_4060_kernels", False)
                 and getattr(self, "fast_full", True)
                 and getattr(self, "full_sequence_backend", None))
        if kv_cache is not None or (k.size(1) > 2 * self.budget and not whole):
            selected = min(k.size(1), self.budget + self.group - 1)
            chunk = max(1, min(64, 4194304 // (b * self.n_head * self.head_dim * selected)))
            if kv_cache is not None:
                parts = self._cached_parts(iq, keys, start, chunk)
            else:
                parts = self._mask(iq, ik, cos, sin, document_mask, compact=True, chunk_size=chunk)
            output = []
            for query, (ids, bias) in zip(q.split(chunk, 1), parts):
                if kv_cache is None and self.training and torch.is_grad_enabled():
                    output.append(recompute(self._attend_selected, query, k, v, ids, bias))
                else:
                    output.append(self._attend_selected(query, k, v, ids, bias))
            return self.c_proj(torch.cat(output, 1).reshape(b, t, -1) * self.gate(x).sigmoid())
        mask = self._mask(iq, ik, cos, sin, document_mask).to(q.dtype)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), attn_mask=mask[:, None], enable_gqa=self.n_head != self.n_kv_head)
        return self.c_proj(y.transpose(1, 2).reshape(b, t, -1) * self.gate(x).sigmoid())
