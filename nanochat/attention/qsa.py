"""Qwen-style micro-block selection with a masked PyTorch SDPA reference path."""
import torch
import torch.nn.functional as F


from .config import compact_qsa, optimized_selector
from .dense import CausalSelfAttention, Linear, apply_rotary_emb
from .selection import stable_indices


class QwenSparseAttention(CausalSelfAttention):
    group = 4

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.budget = config.qsa_budget
        self.qsa_backend = config.qsa_attention_backend
        self.force_compact = compact_qsa(config)
        self.block_layout = self.qsa_backend == "triton-block"
        self.index_backend = config.qsa_index_backend
        self.optimized_selector = optimized_selector(config)
        self.streaming_topk = config.qsa_streaming_topk
        self.index_tile = config.qsa_index_tile
        self.selected_backward = config.qsa_selected_backward
        self.index_reuse = config.qsa_index_reuse
        self.compact_indices = config.qsa_compact_indices
        self.last_qsa_backend = None
        self.multiscale = config.qsa_multiscale
        self.model_depth = config.n_layer
        self.adaptive = config.qsa_adaptive
        self.index_dim = config.qsa_index_dim or (self.head_dim // 2 if config.attention_layout == "grouped-qsa" else self.head_dim)
        self.rotary_dim = config.qsa_rope_dim or (max(2, 2 * (self.head_dim // 8)) if config.attention_layout == "grouped-qsa" else self.head_dim)
        self.index_heads = min(4, self.n_head)
        self.index_q = Linear(self.n_embd, self.index_heads * self.index_dim, bias=False)
        self.index_k = Linear(self.n_embd, self.index_dim, bias=False)
        self.gate = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.upstream_ties = config.qsa_tie_policy == "upstream"
        self.reference_selection = config.attention_layout == "grouped-qsa"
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
        if compact and self.optimized_selector and document_mask is None:
            # The last, incomplete block participates only via the causal tail.
            # Keep a zero placeholder to preserve the original padded Top-K.
            n = s // self.group
            pooled = self._pool(ik[:, :n*self.group].reshape(b, n, self.group, d))
            if s % self.group:
                pooled = F.pad(pooled, (0, 0, 0, 1))
            keys = self._rotate(self._index_norm(pooled).unsqueeze(2),
                                cos[:, ::self.group], sin[:, ::self.group]).squeeze(2)
            first = pos[::self.group].expand(b, -1)
            tail = ((pos[-t:] + 1) // self.group * self.group).expand(b, -1)
            return self._compact_parts(iq, keys, first, torch.zeros_like(tail), tail, pos[-t:], s, chunk_size)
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
        local = pos - starts
        tail = starts[:, -t:] + ((local[:, -t:] + 1) // self.group) * self.group
        if (compact and self.force_compact and document_mask is not None and s >= self.group
                and not (self.multiscale or self.upstream_ties or self.reference_selection)):
            # Complete groups are disjoint even when a document starts
            # unaligned. Incomplete groups can only appear in the causal tail.
            # Compact in position order with a shape bound independent of
            # device-side document counts.
            width = s - self.group + 1
            complete = ((local[:, :width] % self.group == 0)
                        & (starts[:, :width] == starts[:, self.group - 1:]))
            capacity = s // self.group
            slot = complete.long().cumsum(1) - 1
            slot = slot.masked_fill(~complete, capacity)
            first = slot.new_full((b, capacity + 1), s).scatter_reduce_(
                1, slot, pos[:width].expand(b, -1), reduce="amin")[:, :capacity]
            origin = first
        else:
            # Start a fresh group at each packed document boundary.
            groups = (local % self.group == 0).long().cumsum(1) - 1
            count = s if document_mask is not None else (s + self.group - 1) // self.group
            first = groups.new_full((b, count), s).scatter_reduce(
                1, groups, pos.expand(b, s), reduce="amin")
            # Incomplete groups only contribute via the uncompressed tail.
            end = F.pad(first[:, 1:], (0, 1), value=s)
            origin = torch.where(end - first == self.group, first, s)
        rows = torch.arange(b, device=iq.device)[:, None]
        idx = first.clamp_max(s - 1)
        # Match incremental indexing. Concurrent scatter_add into a BF16
        # accumulator can change a TopK decision for identical inputs.
        slots = origin[..., None] + torch.arange(self.group, device=ik.device)
        blocks = F.pad(ik, (0, 0, 0, self.group))[rows[..., None], slots]
        pooled = self._pool(blocks)
        keys = self._rotate(self._index_norm(pooled).unsqueeze(2),
                                cos[rows, idx], sin[rows, idx]).squeeze(2)
        if compact:
            return self._compact_parts(iq, keys, first, starts[:, -t:], tail, pos[-t:], s, chunk_size)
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

    def _compact_parts(self, iq, keys, first, starts, tail, pos, length, chunk_size):
        b, t = iq.shape[:2]
        chunks = (t + chunk_size - 1) // chunk_size
        replay = (not iq.is_cuda or iq.dtype != torch.bfloat16 or self.multiscale
                  or self.model_depth > 8 or torch.are_deterministic_algorithms_enabled()
                  or b * keys.size(1) * max(t * self.index_heads, chunks * self.index_dim) > (1 << 25))
        # No replay of the discrete selector when its backward already saves
        # just the selected activations. Never share scratch between forwards.
        replay = replay and not (self.selected_backward or (self.optimized_selector and self.reference_graph))
        offsets = torch.arange(self.group, device=iq.device) if self.index_reuse else None
        parts = []
        for start in range(0, t, chunk_size):
            sl = slice(start, start + chunk_size)
            args = (iq[:, sl], keys, first, starts[:, sl], tail[:, sl], pos[sl], length, offsets)
            parts.append(self._select_compact(*args))
        return parts

    def _select_compact(self, query, keys, first, starts, tail, positions, length, offsets=None):
        if self.optimized_selector:
            from .qsa_index import select_groups
            selected, chosen = select_groups(self, query, keys, first, starts, tail)
            return self._compact_indices(selected, chosen, first, tail, positions, length, offsets, gathered=True)
        scores, chosen = self._rank(query, keys, first, starts, tail)
        return self._compact_indices(scores, chosen, first, tail, positions, length, offsets)

    def _compact_indices(self, scores, chosen, first, tail, positions, length, offsets=None, *, gathered=False):
        base = first[:, None].expand(*chosen.shape[:2], -1).gather(-1, chosen)
        if offsets is None:
            offsets = torch.arange(self.group, device=chosen.device)
        selected = scores if gathered else scores.gather(-1, chosen)
        discrete = self.reference_graph or torch.is_inference_mode_enabled()
        if discrete:
            # Only the validity bit matters here. Expand after masking the groups.
            bias = torch.zeros_like(selected).masked_fill_(~selected.isfinite(), -torch.inf)
        else:
            # Keep the original per-token proxy in the control and indexed
            # arms. Only block attention reduces its bias gradient in-kernel.
            logits = selected if self.block_layout else selected.repeat_interleave(self.group, -1)
            invalid = ~logits.isfinite()
            proxy = logits.masked_fill(invalid, 0.)
            bias = (proxy - proxy.detach()).masked_fill(invalid, -torch.inf)
        if self.block_layout:
            ids = base
        else:
            ids = (base[..., None] + offsets).flatten(-2).clamp_max(length - 1)
            if discrete:
                bias = bias.repeat_interleave(self.group, -1)
        suffix = tail.unsqueeze(-1) + offsets[:-1]
        suffix_bias = torch.zeros_like(suffix, dtype=bias.dtype).masked_fill(
            suffix > positions[:, None], -torch.inf)
        ids = torch.cat((ids, suffix.clamp_max(length - 1)), -1)
        if self.compact_indices:
            if length >= 2**31:
                raise ValueError("QSA int32 indices require length < 2**31")
            ids = ids.int()
        return ids, torch.cat((bias, suffix_bias), -1)

    def _pool(self, blocks):
        if self.reference_selection:
            return blocks.float().mean(2).to(blocks.dtype)
        return blocks.mean(2)

    def _append_index(self, ik, cos, sin, cache, start):
        keys = ik[:, :0]
        if start:
            keys, pending, old_cos, old_sin = cache.hybrid[self.layer_idx]
            if pending.size(1) or not getattr(cache, "qsa_paged_cache", False):
                ik = torch.cat((pending, ik), 1)
                cos, sin = torch.cat((old_cos, cos), 1), torch.cat((old_sin, sin), 1)
        complete = ik.size(1) // self.group * self.group
        if complete:
            groups = ik[:, :complete].reshape(ik.size(0), -1, self.group, self.index_dim)
            pooled = self._pool(groups)
            new = self._rotate(self._index_norm(pooled).unsqueeze(2),
                                   cos[:, :complete:self.group], sin[:, :complete:self.group])
            if getattr(cache, "qsa_paged_cache", False):
                keys = cache.append_qsa_index(self.layer_idx, keys, new.squeeze(2))
            else:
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
        offsets = torch.arange(self.group, device=iq.device) if self.index_reuse else None
        for offset in range(0, iq.size(1), chunk_size):
            sl = slice(offset, offset + chunk_size)
            yield self._select_compact(iq[:, sl], keys, first, starts[:, sl], tail[:, sl],
                                       positions[sl], end, offsets)

    def _aligned_mask(self, iq, ik, cos, sin, pos):
        """Contiguous sequences need neither per-token group IDs nor scatter pooling."""
        b, t, d = ik.shape
        n = t // self.group
        pooled = self._pool(ik.reshape(b, n, self.group, d))
        keys = self._rotate(self._index_norm(pooled).unsqueeze(2),
                                cos[:, ::self.group], sin[:, ::self.group]).squeeze(2)
        first = pos[::self.group].unsqueeze(0)
        tail = ((pos + 1) // self.group * self.group).unsqueeze(0)
        scores, ids = self._rank(iq, keys, first, pos.new_zeros(1, 1), tail)
        return self._group_mask(iq, scores, ids, tail, pos)

    def _cached_mask(self, iq, keys, start):
        end = start + iq.size(1)
        pos = torch.arange(end, device=iq.device)
        first = torch.arange(keys.size(1), device=iq.device)[None] * self.group
        tail = ((pos[start:] + 1) // self.group * self.group)[None]
        scores, ids = self._rank(iq, keys, first, pos.new_zeros(1, 1), tail)
        return self._group_mask(iq, scores, ids, tail, pos, cached=True)

    def _group_mask(self, iq, scores, ids, tail, pos, *, cached=False):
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
        if cached:
            mask = F.pad(mask, (0, pos.numel() - mask.size(-1)), value=-torch.inf)
        unfinished = (pos >= tail.unsqueeze(-1)) & (pos <= pos[-iq.size(1):, None])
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

    @staticmethod
    def _merge_tiles(parts):
        for i in range(0, len(parts), 4):
            ids, bias = zip(*parts[i:i + 4])
            yield torch.cat(ids, 1), torch.cat(bias, 1)

    def _attend_selected(self, query, keys, values, ids, bias, tile=None):
        batch = torch.arange(query.size(0), device=query.device)[:, None, None]
        if self.force_compact:
            # Unlike the direct Triton loads, advanced indexing cannot mask
            # its reads. Route padding to a live position before gathering:
            # a -inf bias alone cannot isolate a NaN in another document.
            live = ids.gather(-1, bias.argmax(-1, keepdim=True))
            ids = torch.where(bias.isneginf(), live, ids)
        if tile is None or ids.size(1) <= tile:
            k, v = keys[batch, ids], values[batch, ids]
        else:
            # Preserve per-tile scatter gradients for repeated KV indices.
            slices = ids.split(tile, 1)
            k = torch.cat([keys[batch, part] for part in slices], 1)
            v = torch.cat([values[batch, part] for part in slices], 1)
        if self.qsa_backend == "compact" and query.device.type == "cpu" and self.n_head != self.n_kv_head:
            # CPU SDPA dispatch differs between 4D and 5D BF16 inputs. Keep
            # grouped query rows in the same 5D math path as the explicit
            # reference, without repeating selected K/V for each query head.
            return F.scaled_dot_product_attention(
                query.unflatten(2, (self.n_kv_head, -1)), k.transpose(2, 3), v.transpose(2, 3),
                attn_mask=bias[:, :, None, None].to(query.dtype),
            ).flatten(2, 3)
        return F.scaled_dot_product_attention(
            query.unsqueeze(-2), k.transpose(2, 3), v.transpose(2, 3),
            enable_gqa=self.n_head != self.n_kv_head, attn_mask=bias[:, :, None, None].to(query.dtype)
        ).squeeze(-2)

    def _fused_attention(self, q, k, v, parts):
        # Only the compact routing metadata is concatenated. Each backward
        # allocates and reduces dK/dV once for the entire query sequence.
        ids, bias = zip(*parts)
        ids = ids[0] if len(ids) == 1 else torch.cat(ids, 1)
        bias = bias[0] if len(bias) == 1 else torch.cat(bias, 1)
        if self.qsa_backend == "flashinfer":
            from .flashinfer_qsa import sparse_forward
            if (self.training or torch.is_grad_enabled() or not q.is_cuda
                    or q.dtype != torch.bfloat16
                    or torch.are_deterministic_algorithms_enabled()):
                raise ValueError("FlashInfer QSA requires CUDA BF16 eval without gradients or strict replay")
            return sparse_forward(q, k, v, ids, bias)
        if not q.is_cuda:
            raise ValueError("Triton QSA requires CUDA")
        try:
            from .qsa_triton import triton_attention
        except ImportError as exc:
            raise RuntimeError("Triton QSA requires Triton (tested with 3.5.1)") from exc
        return triton_attention(q, k, v, ids, bias, block=self.block_layout)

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
        compact = self.force_compact or (self.qsa_backend == "legacy" and (
            kv_cache is not None or (k.size(1) > 2 * self.budget and not whole)))
        if compact:
            selected = min(k.size(1), self.budget + self.group - 1)
            chunk = max(1, min(64, 4194304 // (b * self.n_head * self.head_dim * selected)))
            if kv_cache is not None:
                parts = self._cached_parts(iq, keys, start, chunk)
            else:
                parts = self._mask(iq, ik, cos, sin, document_mask, compact=True, chunk_size=chunk)
            if self.qsa_backend in ("triton", "triton-block", "flashinfer"):
                y = self._fused_attention(q, k, v, parts)
                self.last_qsa_backend = self.qsa_backend
                return self.c_proj(y.reshape(b, t, -1) * self.gate(x).sigmoid())
            output_dtype = q.dtype
            grouped_cpu_bf16 = (self.qsa_backend == "compact" and q.device.type == "cpu"
                                and q.dtype == torch.bfloat16 and self.n_head != self.n_kv_head)
            if grouped_cpu_bf16:
                # The grouped SDPA math path reduces K/V gradients in FP32.
                # Keep the selected gather outside SDPA in the same precision,
                # so repeated keys do not round before the backward scatter.
                q, k, v = q.float(), k.float(), v.float()
            output = []
            # Aggregate four independent query tiles per SDPA dispatch.
            # Cap the workspace and retain the original path for strict replay.
            merge = (kv_cache is None and x.is_cuda and x.dtype == torch.bfloat16 and chunk < t <= 4096
                     and not torch.are_deterministic_algorithms_enabled())
            tile = chunk if merge else None
            if merge:
                parts = self._merge_tiles(parts)
                chunk *= 4
            for query, (ids, bias) in zip(q.split(chunk, 1), parts):
                if grouped_cpu_bf16:
                    bias = bias.to(output_dtype)
                output.append(self._attend_selected(query, k, v, ids, bias, tile))
            self.last_qsa_backend = "compact"
            y = torch.cat(output, 1).to(output_dtype)
            return self.c_proj(y.reshape(b, t, -1) * self.gate(x).sigmoid())
        mask = (self._mask(iq, ik, cos, sin, document_mask) if kv_cache is None
                else self._cached_mask(iq, keys, start)).to(q.dtype)
        if self.qsa_backend == "reference" and q.device.type == "cpu" and self.n_head != self.n_kv_head:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2).unflatten(1, (self.n_kv_head, -1)),
                k.transpose(1, 2).unsqueeze(2), v.transpose(1, 2).unsqueeze(2),
                attn_mask=mask[:, None, None],
            ).flatten(1, 2)
        else:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), attn_mask=mask[:, None],
                                               enable_gqa=self.n_head != self.n_kv_head)
        self.last_qsa_backend = "reference"
        return self.c_proj(y.transpose(1, 2).reshape(b, t, -1) * self.gate(x).sigmoid())
