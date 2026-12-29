"""Sparse attention with a learned top-k index shared across query heads."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


from .dense import CausalSelfAttention, Linear
from .mla import MultiHeadLatentAttention
from .selection import stable_indices

_MAX_QUERY_CHUNK = 64
_MAX_FULL_SEQUENCE_LENGTH = 4096


class DeepSeekSparseAttention(CausalSelfAttention):
    """Select keys after projection, including during cached decoding."""

    def __init__(self, config, layer_idx):
        if config.latent_dsa:
            torch.nn.Module.__init__(self)
            MultiHeadLatentAttention._init_projections(self, config, layer_idx)
            self.n_embd, self.n_kv_head = config.n_embd, config.n_kv_head
        else:
            super().__init__(config, layer_idx)
        self.latent_projection = config.latent_dsa
        self.score_gap = config.dsa_score_gap
        self.dsa_backward = config.dsa_backward
        self.top_k = config.dsa_top_k or config.sparse_budget
        self.refresh_threshold = config.index_refresh_threshold
        self.reuse = config.attention_variant == "gated-dsa+indexcache" and layer_idx % 2 == 1
        if config.dsa_index_pattern:
            self.reuse = config.dsa_index_pattern[layer_idx] == "S"
        self.selector_heads = config.dsa_index_heads or min(4, self.n_head)
        if self.reuse:
            return
        self.index_heads = self.selector_heads
        self.index_dim = config.dsa_index_dim or min(32, self.head_dim)
        self.index_q = Linear(config.n_embd, self.index_heads * self.index_dim, bias=False)
        self.index_k = Linear(self.head_dim, self.index_dim, bias=False)
        self.index_weight = Linear(config.n_embd, self.index_heads, bias=False)

    _latent = MultiHeadLatentAttention._latent

    def project(self, x, cos_sin):
        if self.latent_projection:
            return MultiHeadLatentAttention.project(self, x, cos_sin)
        return super().project(x, cos_sin)

    def _scores(self, iq, ik, weights, visible):
        # One shared key per token, with query-dependent mixing of index heads.
        dots = torch.einsum("bthd,bsd->bths", iq, ik) * self.index_dim ** -0.5
        scores = (dots.relu() * weights.unsqueeze(-1)).sum(2).float()
        return scores.masked_fill(~visible, -torch.inf)

    def prune(self, scores):
        if self.score_gap is None:
            return scores
        cutoff = scores.amax(-1, keepdim=True) - self.score_gap
        return scores.masked_fill(scores < cutoff, -torch.inf)

    def _select(self, iq, ik, weights, visible):
        ids, scores = self._candidates(iq, ik, weights, visible)
        return ids, self._selection_scores(scores, visible=visible)

    def _selection_scores(self, scores, *, visible=None, count=None):
        """Apply the same pruning and straight-through policy to tiled selections."""
        scores = self.prune(scores)
        if getattr(self, "kl_only_indexer", False):
            scores = scores.detach()
        elif self.dsa_backward == "visible" and scores.requires_grad:
            # The selector only permutes a row when every visible key survives.
            # Keep zero gradients connected for optimizers and rank collectives.
            if count is None:
                count = visible.sum(-1, keepdim=True, dtype=torch.int32)
            kept = self.top_k if self.score_gap is None else scores.isfinite().sum(
                -1, keepdim=True, dtype=torch.int32)
            scores = torch.where(count > kept, scores, scores.detach())
        return scores

    def _candidates(self, iq, ik, weights, visible):
        if (getattr(self, "fast_full", True) and getattr(self, "full_sequence_backend", None)
                and iq.is_cuda and iq.dtype == ik.dtype == weights.dtype == torch.bfloat16
                and iq.shape[2:] == (4, 32) and iq.size(1) == ik.size(1)
                and self.top_k in (32, 64, 128) and self.top_k <= iq.size(1) <= 4096
                and not torch.are_deterministic_algorithms_enabled()):
            from .sparse_cuda import SelectDSA
            return SelectDSA.apply(iq.contiguous(), ik.contiguous(), weights.contiguous(), visible, self.top_k,
                                   self.training and getattr(self, "compact_selector", False))
        scores = self._scores(iq, ik, weights, visible)
        # Stable ties ensure future padding cannot change earlier selections.
        ids = stable_indices(scores, self.top_k)
        # Gather and scatter save their indices for backward. A sliced argsort
        # would keep the entire B x T x T permutation alive at every layer.
        # Leave small query chunks alone, including the square first chunk.
        if (self.training and scores.requires_grad and getattr(self, "full_sequence_backend", None)
                and _MAX_QUERY_CHUNK < iq.size(1) == ik.size(1)):
            ids = ids.contiguous()
        selected = scores.gather(-1, ids)
        return ids, selected

    def _refresh(self, x, k, visible, prior, indexer, cached):
        # Only re-score rows whose representations have drifted. The adjacent
        # layer shares the original selector parameters, never its projected KV.
        drift = F.cosine_similarity(x.float(), prior.float(), dim=-1) < self.refresh_threshold
        batch, token = drift.nonzero(as_tuple=True)
        if batch.numel() == 0:
            return cached
        rows = x[batch, token]
        iq = indexer.index_q(rows).view(-1, indexer.index_heads, indexer.index_dim)
        ik = indexer.index_k(k.mean(2))
        weights = indexer.index_weight(rows)
        valid = visible.expand(x.size(0), -1, -1)[batch, token]
        # Group by source batch to avoid copying a full key matrix per query.
        ids, scores = (part.clone() for part in cached)
        for b in range(x.size(0)):
            take = batch == b
            new = indexer._select(iq[take][None], ik[b:b+1], weights[take][None], valid[take][None])
            ids[b, token[take]], scores[b, token[take]] = new[0][0], new[1][0]
        return ids, scores

    def _attend(self, q, k, v, iq, ik, weights, visible):
        return self._gather(q, k, v, *self._select(iq, ik, weights, visible))

    def use_full_sequence(self, batch, length):
        """Bound score/mask allocations for uncached DSA, including wider index layouts."""
        return (bool(getattr(self, "full_sequence_backend", None)) and length <= _MAX_FULL_SEQUENCE_LENGTH
                and batch * length * length * self.selector_heads <= 64 * 1024 * 1024)

    @staticmethod
    def _selected_bias(selected, dtype):
        # Only the backward pass needs the straight-through score surrogate.
        valid = selected.isfinite()
        if not selected.requires_grad:
            return torch.zeros_like(selected, dtype=dtype).masked_fill_(~valid, -torch.inf)
        proxy = selected.masked_fill(~valid, 0)
        return (proxy - proxy.detach()).masked_fill(~valid, -torch.inf).to(dtype)

    def _gather(self, q, k, v, ids, selected):
        batch = torch.arange(q.size(0), device=q.device)[:, None, None]
        keys = k[batch, ids].transpose(2, 3)
        values = v[batch, ids].transpose(2, 3)
        bias = self._selected_bias(selected, q.dtype)
        return F.scaled_dot_product_attention(
            q.unsqueeze(-2), keys, values, scale=self.head_dim ** -0.5, attn_mask=bias[:, :, None, None, :]
        ).squeeze(-2)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, shared=None, _store_only=False):
        b, t, _ = x.shape
        offset = 0
        if kv_cache is not None:
            offset = kv_cache.get_pos() if _validated_pos is None else _validated_pos
            end = offset + t
            # Top-k may include masked padding slots. Exclude expired KV before
            # projection and gather, then score in window-relative coordinates.
            first = max(0, offset - window_size[0]) if window_size[0] >= 0 else 0
        if kv_cache is not None and kv_cache.latent:
            qc, qr, latent, kr = self._latent(x, cos_sin)
            memory, rotary = kv_cache.get_layer_cache(self.layer_idx)
            memory[:, offset:end, 0].copy_(latent)
            rotary[:, offset:end].copy_(kr)
            wk, wv = self.kv_up.weight.to(qc.dtype).view(self.n_head, -1, latent.size(-1)).split(
                (self.content_dim, self.head_dim), dim=1)
            if not self.reuse:
                # Build the index from projected keys just as in the expanded
                # path. Only expand the newly appended tokens, keeping the
                # stored history compressed and reusing its committed index.
                projected = self.kv_up(latent).view(b, t, self.n_head, -1)
                keys = torch.cat((projected[..., :self.content_dim], kr.expand_as(qr)), -1)
                new_index = self.index_k(keys.mean(dim=2))
                ik = torch.cat((kv_cache.hybrid[self.layer_idx][0][:, first:], new_index), 1) if offset else new_index
                # Preserve absolute index layout for prefix copies and batching.
                kv_cache.pending_hybrid[self.layer_idx] = (F.pad(ik, (0, 0, first, 0)) if first else ik,)
            if _store_only:
                return None
            q = torch.cat((torch.einsum("bthd,hdl->bthl", qc, wk), qr), -1)
            k = torch.cat((memory[:, first:end], rotary[:, first:end]), -1)
            v = memory[:, first:end]
        else:
            if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
                q, k, v = self.compiled_projection(self, x, cos_sin)
            else:
                q, k, v = self.project(x, cos_sin)
        if kv_cache is not None and not kv_cache.latent:
            kc, vc = kv_cache.get_layer_cache(self.layer_idx)
            kc[:, offset:end, :k.size(2)].copy_(k)
            vc[:, offset:end, :v.size(2)].copy_(v)
            if _store_only:
                return None
            k, v = kc[:, first:end, :k.size(2)], vc[:, first:end, :v.size(2)]
        if kv_cache is not None:
            offset -= first

        if not self.reuse:
            iq = self.index_q(x).view(b, t, self.index_heads, self.index_dim)
            if kv_cache is None or not kv_cache.latent:
                ik = self.index_k(k.mean(dim=2))
            weights = self.index_weight(x)
            # For complete support the index only permutes keys. Its straight-through
            # bias would inject an unrelated gradient into both x and projected K.
            # Decide before chunking so longer sequences retain the original STE.
            if (getattr(self, "exact_short_backward", False) and self.score_gap is None
                    and k.size(1) <= self.top_k):
                if getattr(self, "exact_short_optimizer", False):
                    # Keep the mathematical zero gradient visible to the optimizer.
                    inactive = torch.zeros((), dtype=torch.bool, device=iq.device)
                    iq, ik, weights = (torch.where(inactive, value, value.detach())
                                       for value in (iq, ik, weights))
                else:
                    iq, ik, weights = iq.detach(), ik.detach(), weights.detach()
            if shared is not None:
                shared.clear()
                if self.refresh_threshold is not None:
                    shared["source"] = (x.detach(), self)
        indexed = getattr(self, "indexed_training", None)
        if indexed is not None and self.training and kv_cache is None:
            if (self.reuse or shared is not None or self.latent_projection
                    or getattr(self, "observer", None) is not None or getattr(self, "dense_warmup", False)):
                raise ValueError("Indexed DSA training requires an independent, active selector")
            attended = indexed(self, q, k, v, iq, ik, weights, window_size[0], document_mask)
            return self._project_attended(x, attended)
        reuse_selection = (kv_cache is not None and self.reuse and self.refresh_threshold is None
                           and not getattr(self, "dense_warmup", False))
        cols = None if reuse_selection else torch.arange(k.size(1), device=x.device)
        outputs = []
        # Bound gathered K/V temporaries during attention.
        kv_width = max(k.size(2) * k.size(3), v.size(2) * v.size(3))
        gather_chunk = max(1, min(_MAX_QUERY_CHUNK, 4194304 // (b * kv_width * min(self.top_k, k.size(1)))))
        full = kv_cache is None and self.use_full_sequence(b, t)
        if shared is not None and self.latent_projection:
            full = False
        chunk = t if full else gather_chunk
        # A shared dynamic selector can remain whole under its score workspace
        # cap, but it cannot use the dense-mask attention implementation.
        full_attention = full and (shared is None or self.refresh_threshold is None)
        recompute_chunks = (kv_cache is None and t > _MAX_FULL_SEQUENCE_LENGTH
                            and self.training and torch.is_grad_enabled())
        attend = self._attend
        gather = self._gather
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            end = offset + stop
            if not reuse_selection:
                rows = cols[offset + start:end, None]
                visible = cols[:end] <= rows
                if window_size[0] >= 0:
                    visible = visible & (cols[:end] >= rows - window_size[0])
                if isinstance(document_mask, tuple):
                    _, segments, _ = document_mask
                    visible = visible & (segments[:, start:stop, None] == segments[:, None, :end])
                elif document_mask is not None:
                    visible = visible & document_mask[:, 0, start:stop, :end]
            if not self.reuse and getattr(self, "observer", None) is not None:
                self.observer(self, x[:, start:stop], q[:, start:stop], k[:, :end], visible)
            if getattr(self, "dense_warmup", False):
                # Absorbing W_k changes the physical Q/K width, not the
                # attention scale. Project summed latent values below as usual.
                out = F.scaled_dot_product_attention(
                    q[:, start:stop].transpose(1, 2), k[:, :end].transpose(1, 2), v[:, :end].transpose(1, 2),
                    attn_mask=visible.unsqueeze(-3),
                    scale=self.head_dim ** -0.5 if kv_cache is not None and kv_cache.latent else None,
                ).transpose(1, 2)
            elif full_attention:
                if self.reuse:
                    ids, scores = shared[start]
                else:
                    ids, scores = self._select(iq, ik, weights, visible)
                    if shared is not None:
                        shared[start] = (ids, scores)
                valid = scores.isfinite()
                proxy = scores.masked_fill(~valid, 0)
                bias = (proxy - proxy.detach()).masked_fill(~valid, -torch.inf)
                if (k.size(2) == 1 and getattr(self, "fast_full", True) and q.is_cuda
                        and q.dtype == torch.bfloat16 and q.size(2) <= 16 and q.size(3) == 64
                        and 16 <= ids.size(-1) <= 128 and not torch.are_deterministic_algorithms_enabled()):
                    from .sparse_cuda import IndexedMQA
                    outputs.append(IndexedMQA.apply(q.contiguous(), k.contiguous(), v.contiguous(),
                                                    ids.contiguous(), bias.to(q.dtype).contiguous()))
                    continue
                bias = bias.to(q.dtype)
                sparse_grad = (self.training and bias.requires_grad and getattr(self, "local_4060_kernels", False)
                               and q.dtype == torch.bfloat16 and q.shape[2:] == (8, 64)
                               and k.shape == q.shape and t == 2048 and ids.size(-1) == 64
                               and not torch.are_deterministic_algorithms_enabled())
                # Write into the fresh buffer to avoid a second full attention mask.
                mask = q.new_full((b, t, t), -torch.inf)
                mask.scatter_(-1, ids, bias.detach() if sparse_grad else bias)
                if k.size(2) == 1 and getattr(self, "fast_full", True):
                    # Matching head counts permits fused SDPA without copying shared KV.
                    k, v = k.expand_as(q), v.expand_as(q)
                # The gathered reference accumulates its small rows in FP32.
                # Fused BF16 masked attention can otherwise perturb Muon updates.
                if q.is_cuda and q.dtype == torch.bfloat16 and torch.are_deterministic_algorithms_enabled():
                    with torch.autocast(device_type="cuda", enabled=False):
                        out = F.scaled_dot_product_attention(
                            q.transpose(1, 2).float(), k.transpose(1, 2).float(),
                            v.transpose(1, 2).float(), attn_mask=mask[:, None].float(),
                        ).transpose(1, 2).to(q.dtype)
                else:
                    out = F.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        attn_mask=mask[:, None]).transpose(1, 2)
                if sparse_grad:
                    from .ada_train import SelectedBiasGradient
                    out = SelectedBiasGradient.apply(out, q.contiguous(), k.contiguous(), v.contiguous(),
                                                     ids.contiguous(), bias.contiguous())
            elif shared is None:
                args = (q[:, start:stop], k[:, :end], v[:, :end], iq[:, start:stop], ik[:, :end],
                        weights[:, start:stop], visible)
                if recompute_chunks:
                    # Do not retain all gathered K/V and selector intermediates for long training.
                    out = checkpoint(attend, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    out = attend(*args)
            else:
                if not self.reuse:
                    shared[start] = self._select(iq[:, start:stop], ik[:, :end], weights[:, start:stop], visible)
                elif self.refresh_threshold is not None:
                    prior, indexer = shared["source"]
                    shared[start] = self._refresh(x[:, start:stop], k[:, :end], visible,
                                                  prior[:, start:stop], indexer, shared[start])
                selected_ids, selected_scores = shared[start]
                query = q[:, start:stop]
                if query.size(1) <= gather_chunk:
                    out = gather(query, k, v, selected_ids, selected_scores)
                else:
                    out = torch.cat([
                        gather(query[:, left:left+gather_chunk], k, v,
                               selected_ids[:, left:left+gather_chunk], selected_scores[:, left:left+gather_chunk])
                        for left in range(0, query.size(1), gather_chunk)
                    ], dim=1)
            if kv_cache is not None and kv_cache.latent:
                out = torch.einsum("bthl,hdl->bthd", out, wv)
            outputs.append(out)
        attended = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        return self._project_attended(x, attended)

    def _project_attended(self, x, attended):
        y = attended.reshape_as(x)
        if hasattr(self, "output_gate"):
            y = y * self.output_gate(x).float().sigmoid().to(y.dtype)
        return self.c_proj(y)
