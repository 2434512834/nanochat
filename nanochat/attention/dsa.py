"""Sparse attention with a learned top-k index shared across query heads."""
from functools import partial

import torch
import torch.nn.functional as F

from nanochat.attention_common import CausalSelfAttention, Linear
from nanochat.training_routes.recompute import recompute


class DeepSeekSparseAttention(CausalSelfAttention):
    """Select keys after projection, including during cached decoding."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.top_k = config.dsa_top_k or config.sparse_budget
        self.reuse = config.attention_variant == "gated-dsa+indexcache" and layer_idx % 2 == 1
        if self.reuse:
            return
        self.index_heads = min(4, self.n_head)
        self.index_dim = min(32, self.head_dim)
        self.index_q = Linear(config.n_embd, self.index_heads * self.index_dim, bias=False)
        self.index_k = Linear(self.head_dim, self.index_dim, bias=False)
        self.index_weight = Linear(config.n_embd, self.index_heads, bias=False)

    def _scores(self, iq, ik, weights, visible):
        # One shared key per token, with query-dependent mixing of index heads.
        dots = torch.einsum("bthd,bsd->bths", iq, ik) * self.index_dim ** -0.5
        scores = (dots.relu() * weights.unsqueeze(-1)).sum(2).float()
        return scores.masked_fill(~visible, -torch.inf)

    def _select(self, iq, ik, weights, visible):
        scores = self._scores(iq, ik, weights, visible)
        # Stable ties ensure future padding cannot change earlier selections.
        ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :self.top_k]
        selected = scores.gather(-1, ids)
        return ids, selected

    def _attend(self, q, k, v, iq, ik, weights, visible):
        return self._gather(q, k, v, *self._select(iq, ik, weights, visible))

    def _gather(self, q, k, v, ids, selected):
        batch = torch.arange(q.size(0), device=q.device)[:, None, None]
        keys = k[batch, ids].transpose(2, 3)
        values = v[batch, ids].transpose(2, 3)
        # Straight-through estimator for the discrete index. Forward logits
        # use the projected queries and keys without an index bias.
        valid = selected.isfinite()
        proxy = selected.masked_fill(~valid, 0)
        bias = (proxy - proxy.detach()).masked_fill(~valid, -torch.inf).to(q.dtype)
        return F.scaled_dot_product_attention(
            q.unsqueeze(-2), keys, values, attn_mask=bias[:, :, None, None, :]
        ).squeeze(-2)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, shared=None):
        b, t, width = x.shape
        q, k, v = self.project(x, cos_sin)
        offset = 0
        if kv_cache is not None:
            offset = kv_cache.get_pos() if _validated_pos is None else _validated_pos
            kc, vc = kv_cache.get_layer_cache(self.layer_idx)
            end = offset + t
            kc[:, offset:end, :k.size(2)].copy_(k)
            vc[:, offset:end, :v.size(2)].copy_(v)
            k, v = kc[:, :end, :k.size(2)], vc[:, :end, :v.size(2)]

        if not self.reuse:
            iq = self.index_q(x).view(b, t, self.index_heads, self.index_dim)
            ik = self.index_k(k.mean(dim=2))
            weights = self.index_weight(x)
            if shared is not None:
                shared.clear()
        cols = torch.arange(k.size(1), device=x.device)
        outputs = []
        # Bound gathered K/V temporaries and recompute them during backward.
        chunk = max(1, min(64, 4194304 // (b * width * min(self.top_k, k.size(1)))))
        attend = self._attend
        if self.training and torch.is_grad_enabled() and kv_cache is None:
            attend = partial(recompute, self._attend)
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            rows = cols[offset + start:offset + stop, None]
            visible = cols <= rows
            if window_size[0] >= 0:
                visible = visible & (cols >= rows - window_size[0])
            if isinstance(document_mask, tuple):
                _, segments, _ = document_mask
                visible = visible & (segments[:, start:stop, None] == segments[:, None, :])
            elif document_mask is not None:
                visible = visible & document_mask[:, 0, start:stop]
            if not self.reuse and getattr(self, "observer", None) is not None:
                self.observer(self, x[:, start:stop], q[:, start:stop], k, visible)
            if shared is None:
                out = attend(q[:, start:stop], k, v, iq[:, start:stop], ik, weights[:, start:stop], visible)
            else:
                if not self.reuse:
                    shared[start] = self._select(iq[:, start:stop], ik, weights[:, start:stop], visible)
                out = self._gather(q[:, start:stop], k, v, *shared[start])
            outputs.append(out)
        y = torch.cat(outputs, dim=1).reshape(b, t, width)
        if hasattr(self, "output_gate"):
            y = y * self.output_gate(x).sigmoid()
        return self.c_proj(y)
