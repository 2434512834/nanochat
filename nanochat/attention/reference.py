"""Common causal layout for the portable attention experiments."""

import torch
import torch.nn.functional as F

from .dense import CausalSelfAttention


def causal_layout(x, offset, document_mask):
    """Return document-local key positions and the visible prefix per query."""
    batch, length = x.shape[:2]
    cols = torch.arange(offset + length, device=x.device)
    rows = cols[offset:]
    positions = cols.expand(batch, -1)
    if document_mask is None:
        return positions, (cols <= rows[:, None]).expand(batch, -1, -1)
    if isinstance(document_mask, tuple):
        _, segments, _ = document_mask
        visible = (segments[:, :, None] == segments[:, None, :]) & (cols <= rows[:, None])
    else:
        visible = document_mask[:, 0]
    # Reference layers receive full causal document masks. Recover local
    # offsets even when several disjoint documents reuse the same ID.
    return visible.sum(-1) - 1, visible


def append_kv(layer_idx, kv_cache, k, v, offset):
    if kv_cache is None:
        return k, v
    end = offset + k.size(1)
    keys, values = kv_cache.get_layer_cache(layer_idx)
    keys[:, offset:end].copy_(k)
    values[:, offset:end].copy_(v)
    return keys[:, :end], values[:, :end]


def masked_attention(q, k, v, visible):
    """FP32 accumulation for document and cached layouts, including CPU BF16."""
    result = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(),
        attn_mask=visible[:, None] if visible.ndim == 3 else visible,
        enable_gqa=q.size(2) != k.size(2),
    )
    return result.transpose(1, 2).to(q.dtype)


class ReferenceAttention(CausalSelfAttention):
    """Project once, expose only committed KV plus this chunk to the mechanism."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.block_size = config.attention_block_size
        self.budget = config.sparse_budget
        self.local_window = config.short_window or self.block_size

    def cached_context(self, x, k, v, offset):
        return k, v, *causal_layout(x, offset, None)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None):
        offset = 0 if kv_cache is None else (
            kv_cache.get_pos() if _validated_pos is None else _validated_pos
        )
        if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
            q, k, v = self.compiled_projection(self, x, cos_sin)
        else:
            q, k, v = self.project(x, cos_sin)
        k, v = append_kv(self.layer_idx, kv_cache, k, v, offset)
        if offset and document_mask is None:
            k, v, positions, visible = self.cached_context(x, k, v, offset)
        else:
            positions, visible = causal_layout(x, offset, document_mask)
        y = self.attend(x, q, k, v, positions, visible)
        return self.project_output(x, y.reshape_as(x).to(x.dtype))
