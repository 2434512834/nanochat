"""Same-forward KV sharing."""
import torch
from torch import nn
import torch.nn.functional as F

from .config import gemma_global
from .dense import Linear, apply_rotary_emb
from .reference import append_kv, masked_attention


def source_layer(config, layer_idx):
    """Choose KV by layer type, never by numerical equality of window lengths."""
    split = config.n_layer // 2
    if layer_idx < split:
        return layer_idx
    if config.attention_variant == "yoco":
        return split
    global_layer = gemma_global(layer_idx, config.n_layer)
    return next(i for i in reversed(range(split)) if gemma_global(i, config.n_layer) == global_layer)


class SharedKVAttention(nn.Module):
    """Only source layers project and publish KV. Readers train through that graph."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.source = source_layer(config, layer_idx)
        self.owns_kv = self.source == layer_idx
        self.head_dim = config.attention_head_dim
        self.n_head = config.n_head
        self.c_q = Linear(config.n_embd, config.n_embd, bias=False)
        if self.owns_kv:
            self.c_k = Linear(config.n_embd, config.n_embd, bias=False)
            self.c_v = Linear(config.n_embd, config.n_embd, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)

    def _rotate(self, x, cos_sin):
        heads = x.unflatten(-1, (self.n_head, self.head_dim))
        return F.rms_norm(apply_rotary_emb(heads, *cos_sin), (self.head_dim,), eps=1e-6) * 1.2

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, shared):
        offset = 0 if kv_cache is None else (
            kv_cache.get_pos() if _validated_pos is None else _validated_pos
        )
        q = self._rotate(self.c_q(x), cos_sin)
        if self.owns_kv:
            k = self._rotate(self.c_k(x), cos_sin)
            v = self.c_v(x).view_as(q)
            shared[self.source] = append_kv(self.layer_idx, kv_cache, k, v, offset)
        k, v = shared[self.source]
        left = window_size[0]
        first = max(0, offset - left) if left >= 0 else 0
        cols = torch.arange(first, k.size(1), device=x.device)
        rows = cols[-x.size(1):, None]
        visible = cols <= rows
        if left >= 0:
            visible = visible & (cols >= rows - left)
        if isinstance(document_mask, tuple):
            segments = document_mask[1]
            visible = visible & (segments[:, :, None] == segments[:, None, :])
        elif document_mask is not None:
            visible = document_mask[:, 0]
        else:
            visible = visible[None]
        y = masked_attention(q, k[:, first:], v[:, first:], visible)
        return self.c_proj(y.reshape_as(x))
