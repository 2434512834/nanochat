"""Multi-head latent attention with a shared rotary key and optional latent KV cache."""
import torch
import torch.nn.functional as F

from .dense import AttentionBase, Linear, apply_rotary_emb


class MultiHeadLatentAttention(AttentionBase):
    def __init__(self, config, layer_idx):
        super().__init__()
        self._init_projections(config, layer_idx)

    def _init_projections(self, config, layer_idx):
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        width = config.n_embd
        self.n_head = config.n_head
        self.head_dim = width // self.n_head
        # Use the highest-frequency pairs of the model's rotary table.
        self.rope_dim = 2 * max(1, self.head_dim // 4)
        self.content_dim = self.head_dim - self.rope_dim
        self.q_down = Linear(width, width // 2, bias=False)
        self.q_up = Linear(width // 2, width, bias=False)
        self.kv_down = Linear(width, width // 4, bias=False)
        self.kv_up = Linear(width // 4, self.n_head * (self.content_dim + self.head_dim), bias=False)
        self.k_rope = Linear(width, self.rope_dim, bias=False)
        self.c_proj = Linear(width, width, bias=False)

    def _latent(self, x, cos_sin):
        shape = (*x.shape[:2], self.n_head, -1)
        q_latent = self.q_down(x)
        kv_latent = self.kv_down(x)
        q = self.q_up(F.rms_norm(q_latent, (q_latent.size(-1),), eps=1e-6)).view(shape)
        latent = F.rms_norm(kv_latent, (kv_latent.size(-1),), eps=1e-6)
        qc, qr = q.split((self.content_dim, self.rope_dim), dim=-1)
        cos, sin = (table[..., :self.rope_dim // 2] for table in cos_sin)
        qr = apply_rotary_emb(qr, cos, sin)
        kr = apply_rotary_emb(self.k_rope(x).unsqueeze(2), cos, sin)
        return qc, qr, latent, kr

    def project(self, x, cos_sin):
        qc, qr, latent, kr = self._latent(x, cos_sin)
        kv = self.kv_up(latent).view(*x.shape[:2], self.n_head, -1)
        kc, v = kv.split((self.content_dim, self.head_dim), dim=-1)
        q = torch.cat((qc, qr), dim=-1)
        k = torch.cat((kc, kr.expand_as(qr)), dim=-1)
        return q, k, v

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, _store_only=False):
        if kv_cache is None or not kv_cache.latent:
            return super().forward(x, cos_sin, window_size, kv_cache, attention_backend,
                                   document_mask, _validated_pos=_validated_pos, _store_only=_store_only)
        offset = kv_cache.get_pos() if _validated_pos is None else _validated_pos
        end = offset + x.size(1)
        left = window_size[0]
        start = max(0, offset-left) if left >= 0 else 0
        qc, qr, latent, kr = self._latent(x, cos_sin)
        memory, rotary = kv_cache.get_layer_cache(self.layer_idx)
        memory[:, offset:end, 0].copy_(latent)
        rotary[:, offset:end].copy_(kr)
        if _store_only:
            return None
        # Absorb W_k into Q and apply W_v only after summing latent vectors.
        wk, wv = self.kv_up.weight.to(x.dtype).view(self.n_head, -1, latent.size(-1)).split(
            (self.content_dim, self.head_dim), 1)
        query = torch.cat((torch.einsum("bthd,hdl->bthl", qc, wk), qr), -1)
        values = memory[:, start:end].transpose(1, 2)
        keys = torch.cat((values, rotary[:, start:end].transpose(1, 2)), -1)
        mask = None
        causal = offset == 0 and (left < 0 or left >= end - 1)
        if x.size(1) > 1 and not causal:
            # Compare absolute positions without a query-by-key int64 distance matrix.
            rows = torch.arange(offset, end, device=x.device)[:, None]
            cols = torch.arange(start, end, device=x.device)
            mask = cols <= rows
            if 0 <= left < end - start - 1:
                mask &= cols >= rows - left
        result = F.scaled_dot_product_attention(query.transpose(1, 2), keys, values,
                                                attn_mask=mask, is_causal=causal, scale=self.head_dim ** -0.5)
        y = torch.einsum("bhtl,hdl->bthd", result, wv).reshape_as(x)
        return self.c_proj(y)
