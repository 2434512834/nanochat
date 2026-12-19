"""Multi-head latent attention with a shared rotary key and expanded KV cache."""
import torch
import torch.nn.functional as F

from nanochat.attention_common import AttentionBase, Linear, apply_rotary_emb


class MultiHeadLatentAttention(AttentionBase):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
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

    def project(self, x, cos_sin):
        shape = (*x.shape[:2], self.n_head, -1)
        q_latent = self.q_down(x)
        kv_latent = self.kv_down(x)
        q = self.q_up(F.rms_norm(q_latent, (q_latent.size(-1),))).view(shape)
        kv = self.kv_up(F.rms_norm(kv_latent, (kv_latent.size(-1),))).view(shape)
        qc, qr = q.split((self.content_dim, self.rope_dim), dim=-1)
        kc, v = kv.split((self.content_dim, self.head_dim), dim=-1)
        cos, sin = (table[..., :self.rope_dim // 2] for table in cos_sin)
        qr = apply_rotary_emb(qr, cos, sin)
        kr = apply_rotary_emb(self.k_rope(x).unsqueeze(2), cos, sin)
        q = torch.cat((qc, qr), dim=-1)
        k = torch.cat((kc, kr.expand_as(qr)), dim=-1)
        return q, k, v
