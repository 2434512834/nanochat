"""Projection and attention operations shared by dense and latent attention."""
import torch
from torch import nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn
from nanochat.attention.fa2_train import packed_fa2, segmented_fa2
from nanochat.training_routes.rotary import yarn_gain


class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def apply_rotary_emb(x, cos, sin):
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class AttentionBase(nn.Module):
    fa2_mode = "full"
    fa2_chunk_size = 256

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, _observe_qk=None):
        dropout_p = self.attention_dropout if self.training and kv_cache is None else 0.0
        B, T, _ = x.shape
        if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
            q, k, v = self.compiled_projection(self, x, cos_sin)
        else:
            q, k, v = self.project(x, cos_sin)
        if _observe_qk is not None:
            _observe_qk(q, k)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None and attention_backend is not None and attention_backend.name == "fa2" and document_mask is not None:
            y = packed_fa2(q, k, v, document_mask, window_size, dropout_p,
                           deterministic=getattr(self, "fa2_deterministic", False))
        elif kv_cache is None and self.training and self.fa2_mode != "full":
            if document_mask is not None or attention_backend.name != "fa2":
                raise ValueError("Segmented FA2 needs continuous FA2 input")
            y = segmented_fa2(q, k, v, self.fa2_mode, self.fa2_chunk_size, dropout_p)
        elif kv_cache is None:
            # Training: causal attention with optional sliding window
            y = flash_attn.flash_attn_func(
                q, k, v, causal=True, window_size=window_size, backend=attention_backend,
                _document_mask=document_mask, dropout_p=dropout_p,
            )
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
                backend=attention_backend,
                _validated_pos=_validated_pos,
            )

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        return self.project_output(x, y)

    def project_output(self, x, y):
        return self.c_proj(y)


class CausalSelfAttention(AttentionBase):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.attention_head_dim
        if config.position is not None:
            self.rotary_dim = int(self.head_dim * config.position.partial_rotary_factor)
        self.rotary_gain = yarn_gain(config)
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_head * self.head_dim, self.n_embd, bias=False)

    def project(self, x, cos_sin):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D), the FlashAttention layout.
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        rotary = getattr(self, "rotary_dim", self.head_dim)
        if rotary == self.head_dim:
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        else:
            cos, sin = cos[..., :rotary // 2], sin[..., :rotary // 2]
            q = torch.cat((apply_rotary_emb(q[..., :rotary], cos, sin), q[..., rotary:]), -1)
            k = torch.cat((apply_rotary_emb(k[..., :rotary], cos, sin), k[..., rotary:]), -1)
        q, k = F.rms_norm(q, (self.head_dim,)), F.rms_norm(k, (self.head_dim,)) # QK norm
        q = q * (1.2 * self.rotary_gain)
        k = k * (1.2 * self.rotary_gain)

        return q, k, v
