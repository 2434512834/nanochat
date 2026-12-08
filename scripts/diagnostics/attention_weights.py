"""Inspect full-prompt attention probabilities for a model layer."""

import math

import torch

from nanochat.model.flash_attention import _window_mask
from nanochat.model.gpt_components import apply_rotary_emb


def attention_probabilities(module, x, cos_sin):
    batch_size, num_tokens, _ = x.shape
    if module.qkv_fusion:
        q, k, _ = module.c_qkv(x).split(
            (module.q_dim, module.kv_dim, module.kv_dim), dim=-1,
        )
    else:
        q = module.c_q(x)
        k = module.c_k(x)
    q = q.view(batch_size, num_tokens, module.n_head, module.head_dim)
    k = k.view(batch_size, num_tokens, module.n_kv_head, module.head_dim)
    if module.q_norm is not None:
        q = module.q_norm(q)
        k = module.k_norm(k)
    q = apply_rotary_emb(q, *cos_sin).transpose(1, 2).float()
    k = apply_rotary_emb(k, *cos_sin).transpose(1, 2).float()
    k = k.repeat_interleave(module.n_head // module.n_kv_head, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(module.head_dim)
    positions = torch.arange(num_tokens, device=x.device)
    visible = _window_mask(
        positions, positions, causal=True, window_size=module.window_size,
        global_tokens=module.global_attention_tokens,
    )
    return scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
