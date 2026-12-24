"""Scaled experimental attention components. Vendor mappings live in attention/__init__.py."""
from dataclasses import replace

import torch
import torch.nn.functional as F

from nanochat.attention_common import Linear
from nanochat.mla import MultiHeadLatentAttention
from .dsa import DeepSeekSparseAttention
from .gdn import GatedDeltaNet


class KimiDeltaAttention(GatedDeltaNet):
    """Moonshot AI KDA style: a separate forget rate for every key channel."""
    channel_decay = True


class GatedDeltaProduct(GatedDeltaNet):
    """Mistral GDP style: one convolution step and three delta updates per token."""
    updates = 3


class GatedOutput:
    def project_output(self, x, y):
        return self.c_proj(y * self.output_gate(x).sigmoid())


class GatedMLA(GatedOutput, MultiHeadLatentAttention):
    """Moonshot AI Kimi K3 style."""
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.output_gate = Linear(config.n_embd, config.n_embd, bias=False)


class GatedDSA(DeepSeekSparseAttention):
    """Tencent Hy4 and Moonshot AI Kimi K3.1 Pro style."""
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.output_gate = Linear(config.n_embd, config.n_embd, bias=False)


class SparseMQA(DeepSeekSparseAttention):
    """Mistral 5 style single KV head with nanochat's learned sparse selector."""
    def __init__(self, config, layer_idx):
        super().__init__(replace(config, n_kv_head=1), layer_idx)

    def _gather(self, q, k, v, ids, selected):
        # One shared KV head: use all query heads as rows of one matrix
        # product rather than broadcasting KV over heads.
        batch = torch.arange(q.size(0), device=q.device)[:, None, None]
        keys, values = k[batch, ids, 0], v[batch, ids, 0]
        valid = selected.isfinite()
        proxy = selected.masked_fill(~valid, 0)
        bias = (proxy - proxy.detach()).masked_fill(~valid, -torch.inf)
        return F.scaled_dot_product_attention(q, keys, values, attn_mask=bias[:, :, None].to(q.dtype))
