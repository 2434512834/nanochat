"""Scaled experimental attention components. Vendor mappings live in attention/__init__.py."""
from dataclasses import replace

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


class GatedMLA(MultiHeadLatentAttention):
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
