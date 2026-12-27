"""Layer assembly and cache transactions isolated from the stable GPT checkpoint ABI."""

from dataclasses import replace
import math

import torch
import torch.nn.functional as F

from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.qsa import QwenSparseAttention
from nanochat.engine import KVCache
from nanochat.gpt import GPT, MLP
from nanochat.training_routes.experts import SparseExperts

from .config import validate
from .position import LinearBiasAttention, TemperatureAttention, tables


class CappedExpert(MLP):
    """Sorted local dispatch preserves token order. Overflow gets no routed residual."""

    limit = None

    def forward(self, tokens):
        if self.training and self.limit is not None and len(tokens) > self.limit:
            return F.pad(super().forward(tokens[: self.limit]), (0, 0, 0, len(tokens) - self.limit))
        return super().forward(tokens)


class Routed(SparseExperts):
    def __init__(self, cfg, spec):
        super().__init__(cfg, CappedExpert)
        self.factor = spec.capacity_factor
        self.monitor = True
        self.grouped = False  # Local reference dispatch is mandatory for capacity accounting.
        if spec.shared:
            # One concatenated projection implements a sum of parallel equal-width FFNs.
            self.shared = MLP(replace(cfg, ffn_hidden_dim=spec.shared * spec.width))

    def capacity(self, tokens):
        return math.ceil(self.factor * tokens * self.k / self.total_experts) if self.factor else None

    def forward(self, x, report=False):
        if self.training and self.factor:
            cap = self.capacity(x.numel() // x.size(-1))
            for expert in self.experts:
                expert.limit = cap
        return super().forward(x, report)


class AdvancedGPT(GPT):
    def __init__(self, recipe):
        self.recipe = validate(recipe)
        m, t = self.recipe.model, self.recipe.training
        cfg = self.recipe.base()
        super().__init__(cfg)
        self.rotary_seq_len = m.context
        self.loss_chunk_size = t.loss_chunk
        self.recompute_mode = t.recompute
        self.fused_softcap_ce = False
        self.state_layers = tuple(i for i, kind in enumerate(m.layers) if kind in ("gdn", "qsa"))
        for i, (kind, block) in enumerate(zip(m.layers, self.transformer.h, strict=True)):
            original_attention, original_mlp = block.attn, block.mlp
            if kind == "gdn":
                block.attn = GatedDeltaNet(cfg, i)
                block.attn.parallel_stride = m.gdn_chunk
            elif kind == "qsa":
                block.attn = QwenSparseAttention(replace(cfg, qsa_budget=m.sparse_k), i)
            elif kind == "dense":
                if m.position.mode == "yarn":
                    block.attn = TemperatureAttention(cfg, i)
                    block.attn.gain = 1 + 0.1 * math.log(m.position.factor)
                elif m.position.mode == "alibi":
                    block.attn = LinearBiasAttention(cfg, i)
                block.attn.rotary_dim = int(cfg.attention_head_dim * m.position.fraction)
            if cfg.experts:
                block.mlp = Routed(cfg, m.experts)
            # GPT registers hooks before these replacements. Subtree loads
            # on a replacement must retire the same weights revision.
            for original, replacement in ((original_attention, block.attn), (original_mlp, block.mlp)):
                if replacement is original:
                    continue
                for module in replacement.modules():
                    if module._parameters or module._buffers:
                        module.register_load_state_dict_pre_hook(self._revision.invalidate)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=None, device=None):
        return tables(
            self.recipe.model.position,
            self.config.sequence_len,
            head_dim,
            device or self.transformer.wte.weight.device,
            self.compute_dtype,
        )

    def new_cache(self, batch=1):
        cfg = self.config
        return KVCache(
            batch,
            cfg.n_kv_head,
            cfg.sequence_len,
            cfg.attention_head_dim,
            cfg.n_layer,
            self.get_device(),
            self.compute_dtype,
            kv_layers=self.kv_cache_layers(),
        )

    def forward(self, idx, targets=None, kv_cache=None, *args, **kwargs):
        if kv_cache is None:
            return super().forward(idx, targets, None, *args, **kwargs)
        if self.training or torch.is_grad_enabled():
            raise ValueError("Cached inference requires eval() and no_grad()")
        position = kv_cache.get_pos()
        if position and kv_cache.state_owner is not self._cache_owner:
            raise ValueError("Cache belongs to another model")
        if position and set(kv_cache.hybrid) != set(self.state_layers):
            raise ValueError("Missing hybrid cache state")
        kv_cache.pending_hybrid.clear()
        # Base GPT's fixed hybrid schedules are off. It only commits cursor and smear.
        out = super().forward(idx, targets, kv_cache, *args, **kwargs)
        kv_cache.state_owner = self._cache_owner
        kv_cache.hybrid, kv_cache.pending_hybrid = kv_cache.pending_hybrid, {}
        return out


def build(recipe, device):
    with torch.device(device):
        net = AdvancedGPT(recipe)
        net.init_weights()
    net.configure_attention_backend(torch.device(device), net.recipe.model.backend)
    return net
