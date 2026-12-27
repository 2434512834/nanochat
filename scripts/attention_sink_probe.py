"""Opt-in, benchmark-only GPT-OSS sink semantics on nanochat's dense GQA."""

import torch
from torch import nn
from torch.nn import functional as F

from nanochat.attention.dense import CausalSelfAttention
from nanochat.attention.reference import append_kv
from nanochat.training_routes.recompute import recompute


def sink_sdpa(q, k, v, visible, sinks):
    """Add one per-query-head logit to the softmax denominator, with zero value."""
    batch, queries, heads, _ = q.shape
    dtype = torch.promote_types(q.dtype, torch.float32)
    q, k, v = (tensor.transpose(1, 2).to(dtype) for tensor in (q, k, v))
    zero_key, zero_value = torch.zeros_like(k[:, :, :1]), torch.zeros_like(v[:, :, :1])
    real_bias = torch.zeros_like(visible[:, None], dtype=dtype).masked_fill(~visible[:, None], -torch.inf)
    sink_bias = sinks.to(dtype).view(1, heads, 1, 1).expand(batch, -1, queries, -1)
    mask = torch.cat((real_bias.expand(batch, heads, -1, -1), sink_bias), dim=-1)
    with torch.autocast(device_type=q.device.type, enabled=False):
        return F.scaled_dot_product_attention(
            q, torch.cat((k, zero_key), dim=2), torch.cat((v, zero_value), dim=2),
            attn_mask=mask, enable_gqa=heads != k.size(1),
        ).transpose(1, 2)


class SinkAttention(CausalSelfAttention):
    """Keep the original dense projection parameters and cache geometry."""

    query_block = 128

    def __init__(self, original):
        nn.Module.__init__(self)
        for name in ("layer_idx", "attention_dropout", "n_head", "n_kv_head", "n_embd", "head_dim",
                     "rotary_gain", "c_q", "c_k", "c_v", "c_proj"):
            setattr(self, name, getattr(original, name))
        if hasattr(original, "rotary_dim"):
            self.rotary_dim = original.rotary_dim
        # One learned scalar per query head. A 2-D column fits nanochat's
        # default matrix optimizer and keeps the same number of parameters.
        self.sinks = nn.Parameter(torch.zeros(self.n_head, 1, device=self.c_q.weight.device, dtype=torch.float32))
        self.train(original.training)

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None):
        if attention_backend is not None and attention_backend.name != "sdpa":
            raise ValueError("Benchmark attention sinks require explicit SDPA")
        if hasattr(kv_cache, "store_quantized"):
            raise ValueError("Benchmark attention sinks require an unquantized KV cache")
        q, k, v = self.project(x, cos_sin)
        offset = 0 if kv_cache is None else (
            kv_cache.get_pos() if _validated_pos is None else _validated_pos
        )
        k, v = append_kv(self.layer_idx, kv_cache, k, v, offset)
        length = q.size(1)
        left = window_size[0]
        positions = torch.arange(offset + length, device=x.device)
        answers = []
        use_recompute = (length > self.query_block and self.training and torch.is_grad_enabled()
                         and kv_cache is None)
        for start in range(0, length, self.query_block):
            stop = min(start + self.query_block, length)
            first = max(0, offset + start - left) if left >= 0 else 0
            end = offset + stop
            rows, cols = positions[offset + start:end, None], positions[None, first:end]
            visible = (cols <= rows)[None]
            if left >= 0:
                visible = visible & (cols >= rows - left)[None]
            if isinstance(document_mask, tuple):
                _, segments, _ = document_mask
                visible = visible & (segments[:, start:stop, None] == segments[:, None, first:end])
            elif document_mask is not None:
                visible = visible & document_mask[:, 0, start:stop, first:end]
            args = (q[:, start:stop], k[:, first:end], v[:, first:end], visible, self.sinks)
            answers.append(recompute(sink_sdpa, *args) if use_recompute else sink_sdpa(*args))
        return self.project_output(x, torch.cat(answers, dim=1).reshape_as(x).to(x.dtype))


def install_sinks(model):
    """Modify an initialized dense GPT for this benchmark before creating its optimizer.

    Install again on a freshly built model before strictly loading a sink-arm
    state dict. The original GPTConfig and production checkpoints are untouched.
    """
    layers = model.transformer.h
    if not all(type(block.attn) is CausalSelfAttention and block.attn.attention_dropout == 0
               and not hasattr(block.attn, "_packed_qkv") for block in layers):
        raise ValueError("Benchmark sinks require native dense attention, no dropout and unpacked projections")
    model.configure_attention_backend(model.get_device(), "sdpa")
    for block in layers:
        block.attn = SinkAttention(block.attn)
    return model
