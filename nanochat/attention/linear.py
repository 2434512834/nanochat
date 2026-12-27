"""Chunkwise PyTorch references for recurrent and linear attention."""

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.training_routes.recompute import recompute

from .dense import Linear, apply_rotary_emb
from .kernel_linear import GatedSlotAttention, PerformerAttention
from .recurrent import chunk_visibility, document_keep, document_prefix
from .ssm import MambaSelectiveSSM, RealGatedLRU


def _decay_chunk(q, k, v, log_decay, state, keep, precomputed=False):
    visible, carry = chunk_visibility(q, keep)
    if precomputed:
        cumulative = log_decay
    else:
        rates = log_decay.clamp(min=-104., max=0.)
        # Scalar decays in the fixed-rate mixers do not depend on document inputs.
        cumulative = (document_prefix(rates, visible) if keep is not None and log_decay.size(-1) > 1
                      else rates.cumsum(dim=-2))
    elapsed = cumulative.unsqueeze(-2) - cumulative.unsqueeze(-3)
    weights = elapsed.masked_fill(~visible.unsqueeze(-1), -torch.inf).exp()
    prefix = cumulative.exp()
    if carry is not None:
        prefix = prefix.masked_fill(~carry, 0)
    if weights.size(-1) == 1:
        # A scalar discount per head retains the matrix product in the local block.
        local = (q @ k.transpose(-1, -2)) * weights.squeeze(-1)
    else:
        local = (q.unsqueeze(-2) * k.unsqueeze(-3) * weights).sum(-1)
    output = local @ v + (q * prefix) @ state
    last_keys = k * weights[..., -1, :, :]
    state = prefix[..., -1, :, None] * state + last_keys.transpose(-1, -2) @ v
    return output, state


def _packed_decay_prefix(log_decay, keep, width):
    # Independent chunks share an allocation and the exact original scan order.
    length = log_decay.size(-2)
    padding = -length % width
    rates = F.pad(log_decay, (0, 0, 0, padding)).unflatten(-2, (-1, width)).clamp(min=-104., max=0.)
    segments = (~F.pad(keep, (0, padding), value=False)).unflatten(-1, (-1, width)).cumsum(-1)
    visibility = (segments[..., :, None] == segments[..., None, :])[:, None]
    prefix = document_prefix(rates, visibility).flatten(-3, -2)
    return prefix[..., :length, :]


class DecayedLinearAttention(nn.Module):
    recurrent_state = True
    chunk_size = 64
    qk_scale = True
    input_dependent_decay = False

    def __init__(self, config, layer_idx, *, key_dim=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.heads = config.n_head
        self.head_dim = config.n_embd // self.heads
        self.key_dim = self.head_dim if key_dim is None else key_dim
        qkv_width = self.heads * (2 * self.key_dim + self.head_dim)
        self.qkv = Linear(config.n_embd, qkv_width, bias=False)
        self.output_gate = Linear(config.n_embd, config.n_embd, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)

    def project(self, x, cos_sin):
        return self.qkv(x)

    def project_output(self, output, x):
        output = F.layer_norm(output, (self.head_dim,), eps=1e-6).reshape_as(x)
        return self.c_proj(output.to(x.dtype) * F.silu(self.output_gate(x)))

    @torch.compiler.disable
    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None, document_mask=None,
                *, _validated_pos=None, shared=None):
        batch, length, _ = x.shape
        if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
            projected = self.compiled_projection(self, x, cos_sin)
        else:
            projected = self.project(x, cos_sin)
        q, k, v = projected.view(batch, length, self.heads, -1).split(
            (self.key_dim, self.key_dim, self.head_dim), dim=-1)
        q, k, v = q.float(), k.float(), v.float()
        q, k = self.position(q, k, cos_sin)
        if self.qk_scale:
            q = q * self.key_dim ** -0.5
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        log_decay = self.log_decay(x)
        keep = document_keep(document_mask)
        precomputed = (keep is not None and self.input_dependent_decay
                       and (length > self.chunk_size or log_decay.size(-1) == 1))
        if precomputed:
            log_decay = _packed_decay_prefix(log_decay, keep, self.chunk_size)
        if kv_cache is not None and _validated_pos:
            (state,) = kv_cache.hybrid[self.layer_idx]
        else:
            state = x.new_zeros(batch, self.heads, self.key_dim, self.head_dim, dtype=torch.float32)
        chunks = []
        use_recompute = self.training and torch.is_grad_enabled() and kv_cache is None
        for start in range(0, length, self.chunk_size):
            span = slice(start, start + self.chunk_size)
            args = (q[:, :, span], k[:, :, span], v[:, :, span], log_decay[:, :, span],
                    state, None if keep is None else keep[:, span], precomputed)
            output, state = recompute(_decay_chunk, *args) if use_recompute else _decay_chunk(*args)
            chunks.append(output)
        if kv_cache is not None:
            kv_cache.pending_hybrid[self.layer_idx] = (state,)
        return self.project_output(torch.cat(chunks, dim=2).transpose(1, 2), x)

    def position(self, q, k, cos_sin):
        return q, k


class GatedLinearAttention(DecayedLinearAttention):
    """GLA with a low-rank, input-dependent forget gate for each key channel."""

    chunk_size = 16
    input_dependent_decay = True

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, key_dim=config.n_embd // config.n_head // 2)
        rank = min(16, config.n_embd)
        self.gate_down = Linear(config.n_embd, rank, bias=False)
        self.gate_up = Linear(rank, self.heads * self.key_dim, bias=False)

    def log_decay(self, x):
        gate = self.gate_up(self.gate_down(x)).float()
        return F.logsigmoid(gate.view(*x.shape[:2], self.heads, self.key_dim)).transpose(1, 2) / 16


class MultiScaleRetention(DecayedLinearAttention):
    """RetNet retention with geometrically spaced head decays and head normalization."""

    def position(self, q, k, cos_sin):
        return apply_rotary_emb(q, *cos_sin), apply_rotary_emb(k, *cos_sin)

    def log_decay(self, x):
        heads = torch.arange(self.heads, dtype=torch.float32, device=x.device)
        decay = torch.log1p(torch.exp2(-5 - heads).neg())
        return decay.view(1, self.heads, 1, 1).expand(1, -1, x.size(1), -1)

    def project_output(self, output, x):
        output = F.group_norm(output.reshape(-1, x.size(-1), 1), self.heads).reshape_as(x)
        # Keep normalization, gating, and projection in the state dtype so
        # BF16 does not round the normalized state before mixing the channels.
        gated = output * F.silu(self.output_gate(x).float())
        return self.c_proj(gated).to(x.dtype)


class LightningAttention(DecayedLinearAttention):
    """MiniMax-01 linear mixer with SiLU features and layer-scaled ALiBi decay."""

    qk_scale = False

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.depth_scale = 1 - layer_idx / max(config.n_layer - 1, 1) + 1e-5

    def project(self, x, cos_sin):
        return F.silu(self.qkv(x))

    def log_decay(self, x):
        power = 1 << (self.heads.bit_length() - 1)
        head = torch.arange(1, self.heads + 1, dtype=torch.float32, device=x.device)
        exponent = torch.where(head <= power, -8 * head / power, -4 * (2 * (head - power) - 1) / power)
        decay = -torch.exp2(exponent) * self.depth_scale
        return decay.view(1, self.heads, 1, 1).expand(1, -1, x.size(1), -1)

    def project_output(self, output, x):
        output = F.rms_norm(output.reshape_as(x), (x.size(-1),), eps=1e-6)
        return self.c_proj(output.to(x.dtype) * self.output_gate(x).sigmoid())


CLASSES = {
    "gla": GatedLinearAttention,
    "retnet": MultiScaleRetention,
    "lightning": LightningAttention,
    "gsa": GatedSlotAttention,
    "mamba": MambaSelectiveSSM,
    "rg-lru": RealGatedLRU,
    "performer": PerformerAttention,
}
