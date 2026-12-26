"""Bounded state slot attention and positive orthogonal random features."""

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.training_routes.recompute import recompute

from .dense import Linear
from .recurrent import affine_scan, chunk_visibility, document_keep


def _slot_chunk(q, kv, log_decay, state, keep):
    decay = log_decay.exp().unsqueeze(-1)
    if keep is not None:
        decay = decay.masked_fill(~keep[:, :, None, None, None], 0)
    updates = (-torch.expm1(log_decay)).unsqueeze(-1) * kv.unsqueeze(-2)
    states = affine_scan(decay, updates, state)
    keys, values = states.chunk(2, dim=-1)
    scores = (q.unsqueeze(-2) * keys).sum(-1)
    output = (scores.softmax(-1).unsqueeze(-1) * values).sum(-2)
    return output, states[:, -1].clone()


class GatedSlotAttention(nn.Module):
    """GSA with a fixed bank of 16 key/value slots per head at nanochat scale."""

    recurrent_state = True
    slots = 16
    chunk_size = 32

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        width = config.n_embd
        self.heads, self.head_dim = config.n_head, width // config.n_head
        self.qkv = Linear(width, 3 * width, bias=False)
        self.slot_gate = Linear(width, self.heads * self.slots, bias=False)
        self.c_proj = Linear(width, width, bias=False)

    @torch.compiler.disable
    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None, document_mask=None,
                *, _validated_pos=None, shared=None):
        batch, length, width = x.shape
        projected = F.silu(self.qkv(x)).float().view(batch, length, self.heads, 3 * self.head_dim)
        q, kv = projected.split((self.head_dim, 2 * self.head_dim), dim=-1)
        log_decay = F.logsigmoid(self.slot_gate(x).float().view(batch, length, self.heads, self.slots)) / 8
        keep = document_keep(document_mask)
        if kv_cache is not None and _validated_pos:
            (state,) = kv_cache.hybrid[self.layer_idx]
        else:
            state = x.new_zeros(batch, self.heads, self.slots, 2 * self.head_dim, dtype=torch.float32)
        chunks = []
        use_recompute = self.training and torch.is_grad_enabled() and kv_cache is None
        for start in range(0, length, self.chunk_size):
            span = slice(start, start + self.chunk_size)
            args = (q[:, span], kv[:, span], log_decay[:, span], state, None if keep is None else keep[:, span])
            output, state = recompute(_slot_chunk, *args) if use_recompute else _slot_chunk(*args)
            chunks.append(output)
        if kv_cache is not None:
            kv_cache.pending_hybrid[self.layer_idx] = (state,)
        output = F.silu(torch.cat(chunks, dim=1).reshape_as(x))
        return self.c_proj(F.rms_norm(output, (width,), eps=1e-6).to(x.dtype))


def _performer_chunk(log_q, log_k, v, state, peak, keep):
    visible, carry = chunk_visibility(log_q, keep)
    local = log_k.unsqueeze(-3).masked_fill(~visible.unsqueeze(-1), -torch.inf)
    incoming_peak = peak.unsqueeze(-2)
    if carry is not None:
        incoming_peak = incoming_peak.masked_fill(~carry, -torch.inf)
    # Keep independent scales for each feature. Otherwise a key's largest
    # feature can erase a smaller feature that dominates a later query.
    row_peak = torch.maximum(local.detach().amax(-2), incoming_peak)
    key_weights = (local - row_peak.unsqueeze(-2)).exp()
    prior_decay = (incoming_peak - row_peak).exp()
    q_centered = log_q - log_q.detach().amax(-1, keepdim=True)
    joint = q_centered + (row_peak - row_peak.amax(-1, keepdim=True))
    query_weights = (joint - joint.detach().amax(-1, keepdim=True)).exp()
    scores = (query_weights.unsqueeze(-2) * key_weights).sum(-1)
    output = scores @ v + (query_weights * prior_decay) @ state
    last_keys = key_weights[..., -1, :, :]
    state = state * prior_decay[..., -1, :, None] + last_keys.transpose(-1, -2) @ v
    denominator = output[..., -1:].clamp_min(torch.finfo(output.dtype).tiny)
    return output[..., :-1] / denominator, state, row_peak[..., -1, :].clone()


class PerformerAttention(nn.Module):
    """Causal FAVOR+ with fixed Gaussian orthogonal random feature blocks."""

    recurrent_state = True
    chunk_size = 32

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        width = config.n_embd
        self.heads, self.head_dim = config.n_head, width // config.n_head
        self.features = 2 * self.head_dim
        self.qkv = Linear(width, 3 * width, bias=False)
        self.c_proj = Linear(width, width, bias=False)
        self.register_buffer("projection", torch.empty(self.features, self.head_dim))
        if not self.projection.is_meta:
            self.reset_attention_parameters()

    @torch.no_grad()
    def reset_attention_parameters(self):
        generator = torch.Generator(device="cpu").manual_seed(59053 + self.layer_idx)
        shape = (self.features // self.head_dim, self.head_dim, self.head_dim)
        gaussian = torch.randn(shape, generator=generator, device="cpu")
        orthogonal, triangle = torch.linalg.qr(gaussian)
        sign = triangle.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)
        orthogonal = (orthogonal * sign).transpose(-1, -2).reshape(self.features, self.head_dim)
        lengths = torch.randn(self.features, self.head_dim, generator=generator, device="cpu").norm(dim=1)
        self.projection.copy_(orthogonal * lengths.unsqueeze(-1))

    def log_features(self, tensor):
        normal = tensor.float() * self.head_dim ** -0.25
        return F.linear(normal, self.projection.float()) - 0.5 * normal.square().sum(-1, keepdim=True)

    @torch.compiler.disable
    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None, document_mask=None,
                *, _validated_pos=None, shared=None):
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).view(batch, length, self.heads, -1).transpose(1, 2).chunk(3, dim=-1)
        log_q, log_k = self.log_features(q), self.log_features(k)
        # The last value coordinate accumulates the kernel normalizer.
        v = F.pad(v.float(), (0, 1), value=1.)
        keep = document_keep(document_mask)
        if kv_cache is not None and _validated_pos:
            state, peak = kv_cache.hybrid[self.layer_idx]
        else:
            state = x.new_zeros(batch, self.heads, self.features, self.head_dim + 1, dtype=torch.float32)
            peak = x.new_full((batch, self.heads, self.features), -torch.inf, dtype=torch.float32)
        chunks = []
        use_recompute = self.training and torch.is_grad_enabled() and kv_cache is None
        for start in range(0, length, self.chunk_size):
            span = slice(start, start + self.chunk_size)
            args = (log_q[:, :, span], log_k[:, :, span], v[:, :, span], state, peak,
                    None if keep is None else keep[:, span])
            output, state, peak = recompute(_performer_chunk, *args) if use_recompute else _performer_chunk(*args)
            chunks.append(output)
        if kv_cache is not None:
            kv_cache.pending_hybrid[self.layer_idx] = (state, peak)
        output = torch.cat(chunks, dim=2).transpose(1, 2).reshape_as(x)
        return self.c_proj(output.to(x.dtype))
