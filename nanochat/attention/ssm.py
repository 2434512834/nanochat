"""Selective SSM and real-gated LRU reference mixers."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.training_routes.recompute import recompute

from .dense import Linear
from .recurrent import affine_scan, causal_depthwise, document_keep


def _selective_decay(step_logits, step, a_log, rates):
    # Fold unusually small or large dt into log(-A) before exponentiation.
    # The ordinary FP32 path still multiplies softplus(logits) by exp(a_log).
    tiny_step = step_logits < -80.
    rescale = tiny_step | (step > 1e30)
    # CPU can skip the extra work without a device synchronization.
    if step.device.type == "cpu" and not rescale.any():
        return (step.unsqueeze(-1) * rates).exp()
    # For large negative logits, log(softplus(x)) rounds to x in FP32.
    log_step = torch.where(tiny_step, step_logits, step.clamp_min(torch.finfo(step.dtype).tiny).log())
    scaled_step = step.masked_fill(rescale, 1)
    scaled_rates = -(a_log + log_step.unsqueeze(-1)).clamp(max=88.).exp()
    rate = torch.where(rescale.unsqueeze(-1), scaled_rates, rates)
    return (scaled_step.unsqueeze(-1) * rate).exp()


def _selective_chunk(u, step_logits, step, input_select, read, a_log, rates, state, keep):
    decay = _selective_decay(step_logits, step, a_log, rates)
    if keep is not None:
        decay = decay.masked_fill(~keep[..., None, None], 0)
    updates = (u * step).unsqueeze(-1) * input_select.unsqueeze(-2)
    states = affine_scan(decay, updates, state)
    return (states * read.unsqueeze(-2)).sum(-1), states[:, -1].clone()


class MambaSelectiveSSM(nn.Module):
    """Mamba-1 input-dependent step, write, and read with a gated output."""

    recurrent_state = True
    scan_width = 32
    state_size = 16
    conv_width = 4

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        width = config.n_embd
        self.inner = 2 * width
        self.step_rank = math.ceil(width / 16)
        self.input = Linear(width, 2 * self.inner, bias=False)
        self.selector = Linear(self.inner, self.step_rank + 2 * self.state_size, bias=False)
        self.step = Linear(self.step_rank, self.inner, bias=False)
        self.c_proj = Linear(self.inner, width, bias=False)
        self.taps = nn.Parameter(torch.empty(self.inner, self.conv_width))
        self.a_log = nn.Parameter(torch.empty(self.inner, self.state_size))
        self.step_bias = nn.Parameter(torch.empty(1, self.inner))
        self.skip = nn.Parameter(torch.empty(1, self.inner))
        if not self.taps.is_meta:
            self.reset_attention_parameters()

    @torch.no_grad()
    def reset_attention_parameters(self):
        self.taps.uniform_(-self.conv_width ** -0.5, self.conv_width ** -0.5)
        self.a_log.copy_(torch.arange(1, self.state_size + 1, device=self.a_log.device).float().log())
        delta = self.step_bias.uniform_(math.log(.001), math.log(.1)).exp()
        self.step_bias.copy_(delta + torch.log(-torch.expm1(-delta)))
        self.skip.fill_(1)

    @torch.compiler.disable
    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None, document_mask=None,
                *, _validated_pos=None, shared=None):
        batch, length, _ = x.shape
        u, gate = self.input(x).chunk(2, dim=-1)
        keep = document_keep(document_mask)
        if kv_cache is not None and _validated_pos:
            state, history = kv_cache.hybrid[self.layer_idx]
        else:
            state = x.new_zeros(batch, self.inner, self.state_size, dtype=torch.float32)
            history = x.new_zeros(batch, self.conv_width - 1, self.inner)
        u, history = causal_depthwise(u, history, self.taps, keep)
        u = F.silu(u)
        step, write, read = self.selector(u).split((self.step_rank, self.state_size, self.state_size), dim=-1)
        step_logits = self.step(step).float() + self.step_bias.float()
        step = F.softplus(step_logits)
        u, write, read = u.float(), write.float(), read.float()
        a_log = self.a_log.float()
        # Unrescaled steps are at least exp(-80). With any rate above
        # exp(88) the resulting state decay already rounds to zero.
        rates = -a_log.clamp(max=88.).exp()
        chunks = []
        use_recompute = self.training and torch.is_grad_enabled() and kv_cache is None
        for start in range(0, length, self.scan_width):
            span = slice(start, start + self.scan_width)
            args = (u[:, span], step_logits[:, span], step[:, span], write[:, span], read[:, span], a_log, rates,
                    state, None if keep is None else keep[:, span])
            output, state = recompute(_selective_chunk, *args) if use_recompute else _selective_chunk(*args)
            chunks.append(output)
        if kv_cache is not None:
            kv_cache.pending_hybrid[self.layer_idx] = (state, history)
        output = torch.cat(chunks, dim=1) + self.skip.float() * u
        return self.c_proj(output.to(x.dtype) * F.silu(gate))


class RealGatedLRU(nn.Module):
    """Griffin's recurrent block with a real-valued gated diagonal LRU."""

    recurrent_state = True
    scan_width = 64
    conv_width = 4

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        width = config.n_embd
        self.heads, self.head_dim = config.n_head, width // config.n_head
        self.input = Linear(width, 2 * width, bias=False)
        self.c_proj = Linear(width, width, bias=False)
        self.taps = nn.Parameter(torch.empty(width, self.conv_width))
        self.gates = nn.Parameter(torch.empty(width, 2 * self.head_dim))
        self.gate_bias = nn.Parameter(torch.empty(self.heads, 2 * self.head_dim))
        self.recurrent = nn.Parameter(torch.empty(1, width))
        if not self.taps.is_meta:
            self.reset_attention_parameters()

    @torch.no_grad()
    def reset_attention_parameters(self):
        self.taps.uniform_(-self.conv_width ** -0.5, self.conv_width ** -0.5)
        self.gates.uniform_(-self.head_dim ** -0.5, self.head_dim ** -0.5)
        self.gate_bias.zero_()
        decay = -self.recurrent.uniform_(.9, .999).log() / 8
        self.recurrent.copy_(decay + torch.log(-torch.expm1(-decay)))

    @torch.compiler.disable
    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None, document_mask=None,
                *, _validated_pos=None, shared=None):
        batch, length, width = x.shape
        keep = document_keep(document_mask)
        tokens, gate = self.input(x).chunk(2, dim=-1)
        has_state = kv_cache is not None and bool(_validated_pos)
        if has_state:
            state, history = kv_cache.hybrid[self.layer_idx]
        else:
            state = x.new_zeros(batch, width, dtype=torch.float32)
            history = x.new_zeros(batch, self.conv_width - 1, width)
            if keep is None:
                keep = torch.ones(batch, length, dtype=torch.bool, device=x.device)
            keep = F.pad(keep[:, 1:], (1, 0), value=False)
        tokens, history = causal_depthwise(tokens, history, self.taps, keep)
        gates = torch.einsum("bthd,hdg->bthg", tokens.unflatten(-1, (self.heads, self.head_dim)),
                             self.gates.view(self.heads, self.head_dim, -1).to(tokens.dtype))
        recurrence, input_gate = (gates.float() + self.gate_bias.float()).sigmoid().chunk(2, dim=-1)
        log_decay = -8 * F.softplus(self.recurrent.float()) * recurrence.flatten(-2)
        decay = log_decay.exp()
        variance = -torch.expm1(2 * log_decay)
        scale = variance.clamp_min(1e-12).sqrt()
        if keep is not None:
            decay = decay.masked_fill(~keep.unsqueeze(-1), 0)
            scale = scale.masked_fill(~keep.unsqueeze(-1), 1)
        updates = scale * input_gate.flatten(-2) * tokens.float()
        chunks = []
        for start in range(0, length, self.scan_width):
            span = slice(start, start + self.scan_width)
            scanned = affine_scan(decay[:, span], updates[:, span], state)
            state = scanned[:, -1].clone()
            chunks.append(scanned)
        if kv_cache is not None:
            kv_cache.pending_hybrid[self.layer_idx] = (state, history)
        output = torch.cat(chunks, dim=1)
        return self.c_proj(output.to(x.dtype) * F.gelu(gate, approximate="tanh"))
