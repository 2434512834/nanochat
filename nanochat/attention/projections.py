"""Reference attention using paired softmax maps or contextual tensor factors."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .dense import AttentionBase, Linear, apply_rotary_emb
from .reference import ReferenceAttention, masked_attention


def _differential_mix(first, second, positive, negative, initial):
    largest = torch.maximum(positive, negative)
    use_scaled = (largest > 32) & (positive != negative)
    # Preserve ordinary rounding and the bounded gradient at extreme exact ties.
    direct_p = positive.masked_fill(use_scaled, 0.)
    direct_n = negative.masked_fill(use_scaled, 0.)
    # The numerical shift must not differentiate through the threshold.
    shift = (torch.maximum(direct_p, direct_n) - 32.).clamp_min(0.).detach()
    direct = (direct_p - shift).exp() - (direct_n - shift).exp() + initial
    direct_norm = F.rms_norm(first - direct * second, (first.size(-1),), eps=1e-5)
    if first.device.type == "cpu" and not use_scaled:
        return direct_norm

    # Evaluate exp(p) - exp(n) in signed log form. Scale the whole read and
    # RMS epsilon together, choosing the scale from the weighted value size.
    separation = (positive - negative).abs().masked_fill(~use_scaled, 1.)
    log_weight = (largest + (-torch.expm1(-separation)).log()).masked_fill(~use_scaled, 0.)
    tiny = torch.finfo(first.dtype).tiny
    epsilon_root = math.sqrt(1e-5)
    amplitude = second.detach().abs().amax(-1, keepdim=True)
    unit = amplitude.clamp_min(tiny)
    # A zero second read still has a derivative. Retain its coefficient and
    # reserve headroom only near overflow of the normalized FP32 gradient.
    head_scale = math.sqrt(first.size(-1))
    rms_lower_bound = (first.detach().abs().amax(-1, keepdim=True) / head_scale).clamp_min(epsilon_root)
    max_log_gain = math.log(torch.finfo(first.dtype).max) - math.log(2. + 2. * head_scale)
    zero_bound = rms_lower_bound.log() + max_log_gain
    log_weight = torch.where(amplitude == 0, torch.minimum(log_weight, zero_bound), log_weight)
    log_read = log_weight + unit.log()
    scale = log_read.clamp_min(0.).detach()
    carry = (-scale).exp()
    weight = (positive - negative).sign() * (log_read - scale).exp()
    read = (first - initial * second) * carry - weight * (second / unit)
    epsilon = epsilon_root * carry
    # Normalize the magnitude before squaring, including all-zero reads.
    amplitude = torch.maximum(read.detach().abs().amax(-1, keepdim=True), epsilon).clamp_min(tiny)
    normalized = read / amplitude
    variance = normalized.square().mean(-1, keepdim=True) + (epsilon / amplitude).square()
    scaled = normalized * variance.clamp_min(tiny).rsqrt()
    return torch.where(use_scaled, scaled, direct_norm)


class DifferentialAttention(ReferenceAttention):
    """Each head has two query/key streams and one shared value stream."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        self.lambda_vectors = nn.Parameter(torch.empty(4, self.head_dim // 2))
        self.reset_attention_parameters()

    def reset_attention_parameters(self):
        nn.init.normal_(self.lambda_vectors, std=0.1)

    def attend(self, x, q, k, v, positions, visible):
        # Even and odd channels form separate query/key streams.
        q1, q2 = q[..., ::2], q[..., 1::2]
        k1, k2 = k[..., ::2], k[..., 1::2]
        dtype = torch.promote_types(q.dtype, torch.float32)
        a, b, c, d = self.lambda_vectors.to(dtype).unbind()
        positive, negative = (a * b).sum(), (c * d).sum()
        first = masked_attention(q1.to(dtype), k1.to(dtype), v, visible)
        second = masked_attention(q2.to(dtype), k2.to(dtype), v, visible)
        diff = _differential_mix(first, second, positive, negative, self.lambda_init)
        return (1 - self.lambda_init) * diff

    def project_output(self, x, y):
        if y.dtype == torch.float32 and y.device.type in ("cpu", "cuda"):
            # This projection also determines the upstream gradient of both
            # softmax streams. Round once after the dot product.
            return F.linear(y.double(), self.c_proj.weight.double()).to(y.dtype)
        return super().project_output(x, y)


class TensorProductAttention(AttentionBase):
    """Generate a head vector and a feature vector for each token and rank."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.n_head = config.n_head
        self.head_dim = config.attention_head_dim
        self.rank = config.tpa_rank
        size = self.rank * (self.n_head + self.head_dim)
        self.q_factors = Linear(config.n_embd, size, bias=False)
        self.k_factors = Linear(config.n_embd, size, bias=False)
        self.v_factors = Linear(config.n_embd, size, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)

    def _expand(self, factors, cos_sin=None):
        heads, features = factors.unflatten(-1, (self.rank, -1)).split((self.n_head, self.head_dim), -1)
        if cos_sin is not None:
            features = apply_rotary_emb(features, *cos_sin)
        return (heads.transpose(-2, -1) @ features) / self.rank

    def project(self, x, cos_sin):
        return (self._expand(self.q_factors(x), cos_sin),
                self._expand(self.k_factors(x), cos_sin),
                self._expand(self.v_factors(x)))
