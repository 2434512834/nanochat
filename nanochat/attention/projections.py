"""Reference attention using paired softmax maps or contextual tensor factors."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .dense import AttentionBase, Linear, apply_rotary_emb
from .reference import ReferenceAttention, masked_attention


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
        a, b, c, d = self.lambda_vectors.float().unbind()
        # Beyond exp(32) the larger term dominates a normal-scale RMS readout.
        # Shift both exponents together to retain their ratio and cancellation
        # order, and bound sensitivity when huge equal exponentials cancel.
        # Independent clipping would turn two different large terms into a tie.
        positive, negative = a @ b, c @ d
        shift = (torch.maximum(positive, negative) - 32.).clamp_min(0.)
        weight = (positive - shift).exp() - (negative - shift).exp() + self.lambda_init
        first = masked_attention(q1.float(), k1.float(), v, visible)
        second = masked_attention(q2.float(), k2.float(), v, visible)
        diff = F.rms_norm(first - weight * second, (self.head_dim,), eps=1e-5)
        return (1 - self.lambda_init) * diff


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
