"""Position functions for the research model. Keep the stable split-half sign."""

import math

import torch
import torch.nn.functional as F

from nanochat.attention_common import CausalSelfAttention


def tables(position, length, dim, device, dtype):
    width = int(dim * position.fraction)
    channels = torch.arange(0, width, 2, device=device, dtype=torch.float32)
    inv = 1.0 / position.base ** (channels / width)
    if position.mode == "ntk":
        inv = inv * position.factor ** (-channels / (width - 2))
    elif position.mode == "linear":
        inv = inv / position.factor
    elif position.mode == "yarn":

        def boundary(rotations):
            return (
                width
                * math.log(position.original_length / (2 * math.pi * rotations))
                / (2 * math.log(position.base))
            )

        low = max(0, math.floor(boundary(position.beta_fast)))
        high = min(width // 2 - 1, math.ceil(boundary(position.beta_slow)))
        ramp = ((channels / 2 - low) / max(high - low, 1e-3)).clamp(0, 1)
        inv = torch.lerp(inv, inv / position.factor, ramp)
    elif position.mode in ("nope", "alibi"):
        inv.zero_()
    phase = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    return tuple(z.to(dtype)[None, :, None, :] for z in (phase.cos(), phase.sin()))


class TemperatureAttention(CausalSelfAttention):
    def project(self, x, cos_sin):
        q, k, v = super().project(x, cos_sin)
        # QK normalization would cancel a magnitude factor applied to the RoPE table.
        return q * self.gain, k * self.gain, v


class LinearBiasAttention(CausalSelfAttention):
    """Explicit quadratic reference with an offset causal mask, no unseen KV reads."""

    def forward(
        self,
        x,
        cos_sin,
        window_size,
        kv_cache,
        attention_backend=None,
        document_mask=None,
        *,
        _validated_pos=None,
    ):
        if document_mask is not None:
            raise ValueError("ALiBi reference expects one continuous stream")
        q, k, v = self.project(x, cos_sin)
        start = 0 if kv_cache is None else _validated_pos
        end = start + x.size(1)
        if kv_cache is not None:
            kc, vc = kv_cache.get_layer_cache(self.layer_idx)
            kc[:, start:end].copy_(k)
            vc[:, start:end].copy_(v)
            k, v = kc[:, :end], vc[:, :end]
        pos = torch.arange(end, device=x.device)
        delta = pos[None, :] - pos[start:, None]
        slopes = 2.0 ** (-8.0 * torch.arange(1, self.n_head + 1, device=x.device) / self.n_head)
        bias = (delta * slopes[:, None, None]).masked_fill(delta > 0, -torch.inf)
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=bias[None].to(q.dtype),
            enable_gqa=self.n_head != self.n_kv_head,
            dropout_p=self.attention_dropout if self.training and kv_cache is None else 0.0,
        )
        return self.c_proj(result.transpose(1, 2).reshape_as(x))
