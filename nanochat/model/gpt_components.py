"""Neural-network building blocks for the dense GPT model."""

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.model.flash_attention import flash_attn

# Use the FP32 opmath epsilon explicitly so normalization does not vary by
# reduced-precision backend defaults.
DEFAULT_NORM_EPS = torch.finfo(torch.float32).eps


def _cast_if_needed(value, dtype):
    return value if value.dtype == dtype else value.to(dtype=dtype)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=DEFAULT_NORM_EPS, elementwise_affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size)) if elementwise_affine else None

    def forward(self, x):
        weight = None if self.weight is None else _cast_if_needed(self.weight, x.dtype)
        return F.rms_norm(x, (x.size(-1),), weight=weight, eps=self.eps)


class Linear(nn.Linear):
    """Linear layer with FP32 master weights and activation-dtype matmuls."""

    bf16_autocast = False

    def forward(self, x):
        if (
            self.bf16_autocast and self.training and torch.is_grad_enabled()
            and x.dtype == torch.bfloat16 and self.weight.dtype == torch.float32
        ):
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                return F.linear(x, self.weight, self.bias)
        bias = None if self.bias is None else _cast_if_needed(self.bias, x.dtype)
        return F.linear(x, _cast_if_needed(self.weight, x.dtype), bias)


def enable_bf16_linear_autocast(model, *, loss_impl):
    for module in model.modules():
        if isinstance(module, Linear):
            module.bf16_autocast = True
    if loss_impl in {"chunked", "chunked_valid_only", "chunked_global", "chunked_valid_only_global"}:
        # Sharing the cast within one backward would aggregate the chunks'
        # head gradients in BF16 before converting them to FP32.
        model.lm_head.bf16_autocast = False


@contextmanager
def bf16_linear_autocast_step(device_type):
    # Keep the cache alive across microbatches while only enabling autocast
    # inside Linear. The loss, other forward ops and backward use their usual dtypes.
    with torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=True):
        with torch.autocast(device_type, enabled=False):
            yield


def swiglu_hidden_size(n_embd, hidden_mult=None):
    """SwiGLU width rounded to a tensor-core-friendly multiple."""
    multiplier = 8 / 3 if hidden_mult is None else float(hidden_mult)
    return ((int(multiplier * n_embd) + 63) // 64) * 64


def apply_rotary_emb(x, cos, sin):
    if x.ndim != 4:
        raise ValueError(f"rotary embedding input must be 4D, got shape {tuple(x.shape)}")
    half_dim = x.shape[3] // 2
    x1, x2 = x[..., :half_dim], x[..., half_dim:]
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), dim=3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.q_dim = self.n_head * self.head_dim
        self.kv_dim = self.n_kv_head * self.head_dim
        self.qkv_fusion = config.qkv_fusion
        self.window_size = (
            (config.local_attention_window, 0)
            if (
                config.attention_pattern == "local_global_tokens"
                or (
                    config.attention_pattern == "alternating_local_global"
                    and layer_idx % 2 == 0
                )
            )
            else (-1, -1)
        )
        self.global_attention_tokens = (
            config.global_attention_tokens
            if config.attention_pattern == "local_global_tokens"
            else 0
        )
        if self.qkv_fusion:
            self.c_qkv = Linear(
                config.n_embd,
                self.q_dim + 2 * self.kv_dim,
                bias=False,
            )
        else:
            self.c_q = Linear(config.n_embd, self.q_dim, bias=False)
            self.c_k = Linear(config.n_embd, self.kv_dim, bias=False)
            self.c_v = Linear(config.n_embd, self.kv_dim, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None

    def forward(self, x, cos_sin, kv_cache):
        batch_size, num_tokens, _ = x.size()
        if self.qkv_fusion:
            q, k, v = self.c_qkv(x).split(
                (self.q_dim, self.kv_dim, self.kv_dim),
                dim=-1,
            )
        else:
            q = self.c_q(x)
            k = self.c_k(x)
            v = self.c_v(x)
        q = q.view(batch_size, num_tokens, self.n_head, self.head_dim)
        k = k.view(batch_size, num_tokens, self.n_kv_head, self.head_dim)
        v = v.view(batch_size, num_tokens, self.n_kv_head, self.head_dim)

        cos, sin = cos_sin
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if kv_cache is None:
            y = flash_attn.flash_attn_func(
                q,
                k,
                v,
                causal=True,
                window_size=self.window_size,
                global_tokens=self.global_attention_tokens,
            )
        else:
            cache, cache_layer = kv_cache, self.layer_idx
            get_attention_layer = getattr(kv_cache, "get_attention_layer", None)
            if get_attention_layer is not None:
                cache, cache_layer = get_attention_layer(
                    self.layer_idx, window_size=self.window_size,
                    global_tokens=self.global_attention_tokens,
                )
            k_cache, v_cache = cache.get_layer_cache(cache_layer)
            page_table = cache.get_page_table(cache_layer)
            cache_position = cache.get_cache_position()
            max_cache_length = cache.get_required_position(num_tokens)
            y = flash_attn.flash_attn_with_kvcache(
                q,
                k_cache,
                v_cache,
                k=k,
                v=v,
                cache_seqlens=cache.cache_seqlens,
                causal=True,
                cache_position=cache_position,
                page_table=page_table,
                query_lengths=cache.query_lengths,
                query_lengths_device=cache.query_lengths_tensor,
                query_lengths_trusted=cache.query_metadata_validated_at_update,
                max_cache_length=max_cache_length,
                window_size=self.window_size,
                global_tokens=self.global_attention_tokens,
            )
            cache.mark_layer_written(cache_layer)

        return self.c_proj(y.contiguous().view(batch_size, num_tokens, -1))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = config.mlp_activation
        if self.activation == "swiglu":
            self.hidden_size = swiglu_hidden_size(
                config.n_embd,
                config.mlp_hidden_mult,
            )
            self.c_fc = Linear(config.n_embd, 2 * self.hidden_size, bias=False)
        elif self.activation in {"relu2", "gelu"}:
            self.hidden_size = 4 * config.n_embd
            self.c_fc = Linear(config.n_embd, self.hidden_size, bias=False)
        else:
            raise ValueError(f"Unsupported mlp_activation: {self.activation}")
        self.c_proj = Linear(self.hidden_size, config.n_embd, bias=False)

    def forward(self, x):
        if self.activation == "swiglu":
            up, gate = self.c_fc(x).chunk(2, dim=-1)
            x = up * F.silu(gate)
        else:
            x = self.c_fc(x)
            x = F.relu(x).square() if self.activation == "relu2" else F.gelu(x)
        return self.c_proj(x)


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.post_attention_layernorm = RMSNorm(config.n_embd, eps=config.norm_eps)

    def forward(self, x, cos_sin, kv_cache):
        x = x + self.attn(self.input_layernorm(x), cos_sin, kv_cache)
        return x + self.mlp(self.post_attention_layernorm(x))
