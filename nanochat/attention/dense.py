"""Projection and attention operations shared by dense and latent attention."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn

from .fa2_train import packed_fa2


_HEAD_WEIGHT_FP32_TILE_ELEMENTS = 1 << 24


def _fp32_head_weight_gradient(dy, x):
    # The BF16-input GEMM's FP32 storage does not guarantee the tested FP32
    # reduction. Convert quantized operands explicitly and bound dy's temporary
    # along vocabulary rows, keeping each token reduction intact.
    previous = torch.get_float32_matmul_precision()
    strict_cuda = x.is_cuda and previous != "highest"
    if strict_cuda:
        torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            if dy.numel() <= _HEAD_WEIGHT_FP32_TILE_ELEMENTS:
                return dy.float().T @ x32
            rows = max(1, _HEAD_WEIGHT_FP32_TILE_ELEMENTS // max(1, dy.size(0)))
            dw = x32.new_empty((dy.size(1), x.size(1)))
            for start in range(0, dy.size(1), rows):
                end = min(start + rows, dy.size(1))
                torch.mm(dy[:, start:end].float().T, x32, out=dw[start:end])
            return dw
    finally:
        if strict_cuda:
            torch.set_float32_matmul_precision(previous)


# Keep the two backward matmuls opaque to Inductor so the input-gradient
# path does not materialize a second full copy of the CE gradient.
@torch.library.custom_op("nanochat::bf16_head_backward", mutates_args=())
def _bf16_head_backward(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor,
                        need_x: bool, need_w: bool) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x.new_empty(0)
    if need_x:
        dx = (torch.mm(dy.float(), w.float()) if x.device.type == "cpu"
              else torch.mm(dy, w, out_dtype=torch.float32)).to(x.dtype)
    dw = (_fp32_head_weight_gradient(dy, x) if need_w
          else x.new_empty(0, dtype=torch.float32))
    return dx, dw


@_bf16_head_backward.register_fake
def _bf16_head_backward_shape(dy, x, w, need_x, need_w):
    return (x.new_empty(x.shape if need_x else (0,)),
            w.new_empty(w.shape if need_w else (0,), dtype=torch.float32))


class _HeadProjection(torch.autograd.Function):
    """Keep long vocabulary and token reductions independent of BF16 split-K rounding."""

    @staticmethod
    def forward(ctx, x, weight):
        w = weight.to(x.dtype)
        ctx.save_for_backward(x, w)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dy = grad.reshape(-1, w.size(0))
        need_x, need_w = ctx.needs_input_grad
        dx, dw = _bf16_head_backward(dy, x.reshape(-1, w.size(1)), w, need_x, need_w)
        return dx.view_as(x) if need_x else None, dw if need_w else None


class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    fp32_backward = False
    fp32_cpu_backward = False

    def forward(self, x):
        precise_backward = self.fp32_backward if x.is_cuda else x.device.type == "cpu" and self.fp32_cpu_backward
        if (precise_backward and torch.is_grad_enabled()
                and x.dtype == torch.bfloat16 and self.weight.dtype == torch.float32):
            return _HeadProjection.apply(x, self.weight)
        return F.linear(x, self.weight.to(dtype=x.dtype))


def apply_rotary_emb(x, cos, sin):
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


def _affine_rms_norm(x, weight, eps):
    return F.rms_norm(x.float(), (weight.numel(),), weight.float(), eps).to(x.dtype)


class LearnedRMSNorm(nn.RMSNorm):
    """Affine RMSNorm using FP32 statistics and activation-dtype output."""

    def __init__(self, width, eps=1e-6):
        super().__init__(width, eps=eps)

    def forward(self, x):
        normalize = getattr(self, "compiled_norm", _affine_rms_norm) if self.training else _affine_rms_norm
        return normalize(x, self.weight, self.eps)


class AttentionBase(nn.Module):

    def forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
                document_mask=None, *, _validated_pos=None, _observe_qk=None, _store_only=False):
        dropout_p = self.attention_dropout if self.training and kv_cache is None else 0.0
        B, T, _ = x.shape
        scale_kwargs = {}
        if (type(self) is CausalSelfAttention and self.q_norm is None and self.training and kv_cache is None
                and self.n_head != self.n_kv_head and x.is_cuda and x.dtype == torch.bfloat16
                and document_mask is None and _observe_qk is None
                and (window_size[0] < 0 or window_size[0] >= T - 1)
                and attention_backend is not None and attention_backend.name in ("fa2", "sdpa")):
            # Both Flash kernels use exp2. With scale * log2(e) == 1 the
            # score and row maximum cannot round differently when scaled
            # before vs after subtraction. Keep the standard Q/K gains
            # through the existing project() and evidence interfaces.
            scale_kwargs["_softmax_scale"] = math.log(2.0)
        if self.training and kv_cache is None and hasattr(self, "compiled_projection"):
            q, k, v = self.compiled_projection(self, x, cos_sin, **scale_kwargs)
        else:
            q, k, v = self.project(x, cos_sin, **scale_kwargs)
        if _observe_qk is not None:
            _observe_qk(q, k)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None and attention_backend is not None and attention_backend.name == "fa2" and document_mask is not None:
            y = packed_fa2(q, k, v, document_mask, window_size, dropout_p,
                           deterministic=getattr(self, "fa2_deterministic", False))
        elif kv_cache is None:
            # Training: causal attention with optional sliding window
            if self.training and getattr(self, "fa2_deterministic", False):
                scale_kwargs["deterministic"] = True
            y = flash_attn.flash_attn_func(
                q, k, v, causal=True, window_size=window_size, backend=attention_backend,
                _document_mask=document_mask, dropout_p=dropout_p, **scale_kwargs,
            )
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            if hasattr(kv_cache, "store_quantized"):
                k_cache, v_cache = kv_cache.store_quantized(self.layer_idx, k, v, _validated_pos)
                # The existing backend writes the current slice. Avoid overlapping copies.
                k, v = k_cache[:, -T:].clone(), v_cache[:, -T:].clone()
            else:
                k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
                backend=attention_backend,
                _validated_pos=_validated_pos, _store_only=_store_only,
            )
            if _store_only:
                return None

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        return self.project_output(x, y)

    def project_output(self, x, y):
        return self.c_proj(y)


class CausalSelfAttention(AttentionBase):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.attention_head_dim
        if config.position is not None:
            self.rotary_dim = int(self.head_dim * config.position.partial_rotary_factor)
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_head * self.head_dim, self.n_embd, bias=False)
        self.minimind3 = config.text_profile == "minimind3"
        # A specialized project() may implement its own Q/K normalization.
        learned_qk = config.uses_learned_rms_norm and type(self).project is CausalSelfAttention.project
        self.q_norm = LearnedRMSNorm(self.head_dim, config.rms_norm_eps) if learned_qk else None
        self.k_norm = LearnedRMSNorm(self.head_dim, config.rms_norm_eps) if learned_qk else None

    @torch.no_grad()
    def prepack_inference_qkv(self, dtype):
        """Cache a single projection on a private eval model. Keep all checkpoint keys."""
        if type(self) is not CausalSelfAttention or self.training:
            raise ValueError("QKV prepacking requires native dense eval attention")
        projections = (self.c_q, self.c_k, self.c_v)
        if any(type(projection) is not Linear for projection in projections):
            raise ValueError("QKV prepacking requires unwrapped projections; merge adapters first")
        weights = tuple(projection.weight for projection in projections)
        if any(w.is_inference() for w in weights):
            raise ValueError("Load QKV weights outside inference_mode so mutations can be detected")
        packed = torch.cat([w.to(dtype=dtype) for w in weights])
        self.register_buffer("_packed_qkv", packed, persistent=False)
        self._qkv_sources = tuple((w, w._version) for w in weights)
        self._qkv_rows = tuple(w.size(0) for w in weights)
        return packed.numel() * packed.element_size()

    def _project_qkv(self, x):
        return self.c_q(x), self.c_k(x), self.c_v(x)

    def project(self, x, cos_sin, *, _softmax_scale=None):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D), the FlashAttention layout.
        if hasattr(self, "_qkv_sources"):
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("Prepacked QKV requires eval with gradients disabled")
            weights = (self.c_q.weight, self.c_k.weight, self.c_v.weight)
            if any(w is not src or w._version != version
                   for w, (src, version) in zip(weights, self._qkv_sources)):
                raise RuntimeError("QKV weights changed after prepacking, reload the inference model")
            q, k, v = F.linear(x, self._packed_qkv).split(self._qkv_rows, dim=-1)
        else:
            q, k, v = self._project_qkv(x)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_kv_head, self.head_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        if self.minimind3:
            q = apply_rotary_emb(self.q_norm(q).float(), cos, -sin).to(q.dtype)
            k = apply_rotary_emb(self.k_norm(k).float(), cos, -sin).to(k.dtype)
            return q, k, v
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        rotary = getattr(self, "rotary_dim", self.head_dim)
        if rotary == self.head_dim:
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        else:
            cos, sin = cos[..., :rotary // 2], sin[..., :rotary // 2]
            q = torch.cat((apply_rotary_emb(q[..., :rotary], cos, sin), q[..., rotary:]), -1)
            k = torch.cat((apply_rotary_emb(k[..., :rotary], cos, sin), k[..., rotary:]), -1)
        if self.q_norm is None:
            q, k = F.rms_norm(q, (self.head_dim,)), F.rms_norm(k, (self.head_dim,))
        gain = 1.2
        if _softmax_scale is not None:
            # (gain Q) (gain K)^T / sqrt(D) with just one BF16 rounding.
            q_gain = gain * gain * self.head_dim ** -0.5 / _softmax_scale
            return q * q_gain, k, v
        return q * gain, k * gain, v
