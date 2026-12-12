"""Shared FlashAttention 2, FlashAttention 3, and PyTorch SDPA interface."""
import logging
import os
from dataclasses import dataclass
from functools import cache
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right


logger = logging.getLogger(__name__)
BACKEND_ENV = "NANOCHAT_ATTENTION_BACKEND"
ATTENTION_BACKENDS = ("auto", "fa2", "fa2-torch", "fa3", "sdpa")


@dataclass(frozen=True)
class AttentionBackend:
    name: str
    implementation: ModuleType | None = None


SDPA = AttentionBackend("sdpa")
TORCH_FA2 = AttentionBackend("fa2-torch")


def add_attention_backend_argument(parser):
    parser.add_argument(
        "--attention-backend", choices=ATTENTION_BACKENDS,
        help=f"Attention backend (default: ${BACKEND_ENV}, or auto)",
    )


@cache
def _load_flash_attention_2():
    import flash_attn as implementation

    return implementation


@cache
def _load_flash_attention_3(device):
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from kernels import get_kernel, has_kernel

    with torch.cuda.device(device):
        major, _ = torch.cuda.get_device_capability(device)
        if major == 9:
            return get_kernel("varunneal/flash-attention-3").flash_attn_interface
        hf_kernel = "kernels-community/flash-attn3"
        if has_kernel(hf_kernel):
            return get_kernel(hf_kernel).flash_attn_interface
    return None


def _check_backend(backend, capability, dtype, head_dim):
    if capability[0] not in (8, 9):
        raise RuntimeError(f"unsupported GPU compute capability {capability[0]}.{capability[1]}")
    if not 0 < head_dim <= 256:
        raise RuntimeError(f"head dimension {head_dim} must be between 1 and 256")
    if backend == "fa3" and head_dim % 8:
        raise RuntimeError(f"FA3 requires a head dimension divisible by 8, got {head_dim}")
    supported_dtypes = (torch.bfloat16,) if backend == "fa3" else (torch.bfloat16, torch.float16)
    if dtype not in supported_dtypes:
        expected = ", ".join(str(value) for value in supported_dtypes)
        raise RuntimeError(f"unsupported dtype {dtype} (expected {expected})")


def resolve_attention_backend(device, dtype, head_dim, requested=None):
    """Resolve once before compiling or running the model on its target device."""
    if requested is None:
        requested = os.environ.get(BACKEND_ENV, "auto")
    if requested not in ATTENTION_BACKENDS:
        choices = ", ".join(ATTENTION_BACKENDS)
        raise ValueError(f"Invalid attention backend {requested!r}. Choose one of {choices}.")
    if requested == "sdpa":
        return SDPA

    device = torch.device(device)
    if device.type != "cuda":
        if requested == "auto":
            return SDPA
        raise RuntimeError(f"Attention backend {requested} requires a CUDA device, got {device}.")
    try:
        capability = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError) as error:
        if requested != "auto":
            raise RuntimeError(f"Attention backend {requested} cannot use {device}: {error}") from error
        logger.info("CUDA capability check failed for %s. Using SDPA. %s", device, error)
        return SDPA

    if requested == TORCH_FA2.name:
        _check_backend(requested, capability, dtype, head_dim)
        if not torch.backends.cuda.is_flash_attention_available():
            raise RuntimeError("fa2-torch requires PyTorch built with CUDA FlashAttention.")
        return TORCH_FA2

    candidates = ("fa3", "fa2") if requested == "auto" else (requested,)
    for backend in candidates:
        try:
            _check_backend(backend, capability, dtype, head_dim)
            implementation = _load_flash_attention_3(device) if backend == "fa3" else _load_flash_attention_2()
            if implementation is None:
                raise RuntimeError("no compatible kernel build was found")
            required_functions = ("flash_attn_func", "flash_attn_with_kvcache")
            if not all(callable(getattr(implementation, name, None)) for name in required_functions):
                raise RuntimeError("the installed kernel is missing the required attention interfaces")
        except Exception as error:
            message = f"Attention backend {backend} is unavailable on {device}: {error}"
            if requested != "auto":
                raise RuntimeError(message) from error
            logger.info("%s", message)
            continue
        return AttentionBackend(backend, implementation)

    return SDPA


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    # Full context, same length
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Need explicit mask for sliding window/chunk inference
    device = q.device
    # For chunk inference (Tq != Tk), is_causal is not aligned to cache position => build an explicit bool mask
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    # sliding window (left)
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def _torch_fa2_attention(q, k, v, causal, window_size, enable_gqa):
    """Run the fused PyTorch FlashAttention-2 kernel, including cached decode."""
    query_length = q.size(2)
    key_length = k.size(2)
    left, right = window_size
    mask = None
    if causal and query_length == 1:
        # The single query sits at the end of the cache and can see all selected keys.
        if 0 <= left < key_length - 1:
            k = k[:, :, -(left + 1):, :]
            v = v[:, :, -(left + 1):, :]
        causal = False
    elif 0 <= left < key_length - 1 or (not causal and 0 <= right < query_length - 1):
        raise RuntimeError("fa2-torch requires full attention for multi-token queries. Use --window-pattern=L.")
    elif causal and query_length != key_length:
        mask = causal_lower_right(query_length, key_length)
        causal = False

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=enable_gqa)


def _pytorch_attention(q, k, v, causal, window_size, backend):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    if backend == TORCH_FA2:
        output = _torch_fa2_attention(q, k, v, causal, window_size, enable_gqa)
    else:
        output = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return output.transpose(1, 2)


# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1), *, backend=None):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    if backend is None:
        backend = resolve_attention_backend(q.device, q.dtype, q.size(-1))
    if backend.implementation is not None:
        return backend.implementation.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    return _pytorch_attention(q, k, v, causal, window_size, backend)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1), *, backend=None):
    """
    Flash Attention with KV cache for inference.

    Each backend updates k_cache/v_cache in-place when new keys and values are provided.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    if backend is None:
        backend = resolve_attention_backend(q.device, q.dtype, q.size(-1))
    if backend.implementation is not None:
        return backend.implementation.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    # The PyTorch implementations manage the KV cache explicitly.
    T_new = q.size(1)
    pos = cache_seqlens[0].item()  # assume uniform position across batch

    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k
        v_cache[:, pos:pos+T_new, :, :] = v

    # Get full cache up to current position + new tokens
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    return _pytorch_attention(q, k_full, v_full, causal, window_size, backend)


# =============================================================================
# Export the shared attention interface.
# =============================================================================
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
