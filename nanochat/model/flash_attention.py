"""
Unified Flash Attention interface with automatic FA2/FA3/SDPA switching.

Exports a full-context-compatible subset of the FA3 API and falls back to
PyTorch SDPA on incompatible CUDA GPUs, MPS, and CPU.

Usage (drop-in replacement for FA3):
    from nanochat.model.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import torch
import torch.nn.functional as F

# =============================================================================
# Detection: Try to load FA3 on CUDA GPUs
# =============================================================================
_FA3_UNAVAILABLE_REASON = None
_FA2_UNAVAILABLE_REASON = None


def _is_fa3_capability_supported(capability):
    """The imported Hopper FA3 interface is safe only on sm90."""
    major, _minor = capability
    return major == 9


def _load_flash_attention_3():
    """Try to load a locally installed Flash Attention 3 module."""
    global _FA3_UNAVAILABLE_REASON
    if os.environ.get("NANOCHAT_DISABLE_FA3") == "1":
        _FA3_UNAVAILABLE_REASON = "disabled by NANOCHAT_DISABLE_FA3"
        return None
    if not torch.cuda.is_available():
        _FA3_UNAVAILABLE_REASON = "CUDA was unavailable when the module was imported"
        return None
    try:
        capability = torch.cuda.get_device_capability()
        # flash_attn_interface is the Hopper FA3 interface. Importability alone
        # is not a kernel-compatibility probe: Ampere/Ada can import a wheel and
        # still fail at first launch, while Blackwell needs a matching FA4/new
        # build. Keep the automatic path strictly on sm90.
        if not _is_fa3_capability_supported(capability):
            _FA3_UNAVAILABLE_REASON = (
                f"GPU sm{capability[0]}{capability[1]} is unsupported; "
                "this FA3 interface requires sm90"
            )
            return None
        import flash_attn_interface

        _FA3_UNAVAILABLE_REASON = None
        return flash_attn_interface

    except ModuleNotFoundError as exc:
        _FA3_UNAVAILABLE_REASON = (
            "optional flash_attn_interface module is not installed"
            if exc.name == "flash_attn_interface"
            else f"flash_attn_interface dependency {exc.name!r} is not installed"
        )
        return None
    except Exception as exc:
        _FA3_UNAVAILABLE_REASON = f"flash_attn_interface import failed with {type(exc).__name__}"
        return None


def _load_flash_attention_2():
    """Try to load the optional FA2 package for full-context attention."""
    global _FA2_UNAVAILABLE_REASON
    if not torch.cuda.is_available():
        _FA2_UNAVAILABLE_REASON = "CUDA was unavailable when the module was imported"
        return None
    try:
        import flash_attn

        if not callable(getattr(flash_attn, "flash_attn_func", None)):
            _FA2_UNAVAILABLE_REASON = "installed flash_attn module has no callable flash_attn_func"
            return None
        _FA2_UNAVAILABLE_REASON = None
        return flash_attn
    except ModuleNotFoundError as exc:
        _FA2_UNAVAILABLE_REASON = (
            "optional flash_attn package is not installed"
            if exc.name == "flash_attn"
            else f"flash_attn dependency {exc.name!r} is not installed"
        )
        return None
    except Exception as exc:
        _FA2_UNAVAILABLE_REASON = f"flash_attn import failed with {type(exc).__name__}"
        return None


_fa3 = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None
_fa2 = _load_flash_attention_2()
HAS_FA2 = _fa2 is not None

# Process-local policy. None enables capability- and dtype-driven dispatch.
_override_impl = None
_ATTENTION_BACKENDS = frozenset({"auto", "fa2", "fa3", "sdpa"})


_dispatch_trace = None


@contextmanager
def trace_attention_dispatch():
    """Capture actual wrapper routes for an isolated benchmark, including worker calls."""
    global _dispatch_trace
    if _dispatch_trace is not None:
        raise RuntimeError("attention dispatch tracing is already active")
    routes = set()
    _dispatch_trace = routes
    try:
        yield routes
    finally:
        _dispatch_trace = None


def _record_attention_dispatch(route):
    trace = _dispatch_trace
    if trace is not None:
        trace.add(route)


def _normalise_attention_backend(backend):
    if backend is None:
        return "auto"
    if not isinstance(backend, str):
        raise TypeError("attention backend must be one of: auto, fa2, fa3, sdpa")
    backend = backend.strip().lower()
    if backend not in _ATTENTION_BACKENDS:
        supported = ", ".join(sorted(_ATTENTION_BACKENDS))
        raise ValueError(f"attention backend must be one of: {supported}")
    return backend


def available_attention_backends():
    """Return implemented attention backends available in this process.

    ``sdpa`` is always available through PyTorch. FA2/FA3 are exposed only
    when compatible optional modules were imported. There is intentionally no
    Triton label here: this repository does not currently ship a Triton
    attention kernel, and reporting one would turn a benchmark into a false
    claim.
    """
    return tuple(
        backend
        for backend, available in (
            ("sdpa", True),
            ("fa2", HAS_FA2),
            ("fa3", HAS_FA3),
        )
        if available
    )


def current_attention_backend():
    """Return the configured backend policy, without probing input tensors."""
    if _override_impl is not None:
        return _override_impl
    if HAS_FA3:
        return "fa3"
    return "fa2" if HAS_FA2 else "sdpa"


def supports_ragged_kv_queries():
    """Whether the configured policy allows the paged SDPA fallback."""
    return _override_impl in (None, "sdpa")


@contextmanager
def attention_backend(backend):
    """Temporarily force ``fa2``/``fa3``/``sdpa`` or restore automatic selection.

    The policy is process-local. Change it only while model forwards are idle.
    """
    global _override_impl
    backend = _normalise_attention_backend(backend)
    if backend == "fa3" and not HAS_FA3:
        raise RuntimeError(
            "cannot force FA3 because no compatible FA3 module is loaded: "
            f"{_FA3_UNAVAILABLE_REASON or 'reason unavailable'}"
        )
    if backend == "fa2" and not HAS_FA2:
        raise RuntimeError(
            "cannot force FA2 because no compatible FA2 module is loaded: "
            f"{_FA2_UNAVAILABLE_REASON or 'reason unavailable'}"
        )
    previous = _override_impl
    _override_impl = None if backend == "auto" else backend
    try:
        yield current_attention_backend()
    finally:
        _override_impl = previous


def can_use_fa3_for(*, device, dtype, head_dim):
    """Return the runtime FA3 eligibility shared by callers and diagnostics."""
    if _override_impl in {"sdpa", "fa2"} or not HAS_FA3:
        return False
    if _override_impl not in {None, "fa3"}:
        raise ValueError("attention implementation override must be 'fa2', 'fa3', 'sdpa', or None")
    device = torch.device(device)
    if device.type != "cuda" or dtype != torch.bfloat16:
        return False
    if isinstance(head_dim, bool) or not isinstance(head_dim, int):
        return False
    if head_dim <= 0 or head_dim > 256 or head_dim % 8:
        return False
    try:
        capability = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError, ValueError):
        return False
    return _is_fa3_capability_supported(capability)


def _fa2_device_ineligibility(device):
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError, ValueError):
        return f"could not query the CUDA capability for {device}"
    # The NVIDIA FA2 C++ entrypoint rejects pre-Ampere devices, even if the
    # wheel imports successfully and the activation dtype is FP16.
    if major < 8:
        return f"GPU sm{major}{minor} is unsupported; FA2 requires Ampere (sm80) or newer"
    return None


def can_use_fa2_for(*, device, dtype, head_dim):
    """Return whether the optional FA2 full-context kernel is eligible."""
    if _override_impl in {"sdpa", "fa3"} or not HAS_FA2:
        return False
    if _override_impl not in {None, "fa2"}:
        raise ValueError("attention implementation override must be 'fa2', 'fa3', 'sdpa', or None")
    device = torch.device(device)
    if device.type != "cuda" or dtype not in {torch.bfloat16, torch.float16}:
        return False
    if isinstance(head_dim, bool) or not isinstance(head_dim, int):
        return False
    return (
        0 < head_dim <= 256 and head_dim % 8 == 0
        and _fa2_device_ineligibility(device) is None
    )


def fa2_kvcache_ineligibility(*, device, dtype, head_dim, page_size=None, global_tokens=0):
    """Explain availability of the NVIDIA FA2 KV-cache entrypoint, independent of policy."""
    if global_tokens:
        return "global-token masks require the explicit SDPA reference path"
    if not HAS_FA2 or not callable(getattr(_fa2, "flash_attn_with_kvcache", None)):
        return _FA2_UNAVAILABLE_REASON or "flash_attn exposes no callable FA2 KV-cache kernel"
    device = torch.device(device)
    if device.type != "cuda":
        return f"FA2 KV cache requires CUDA, got {device.type}"
    if dtype not in {torch.float16, torch.bfloat16}:
        return f"FA2 KV cache requires FP16 or BF16, got {dtype}"
    if type(head_dim) is not int or not 0 < head_dim <= 256 or head_dim % 8:
        return "FA2 KV-cache head dim must be in [8, 256] and divisible by 8"
    if page_size is not None and (page_size < 256 or page_size % 256):
        return "FA2 KV-cache page size must be a multiple of 256"
    return _fa2_device_ineligibility(device)


def _fa2_kvcache_layout_ineligibility(q, k_cache, v_cache, k, v, cache_seqlens, page_table):
    if not all(isinstance(cache, torch.Tensor) and cache.ndim == 4 and cache.is_contiguous()
               for cache in (k_cache, v_cache)):
        return "FA2 requires contiguous rank-4 K/V cache storage"
    if any(not isinstance(tensor, torch.Tensor) or tensor.ndim != 4
           or tensor.device != q.device or tensor.dtype != q.dtype or tensor.stride(-1) != 1
           for tensor in (q, k_cache, v_cache, k, v) if tensor is not None):
        return "FA2 KV-cache tensors must share CUDA device/dtype and have contiguous head dimensions"
    if (not isinstance(cache_seqlens, torch.Tensor) or cache_seqlens.dtype != torch.int32
            or cache_seqlens.device != q.device or not cache_seqlens.is_contiguous()):
        return "FA2 requires contiguous int32 cache_seqlens on the query device"
    if page_table is not None and (
        not isinstance(page_table, torch.Tensor) or page_table.ndim != 2
        or page_table.dtype != torch.int32 or page_table.device != q.device
        or page_table.stride(-1) != 1
    ):
        return "FA2 requires an int32 block table on the query device with contiguous rows"
    return None


def explain_attention_backend(*, device, dtype, head_dim, global_tokens=0):
    """Return ``(backend, reason)`` for runtime selection diagnostics."""
    if _normalise_global_tokens(global_tokens):
        _require_global_token_sdpa()
        return "torch_sdpa", "global-token attention uses an explicit dense mask"
    if can_use_fa3_for(device=device, dtype=dtype, head_dim=head_dim):
        return "flash_attention_3", "FA3 is installed and runtime-compatible"
    if can_use_fa2_for(device=device, dtype=dtype, head_dim=head_dim):
        return "flash_attention_2", "FA2 is installed and runtime-compatible"
    if _override_impl == "sdpa":
        return "torch_sdpa", "SDPA was explicitly selected by configuration"
    runtime_device = torch.device(device)
    if runtime_device.type != "cuda":
        return "torch_sdpa", f"FlashAttention requires CUDA, got {runtime_device.type}"
    if dtype not in {torch.bfloat16, torch.float16}:
        return "torch_sdpa", f"FlashAttention requires bf16/fp16, got {dtype}"
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        return "torch_sdpa", f"invalid attention head_dim={head_dim!r}"
    if head_dim > 256 or head_dim % 8:
        return (
            "torch_sdpa",
            f"FlashAttention head_dim must be <=256 and divisible by 8, got {head_dim}",
        )
    unavailable = []
    if not HAS_FA3:
        unavailable.append(f"FA3 unavailable: {_FA3_UNAVAILABLE_REASON or 'reason unavailable'}")
    if not HAS_FA2:
        unavailable.append(f"FA2 unavailable: {_FA2_UNAVAILABLE_REASON or 'reason unavailable'}")
    elif _override_impl != "fa3":
        device_reason = _fa2_device_ineligibility(runtime_device)
        if device_reason is not None:
            unavailable.append(f"FA2 unavailable: {device_reason}")
    return "torch_sdpa", "; ".join(unavailable) or "no compatible FlashAttention backend"


def resolve_attention_backend(*, device, dtype, head_dim, global_tokens=0):
    """Return the full-context backend selected for a runtime tensor shape."""
    backend, _reason = explain_attention_backend(
        device=device,
        dtype=dtype,
        head_dim=head_dim,
        global_tokens=global_tokens,
    )
    return backend


def _can_use_fa3(*tensors):
    """Select FA3 from the tensors in this call, never from import-time state."""
    present = [tensor for tensor in tensors if tensor is not None]
    if not present or not all(isinstance(tensor, torch.Tensor) for tensor in present):
        return False
    first = present[0]
    if not can_use_fa3_for(
        device=first.device,
        dtype=first.dtype,
        head_dim=first.shape[-1] if first.ndim else 0,
    ):
        return False
    if any(tensor.device != first.device or tensor.dtype != first.dtype for tensor in present[1:]):
        return False
    return not any(tensor.ndim != 4 for tensor in present)


def _can_use_fa2(*tensors):
    """Select the optional FA2 full-context kernel from call tensors."""
    present = [tensor for tensor in tensors if tensor is not None]
    if not present or not all(isinstance(tensor, torch.Tensor) for tensor in present):
        return False
    first = present[0]
    if not can_use_fa2_for(
        device=first.device,
        dtype=first.dtype,
        head_dim=first.shape[-1] if first.ndim else 0,
    ):
        return False
    if any(tensor.device != first.device or tensor.dtype != first.dtype for tensor in present[1:]):
        return False
    return not any(tensor.ndim != 4 for tensor in present)


def _raise_if_forced_full_attention_is_ineligible(*tensors):
    if _override_impl not in {"fa2", "fa3"}:
        return
    present = [tensor for tensor in tensors if isinstance(tensor, torch.Tensor)]
    if present and present[0].ndim:
        backend, reason = explain_attention_backend(
            device=present[0].device,
            dtype=present[0].dtype,
            head_dim=present[0].shape[-1],
        )
        expected = "flash_attention_2" if _override_impl == "fa2" else "flash_attention_3"
        if backend == expected:
            reason = (
                "input tensors are not jointly eligible: all q/k/v tensors "
                "must be rank-4 and share device and dtype"
            )
    else:
        reason = "attention inputs must be non-empty rank-4 tensors"
    raise RuntimeError(
        f"forced {_override_impl.upper()} could not execute flash_attn_func: {reason}"
    )


# Correctness backend for dense-padded mixed prefill/decode rows.  FA3's
# kvcache API accepts a uniform query width; true packed/varlen IFB needs a
# dedicated kernel and scheduler representation.  Keep this label explicit so
# callers and diagnostics cannot mistake the portable SDPA path for the final
# production-throughput backend.
RAGGED_KV_ATTENTION_BACKEND = "sdpa_reference_padded"

_INTEGER_DTYPES = frozenset(
    {
        torch.int32,
        torch.int64,
    }
)


# =============================================================================
# SDPA helpers
# =============================================================================
def _assert_cache_index_condition(condition, message):
    """Fail closed on invalid device-side cache metadata without a CUDA sync."""
    condition = torch.all(condition)
    if condition.device.type == "cuda":
        torch._assert_async(condition)
    elif not bool(condition):
        raise RuntimeError(message)


def _validate_cache_seqlens(cache_seqlens, batch_size, *, device=None, label="cache_seqlens"):
    if not isinstance(cache_seqlens, torch.Tensor):
        raise TypeError(f"{label} must be a tensor")
    if cache_seqlens.ndim != 1 or cache_seqlens.numel() != batch_size:
        raise ValueError(f"{label} must have shape ({batch_size},)")
    if cache_seqlens.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{label} must contain int32 or int64 positions")
    if device is not None and cache_seqlens.device != device:
        raise ValueError(f"{label} must be on device {device}")


def _validate_dense_kvcache_inputs(q, k_cache, v_cache, k, v, cache_seqlens):
    """Fail closed before a native backend can dereference dense-cache metadata."""
    B, T_new, H, D = q.shape
    if not isinstance(k_cache, torch.Tensor) or not isinstance(v_cache, torch.Tensor):
        raise TypeError("dense KV cache must contain tensors")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("dense KV cache must have shape (batch, tokens, heads, dim)")
    cache_batch, cache_capacity, num_kv_heads, cache_head_dim = k_cache.shape
    if min(cache_batch, cache_capacity, num_kv_heads, cache_head_dim) <= 0:
        raise ValueError("dense KV cache dimensions must all be positive")
    if cache_batch != B:
        raise ValueError(f"dense KV cache batch must equal q batch ({B})")
    if cache_head_dim != D or H % num_kv_heads != 0:
        raise ValueError("dense KV cache heads/dimensions are incompatible with q")
    if k_cache.device != q.device or v_cache.device != q.device:
        raise ValueError("dense KV cache and q must be on the same device")
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise TypeError("dense KV cache and q must have the same dtype")

    appending = k is not None
    if appending:
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise TypeError("dense KV append k/v must be tensors")
        expected_shape = (B, T_new, num_kv_heads, cache_head_dim)
        if tuple(k.shape) != expected_shape or tuple(v.shape) != expected_shape:
            raise ValueError(
                "dense KV append k/v must match q batch/query dimensions and cache heads/dim"
            )
        if k.device != q.device or v.device != q.device:
            raise ValueError("dense KV append k/v and q must be on the same device")
        if k.dtype != q.dtype or v.dtype != q.dtype:
            raise TypeError("dense KV append k/v and q must have the same dtype")

    _validate_cache_seqlens(cache_seqlens, B, device=q.device)
    starts = cache_seqlens.to(dtype=torch.long)
    required_ends = starts + (T_new if appending else 0)
    _assert_cache_index_condition(starts >= 0, "dense KV cache_seqlens must be non-negative")
    _assert_cache_index_condition(
        required_ends <= cache_capacity,
        "dense KV sequence lengths exceed cache capacity",
    )


def _validate_paged_kvcache_inputs(
    q,
    k_cache,
    v_cache,
    k,
    v,
    cache_seqlens,
    page_table,
    max_cache_length,
):
    """Validate every paged-cache address a native kernel may dereference.

    Value checks stay on the metadata device.  On CUDA, the asynchronous
    assertions are enqueued before native dispatch and preserve the no-host-sync
    decode path while failing closed before an invalid kernel can consume the
    page table.
    """
    B, T_new, H, D = q.shape
    if not isinstance(k_cache, torch.Tensor) or not isinstance(v_cache, torch.Tensor):
        raise TypeError("paged KV blocks must be tensors")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("paged KV blocks must have shape (pages, page_size, heads, dim)")
    num_physical_pages, page_size, num_kv_heads, cache_head_dim = k_cache.shape
    if min(num_physical_pages, page_size, num_kv_heads, cache_head_dim) <= 0:
        raise ValueError("paged KV block dimensions must all be positive")
    if cache_head_dim != D or H % num_kv_heads != 0:
        raise ValueError("paged KV heads/dimensions are incompatible with q")
    if k_cache.device != q.device or v_cache.device != q.device:
        raise ValueError("paged KV blocks and q must be on the same device")
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise TypeError("paged KV blocks and q must have the same dtype")

    appending = k is not None
    if appending:
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise TypeError("paged KV append k/v must be tensors")
        expected_shape = (B, T_new, num_kv_heads, cache_head_dim)
        if tuple(k.shape) != expected_shape or tuple(v.shape) != expected_shape:
            raise ValueError(
                "paged KV append k/v must match q batch/query dimensions and cache heads/dim"
            )
        if k.device != q.device or v.device != q.device:
            raise ValueError("paged KV append k/v and q must be on the same device")
        if k.dtype != q.dtype or v.dtype != q.dtype:
            raise TypeError("paged KV append k/v and q must have the same dtype")

    starts = cache_seqlens.to(device=q.device, dtype=torch.long)
    required_ends = starts + (T_new if appending else 0)
    logical_capacity = page_table.size(1) * page_size
    _assert_cache_index_condition(
        starts >= 0,
        "paged KV cache_seqlens must be non-negative",
    )
    _assert_cache_index_condition(
        required_ends <= logical_capacity,
        "paged KV sequence lengths exceed the logical page-table capacity",
    )
    if max_cache_length is not None:
        if max_cache_length > logical_capacity:
            raise ValueError(
                f"max_cache_length {max_cache_length} exceeds paged KV capacity {logical_capacity}"
            )
        _assert_cache_index_condition(
            required_ends <= max_cache_length,
            "paged KV sequence lengths exceed max_cache_length",
        )

    # A page table may legitimately retain -1 in unused trailing slots. Check
    # exactly the logical pages that contain committed history or this append.
    logical_pages = torch.arange(page_table.size(1), device=q.device, dtype=torch.long)
    required_pages = logical_pages.unsqueeze(0) * page_size < required_ends.unsqueeze(1)
    physical_pages_valid = (page_table >= 0) & (page_table < num_physical_pages)
    _assert_cache_index_condition(
        (~required_pages) | physical_pages_valid,
        "paged KV cache references an unallocated or invalid physical page",
    )
    return starts, required_ends, page_size, logical_capacity


def _normalise_window_size(window_size):
    """Validate an FA-style ``(left, right)`` causal attention window."""
    if window_size is None:
        return (-1, -1)
    if not isinstance(window_size, (tuple, list)) or len(window_size) != 2:
        raise TypeError("window_size must be a two-integer sequence or None")
    left, right = window_size
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (left, right)):
        raise TypeError("window_size must be a two-integer sequence or None")
    if left < -1 or right < -1:
        raise ValueError("window_size entries must be -1 or non-negative")
    if left == -1 and right not in {-1, 0}:
        raise ValueError("an unbounded left window only supports right=-1 or right=0")
    return left, right


def _normalise_global_tokens(global_tokens):
    if isinstance(global_tokens, bool) or not isinstance(global_tokens, int):
        raise TypeError("global_tokens must be a non-negative integer")
    if global_tokens < 0:
        raise ValueError("global_tokens must be a non-negative integer")
    return global_tokens


def _require_global_token_sdpa():
    if _override_impl in {"fa2", "fa3"}:
        raise RuntimeError(
            "forced FlashAttention cannot execute global-token attention; "
            "the global-token mask requires the SDPA reference path"
        )


def _window_mask(query_positions, key_positions, *, causal, window_size, global_tokens=0):
    """Return a broadcastable boolean mask for possibly local attention."""
    global_tokens = _normalise_global_tokens(global_tokens)
    left, right = window_size
    base_mask = torch.ones(
        query_positions.shape + (key_positions.size(-1),),
        dtype=torch.bool,
        device=query_positions.device,
    )
    if causal:
        base_mask &= key_positions <= query_positions[..., None]
    mask = base_mask.clone()
    if left != -1:
        mask &= key_positions >= (query_positions[..., None] - left)
    if right != -1:
        mask &= key_positions <= (query_positions[..., None] + right)
    if global_tokens:
        global_keys = key_positions < global_tokens
        global_queries = query_positions < global_tokens
        mask |= base_mask & (global_queries[..., None] | global_keys)
    return mask


def _sdpa_attention(q, k, v, enable_gqa, *, causal, window_size=(-1, -1), global_tokens=0):
    """
    Full-context SDPA attention.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window_size = _normalise_window_size(window_size)
    global_tokens = _normalise_global_tokens(global_tokens)

    if global_tokens == 0 and window_size == (-1, -1) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=enable_gqa)

    if global_tokens == 0 and window_size == (-1, -1) and (not causal or Tq == 1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Chunk inference has Tq != Tk, so is_causal is not aligned to the cache
    # position and needs an explicit mask. The same path handles local windows.
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device)
    col_idx = torch.arange(Tk, device=device)
    mask = _window_mask(
        row_idx,
        col_idx,
        causal=causal,
        window_size=window_size,
        global_tokens=global_tokens,
    )
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
    # Bottom-right causal alignment can leave leading queries fully masked when
    # Tq > Tk. Make their zero-output contract backend independent.
    visible = mask.any(dim=-1).view(1, 1, Tq, 1)
    return output.masked_fill(~visible, 0)


# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1), global_tokens=0):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    window_size = _normalise_window_size(window_size)
    global_tokens = _normalise_global_tokens(global_tokens)
    if global_tokens:
        _require_global_token_sdpa()
    if global_tokens == 0 and _can_use_fa3(q, k, v):
        assert _fa3 is not None
        _record_attention_dispatch("full_fa3")
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
    if global_tokens == 0 and _can_use_fa2(q, k, v):
        assert _fa2 is not None
        _record_attention_dispatch("full_fa2")
        return _fa2.flash_attn_func(
            q,
            k,
            v,
            dropout_p=0.0,
            causal=causal,
            window_size=window_size,
        )
    if global_tokens == 0:
        _raise_if_forced_full_attention_is_ineligible(q, k, v)

    _record_attention_dispatch("full_sdpa")
    # SDPA fallback: transpose (B, T, H, D) -> (B, H, T, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(
        q,
        k,
        v,
        enable_gqa,
        causal=causal,
        window_size=window_size,
        global_tokens=global_tokens,
    )
    return y.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    cache_seqlens=None,
    causal=False,
    window_size=(-1, -1),
    global_tokens=0,
    cache_position=None,
    page_table=None,
    query_lengths=None,
    query_lengths_device=None,
    query_lengths_trusted=False,
    max_cache_length=None,
):
    """
    Flash Attention with KV cache for inference.

    The native backends and SDPA fallback update k_cache/v_cache in-place.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        query_lengths: Optional host sequence with one valid query length per
            batch row. Rows are padded to ``q.size(1)``; padded K/V slots are
            not written and padded attention outputs are zero. A full-width
            uniform sequence can use a native fast path. Ragged values use the
            explicit SDPA correctness backend.
        query_lengths_device: Optional device mirror of ``query_lengths``.
            Supplying it avoids rebuilding and copying the same tiny length
            tensor once per transformer layer. Fast-path eligibility still
            comes from the host metadata, so this does not add a device-to-host
            synchronization.
        query_lengths_trusted: Internal fast path for cache metadata validated
            when its append transaction was prepared. External callers should
            leave this false.
        max_cache_length: Optional host-side exclusive cache bound. The paged
            SDPA reference path uses it to avoid materializing unused trailing
            logical pages.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    window_size = _normalise_window_size(window_size)
    global_tokens = _normalise_global_tokens(global_tokens)
    if not isinstance(query_lengths_trusted, bool):
        raise TypeError("query_lengths_trusted must be boolean")
    if k_cache is None or v_cache is None:
        raise ValueError("k_cache and v_cache must be provided")
    B, T_new, _H, _D = q.shape
    if (k is None) != (v is None):
        raise ValueError("k and v must be provided together")
    if k is not None:
        assert v is not None
    if max_cache_length is not None:
        if isinstance(max_cache_length, bool) or not isinstance(max_cache_length, int):
            raise TypeError("max_cache_length must be a positive integer or None")
        if max_cache_length <= 0:
            raise ValueError("max_cache_length must be a positive integer or None")
    if cache_position is not None:
        if isinstance(cache_position, bool) or not isinstance(cache_position, int):
            raise TypeError("cache_position must be a non-negative integer or None")
        if cache_position < 0:
            raise ValueError("cache_position must be a non-negative integer or None")
    provided_query_lengths_device = query_lengths_device
    if provided_query_lengths_device is not None and query_lengths is None:
        raise ValueError("query_lengths_device requires matching host query_lengths metadata")
    if query_lengths is None:
        host_query_lengths = (T_new,) * B
        query_lengths_device = None
    elif isinstance(query_lengths, bool):
        raise ValueError("query_lengths must contain positive integers")
    elif isinstance(query_lengths, int):
        host_query_lengths = (query_lengths,) * B
        query_lengths_device = None
    elif isinstance(query_lengths, torch.Tensor):
        if query_lengths.ndim != 1 or query_lengths.numel() != B:
            raise ValueError(f"query_lengths tensor must have shape ({B},)")
        if query_lengths.device.type == "cpu":
            host_query_lengths = tuple(query_lengths.tolist())
            query_lengths_device = None
        else:
            # A device tensor can drive the reference masks without a sync.
            # Since deciding FA3 eligibility would require reading it back, it
            # deliberately stays on the ragged correctness path.
            host_query_lengths = None
            query_lengths_device = query_lengths.to(device=q.device, dtype=torch.long)
    else:
        if isinstance(query_lengths, (str, bytes)):
            raise TypeError("query_lengths must be an integer, sequence, or tensor")
        try:
            host_query_lengths = tuple(query_lengths)
        except TypeError as exc:
            raise TypeError("query_lengths must be an integer, sequence, or tensor") from exc
        query_lengths_device = None

    if host_query_lengths is not None and not query_lengths_trusted:
        if len(host_query_lengths) != B:
            raise ValueError(
                f"query_lengths must contain one entry per batch row ({B}), "
                f"got {len(host_query_lengths)}"
            )
        for row, length in enumerate(host_query_lengths):
            if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= T_new:
                raise ValueError(
                    f"query_lengths[{row}] must be an integer in [1, {T_new}], got {length!r}"
                )
        full_width_queries = all(length == T_new for length in host_query_lengths)
    elif host_query_lengths is None:
        full_width_queries = False
    else:
        full_width_queries = all(length == T_new for length in host_query_lengths)

    if provided_query_lengths_device is not None:
        if (
            query_lengths_device is not None
            and query_lengths_device is not provided_query_lengths_device
        ):
            raise ValueError(
                "provide query lengths as host metadata plus query_lengths_device, "
                "or as one device tensor, not both"
            )
        query_lengths_device = provided_query_lengths_device

    if query_lengths_device is not None and not query_lengths_trusted:
        if not isinstance(query_lengths_device, torch.Tensor):
            raise TypeError("query_lengths_device must be a tensor")
        if query_lengths_device.ndim != 1 or query_lengths_device.numel() != B:
            raise ValueError(f"query_lengths_device must have shape ({B},)")
        if query_lengths_device.dtype not in _INTEGER_DTYPES:
            raise TypeError("query_lengths_device must contain integers")
        if query_lengths_device.device != q.device:
            raise ValueError("query_lengths_device must be on the query device")
        if host_query_lengths is not None:
            expected_query_lengths = torch.tensor(
                host_query_lengths,
                dtype=query_lengths_device.dtype,
                device=q.device,
            )
            query_lengths_match = torch.all(query_lengths_device == expected_query_lengths)
            if q.device.type == "cuda":
                # A mismatch here is cache-metadata corruption. Fail on-device
                # without adding a synchronization to every decoder layer.
                torch._assert_async(query_lengths_match)
            elif not bool(query_lengths_match):
                raise ValueError("query_lengths_device does not match host query_lengths metadata")

    if not full_width_queries and page_table is None:
        raise ValueError("ragged query_lengths require a paged KV cache and page_table")

    use_fa3 = (
        global_tokens == 0
        and full_width_queries
        and _can_use_fa3(q, k_cache, v_cache, k, v)
    )
    use_fa2 = False
    fa2_enabled = _override_impl == "fa2" or (
        _override_impl is None and HAS_FA2 and os.environ.get("NANOCHAT_ENABLE_FA2_KVCACHE") == "1"
    )
    if fa2_enabled and not use_fa3:
        if not full_width_queries:
            fa2_reason = "ragged query lengths require the explicit SDPA reference path"
        elif min(q.shape) <= 0:
            fa2_reason = "FA2 KV-cache query dimensions must be positive"
        else:
            fa2_reason = _fa2_kvcache_layout_ineligibility(
                q, k_cache, v_cache, k, v, cache_seqlens, page_table
            ) or fa2_kvcache_ineligibility(
                device=q.device, dtype=q.dtype, head_dim=q.size(-1),
                page_size=k_cache.size(1) if page_table is not None else None,
                global_tokens=global_tokens,
            )
        if fa2_reason and _override_impl == "fa2":
            raise RuntimeError(f"forced FA2 could not execute flash_attn_with_kvcache: {fa2_reason}")
        use_fa2 = fa2_reason is None
    if _override_impl == "fa3" and not use_fa3:
        if global_tokens:
            reason = "global-token masks require the explicit SDPA reference path"
        elif not full_width_queries:
            reason = "ragged query lengths require the explicit SDPA reference path"
        else:
            reason = "q/cache/k/v tensors are not jointly eligible for the FA3 KV-cache kernel"
        raise RuntimeError(f"forced FA3 could not execute flash_attn_with_kvcache: {reason}")

    # Validate kernel metadata before the native early return as well as before the
    # portable fallback. The native kernel expects device-resident integer
    # sequence lengths and page tables; silently accepting host/float metadata
    # here would make backend selection change correctness.
    if page_table is not None:
        _validate_cache_seqlens(cache_seqlens, B, device=q.device)
        if page_table.ndim != 2 or page_table.size(0) != B:
            raise ValueError(f"page_table must have shape ({B}, max_pages)")
        if page_table.size(1) <= 0:
            raise ValueError("page_table must contain at least one logical page")
        if page_table.device != q.device:
            raise ValueError("page_table and q must be on the same device")
        if page_table.dtype not in _INTEGER_DTYPES:
            raise TypeError("page_table must contain integer page ids")
        if use_fa3 or use_fa2:
            _validate_paged_kvcache_inputs(
                q,
                k_cache,
                v_cache,
                k,
                v,
                cache_seqlens,
                page_table,
                max_cache_length,
            )
    elif use_fa3 or use_fa2:
        _validate_dense_kvcache_inputs(q, k_cache, v_cache, k, v, cache_seqlens)

    if cache_position is not None and cache_seqlens is not None:
        seqlens_match = torch.all(cache_seqlens == cache_position)
        if cache_seqlens.device.type == "cuda":
            torch._assert_async(seqlens_match)
        elif not bool(seqlens_match):
            raise ValueError("cache_position does not match cache_seqlens")

    if use_fa3 or use_fa2:
        kwargs = dict(
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            causal=causal,
            window_size=window_size,
        )
        if use_fa3:
            native, backend, table_arg = _fa3, "fa3", "page_table"
        else:
            native, backend, table_arg = _fa2, "fa2", "block_table"
        if page_table is not None:
            kwargs[table_arg] = page_table
        # The native call can write in-place before raising. Only fall back
        # before dispatch; retrying with SDPA could reapply an append.
        result = native.flash_attn_with_kvcache(q, k_cache, v_cache, **kwargs)
        _record_attention_dispatch(f"{'paged' if page_table is not None else 'dense'}_{backend}")
        return result

    # SDPA fallback: manually manage KV cache
    if page_table is not None:
        _record_attention_dispatch("paged_sdpa" if full_width_queries else "ragged_paged_sdpa")
        appending = k is not None
        if cache_seqlens is None:
            raise ValueError("paged KV cache requires cache_seqlens")
        if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
            raise ValueError("paged KV blocks must have shape (pages, page_size, heads, dim)")
        if k_cache.device != q.device or v_cache.device != q.device:
            raise ValueError("paged KV blocks and q must be on the same device")
        if appending:
            assert k is not None and v is not None
            if k.shape[:2] != (B, T_new) or v.shape != k.shape:
                raise ValueError("paged KV k/v must match q batch and padded query dimensions")
        page_size = k_cache.size(1)
        logical_capacity = page_table.size(1) * page_size
        if max_cache_length is None:
            if cache_seqlens.device.type == "cpu" and host_query_lengths is not None:
                max_cache_length = max(
                    int(start) + (int(length) if appending else 0)
                    for start, length in zip(
                        cache_seqlens.tolist(), host_query_lengths, strict=False
                    )
                )
            elif cache_position is not None and host_query_lengths is not None:
                max_cache_length = int(cache_position) + (
                    max(host_query_lengths) if appending else 0
                )
            else:
                max_cache_length = logical_capacity
        if max_cache_length > logical_capacity:
            raise ValueError(
                f"paged KV append requires {max_cache_length} tokens but page table capacity is "
                f"{logical_capacity}"
            )
        starts = cache_seqlens.to(device=q.device, dtype=torch.long)
        offsets = torch.arange(T_new, device=q.device, dtype=torch.long)
        if query_lengths_device is None:
            if host_query_lengths is None:
                raise RuntimeError("paged KV query lengths have no host or device representation")
            query_lengths_device = torch.tensor(
                host_query_lengths,
                dtype=torch.long,
                device=q.device,
            )
        else:
            query_lengths_device = query_lengths_device.to(device=q.device, dtype=torch.long)
        _assert_cache_index_condition(
            (query_lengths_device >= 1) & (query_lengths_device <= T_new),
            "query_lengths_device values must be within the padded query width",
        )
        required_ends = starts + (query_lengths_device if appending else 0)
        _assert_cache_index_condition(
            (starts >= 0) & (required_ends <= max_cache_length),
            "paged KV sequence lengths exceed the declared cache bound",
        )
        valid_queries = offsets.unsqueeze(0) < query_lengths_device.unsqueeze(1)
        if appending:
            # Invalid padded offsets are clamped only for safe page-table
            # lookup; they are removed before the in-place write below.
            safe_offsets = torch.minimum(
                offsets.unsqueeze(0),
                (query_lengths_device - 1).unsqueeze(1),
            )
            query_positions = starts[:, None] + offsets[None, :]
            safe_write_positions = starts[:, None] + safe_offsets
            logical_pages = torch.div(safe_write_positions, page_size, rounding_mode="floor")
            page_offsets = safe_write_positions.remainder(page_size)
            batch_indices = torch.arange(B, device=q.device)[:, None].expand_as(logical_pages)
            logical_pages_valid = (logical_pages >= 0) & (logical_pages < page_table.size(1))
            _assert_cache_index_condition(
                logical_pages_valid[valid_queries],
                "paged KV write exceeds the logical page table",
            )
            # Clamp only to make the lookup memory-safe while the asynchronous
            # device assertion above is pending. Invalid entries are never written.
            lookup_pages = logical_pages.clamp(0, page_table.size(1) - 1)
            physical_pages = page_table[batch_indices, lookup_pages].to(torch.long)
            physical_pages_valid = (physical_pages >= 0) & (physical_pages < k_cache.size(0))
            _assert_cache_index_condition(
                physical_pages_valid[valid_queries],
                "paged KV write references an unallocated or invalid physical page",
            )
            write_mask = valid_queries & logical_pages_valid & physical_pages_valid
            write_physical_pages = physical_pages[write_mask]
            write_page_offsets = page_offsets[write_mask]
            assert k is not None and v is not None
            k_cache[write_physical_pages, write_page_offsets] = k[write_mask]
            v_cache[write_physical_pages, write_page_offsets] = v[write_mask]
        else:
            # FA kvcache query-only calls use bottom-right causal alignment:
            # the final valid query is aligned with the final cached key.
            query_positions = starts[:, None] - query_lengths_device[:, None] + offsets[None, :]

        # A pure sliding window cannot see the prefix before the earliest
        # query minus its left window. Keep absolute positions for the mask;
        # distinct rows can start gathering from different logical pages.
        left_window = window_size[0]
        compact = global_tokens == 0 and 0 <= left_window < max_cache_length - T_new
        gather_width = left_window + T_new if compact else max_cache_length
        logical_positions = torch.arange(gather_width, device=q.device, dtype=torch.long)
        if compact:
            logical_positions = logical_positions + (query_positions[:, :1] - left_window).clamp_min(0)
            # Keep the page-table validity contract even for pages outside the
            # window, while avoiding materializing their K/V tensors.
            page_starts = torch.arange(page_table.size(1), device=q.device) * page_size
            required_pages = page_starts < required_ends[:, None]
            valid_page_table = (page_table >= 0) & (page_table < k_cache.size(0))
            _assert_cache_index_condition(
                ~required_pages | valid_page_table,
                "paged KV history references an unallocated or invalid physical page",
            )
        logical_page = torch.div(logical_positions, page_size, rounding_mode="floor")
        logical_offset = logical_positions.remainder(page_size)
        if compact:
            physical = page_table.gather(1, logical_page.clamp_max(page_table.size(1) - 1))
        else:
            physical = page_table[:, logical_page]
        physical = physical.to(torch.long)
        valid_pages = (physical >= 0) & (physical < k_cache.size(0))
        required_keys = logical_positions < required_ends.unsqueeze(1)
        if not compact:
            _assert_cache_index_condition(
                ~required_keys | valid_pages,
                "paged KV history references an unallocated or invalid physical page",
            )
        key_positions = logical_positions.unsqueeze(-2)
        safe_physical = physical.clamp(0, k_cache.size(0) - 1)
        valid_keys = valid_pages & required_keys
        invalid_slots = ~valid_keys[:, :, None, None]
        # An attention mask cannot prevent non-finite K/V padding from
        # entering the matmuls. Clear only the gathered copies of dead slots.
        k_full = k_cache[safe_physical, logical_offset].masked_fill_(invalid_slots, 0)
        v_full = v_cache[safe_physical, logical_offset].masked_fill_(invalid_slots, 0)

        q_sdpa = q.transpose(1, 2)
        k_sdpa = k_full.transpose(1, 2)
        v_sdpa = v_full.transpose(1, 2)
        mask = valid_keys[:, None, :] & valid_queries[:, :, None]
        if causal:
            mask &= key_positions <= query_positions[:, :, None]
        mask &= _window_mask(
            query_positions,
            key_positions,
            causal=False,
            window_size=window_size,
            global_tokens=global_tokens,
        )
        visible_queries = mask.any(dim=-1)
        mask = mask[:, None, :, :]
        enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
        y_sdpa = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=mask,
            enable_gqa=enable_gqa,
        )
        y = y_sdpa.transpose(1, 2)
        # Make padded and bottom-right leading fully-masked query outputs
        # explicitly zero across SDPA backends.
        return y.masked_fill(~visible_queries[:, :, None, None], 0)

    _record_attention_dispatch("dense_sdpa")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("dense KV cache must have shape (batch, tokens, heads, dim)")
    if k_cache.size(0) != B:
        raise ValueError(f"dense KV cache batch must equal q batch ({B})")
    if k_cache.device != q.device or v_cache.device != q.device:
        raise ValueError("dense KV cache and q must be on the same device")
    if k is not None:
        assert v is not None
        if k.shape[:2] != (B, T_new) or v.shape != k.shape:
            raise ValueError("dense KV k/v must match q batch and query dimensions")
    if cache_seqlens is not None:
        _validate_cache_seqlens(cache_seqlens, B)
        if cache_seqlens.device.type != "cpu" and cache_seqlens.device != q.device:
            raise ValueError("dense cache_seqlens must be on the query device or CPU")

    # The normal Engine supplies a host cache_position so GPU decode never
    # synchronizes. CPU metadata may additionally describe independent row
    # positions; support those correctly instead of silently reusing row 0.
    if cache_position is None:
        if cache_seqlens is None:
            raise ValueError("cache_seqlens or an explicit cache_position is required")
        if cache_seqlens.device.type != "cpu":
            raise ValueError(
                "CUDA/MPS dense KV fallback requires an explicit host cache_position; "
                "reading cache_seqlens on the host would synchronize the decode path"
            )
        starts_host = tuple(int(value) for value in cache_seqlens.tolist())
    else:
        starts_host = (cache_position,) * B

    if any(start < 0 for start in starts_host):
        raise ValueError("cache_seqlens must be non-negative")
    appending = k is not None
    appended_tokens = T_new if appending else 0
    end_positions_host = tuple(start + appended_tokens for start in starts_host)
    if any(end > k_cache.size(1) for end in end_positions_host):
        raise ValueError(
            f"dense KV append exceeds cache capacity {k_cache.size(1)}: "
            f"required positions {end_positions_host}"
        )
    if len(set(starts_host)) == 1:
        pos = starts_host[0]
        if appending:
            k_cache[:, pos : pos + T_new] = k
            v_cache[:, pos : pos + T_new] = v
        end_pos = end_positions_host[0]
        if end_pos == 0:
            return torch.zeros_like(q)
        k_full = k_cache[:, :end_pos]
        v_full = v_cache[:, :end_pos]
        q_sdpa = q.transpose(1, 2)
        k_sdpa = k_full.transpose(1, 2)
        v_sdpa = v_full.transpose(1, 2)
        enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
        y_sdpa = _sdpa_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            enable_gqa,
            causal=causal,
            window_size=window_size,
            global_tokens=global_tokens,
        )
        return y_sdpa.transpose(1, 2)

    # Correctness-first non-uniform dense fallback. It materializes to the
    # longest active row and uses an explicit per-row mask; production ragged
    # decoding should use the paged/varlen scheduler instead.
    starts = torch.tensor(starts_host, dtype=torch.long, device=q.device)
    offsets = torch.arange(T_new, dtype=torch.long, device=q.device)
    if appending:
        write_positions = starts[:, None] + offsets[None, :]
        batch_indices = torch.arange(B, device=q.device)[:, None]
        k_cache[batch_indices, write_positions] = k
        v_cache[batch_indices, write_positions] = v
        query_positions = write_positions
    else:
        query_positions = starts[:, None] - T_new + offsets[None, :]

    max_end = max(end_positions_host)
    if max_end == 0:
        return torch.zeros_like(q)
    key_positions = torch.arange(max_end, device=q.device)
    end_positions = torch.tensor(end_positions_host, device=q.device)
    valid_keys = key_positions < end_positions[:, None]
    invalid_slots = ~valid_keys[:, :, None, None]
    k_full = k_cache[:, :max_end].masked_fill(invalid_slots, 0)
    v_full = v_cache[:, :max_end].masked_fill(invalid_slots, 0)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)
    mask = valid_keys[:, None, :] & _window_mask(
        query_positions,
        key_positions,
        causal=causal,
        window_size=window_size,
        global_tokens=global_tokens,
    )
    visible_queries = mask.any(dim=-1)
    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = F.scaled_dot_product_attention(
        q_sdpa,
        k_sdpa,
        v_sdpa,
        attn_mask=mask[:, None],
        enable_gqa=enable_gqa,
    )
    y = y_sdpa.transpose(1, 2)
    return y.masked_fill(~visible_queries[:, :, None, None], 0)


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
    ragged_kv_attention_backend=RAGGED_KV_ATTENTION_BACKEND,
)
