"""Shared FlashAttention 2, FlashAttention 3, and PyTorch SDPA interface."""
import os
from nanochat.offline import configure_offline_environment, fa3_repository, fa3_selector, offline_enabled

configure_offline_environment()

from dataclasses import dataclass
from functools import cache
from importlib import import_module
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right
from torch.utils.checkpoint import checkpoint


BACKEND_ENV = "NANOCHAT_ATTENTION_BACKEND"
ATTENTION_BACKENDS = ("auto", "fa2", "fa2-torch", "fa3", "sdpa")


@dataclass(frozen=True)
class AttentionBackend:
    name: str
    implementation: ModuleType | None = None


SDPA = AttentionBackend("sdpa")
TORCH_FA2 = AttentionBackend("fa2-torch")


def add_attention_backend_argument(parser, *, training=False):
    env = "NANOCHAT_TRAIN_ATTENTION_BACKEND" if training else BACKEND_ENV
    parser.add_argument(
        "--attention-backend", choices=ATTENTION_BACKENDS,
        help=(f"Attention backend (default: ${env}, or FA2 for CUDA half-precision dense attention)"
              if training else f"Attention backend (default: ${env}, or auto)"),
    )


@cache
def _load_flash_attention_2():
    import flash_attn as implementation

    return implementation


@cache
def _load_flash_attention_3(device):
    configure_offline_environment()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from kernels import get_kernel, has_kernel
    local_only = offline_enabled() or os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }

    def load(repo_id, selector):
        try:
            package = get_kernel(repo_id, **selector)
            interface = getattr(package, "flash_attn_interface", None)
            if interface is not None:
                return interface
            # kernels can rebuild the package while Python retains the imported
            # submodule. Reuse it instead of reinitializing the CUDA extension.
            return import_module(f"{package.__name__}.flash_attn_interface")
        except Exception as error:
            if local_only:
                raise FileNotFoundError(
                    f"Compatible cached FA3 kernel {repo_id} is missing or cannot be loaded on {device}; "
                    "offline mode forbids fetching one"
                ) from error
            raise

    with torch.cuda.device(device):
        capability = torch.cuda.get_device_capability(device)
        repo_id = fa3_repository(capability)
        selector = fa3_selector(repo_id)
        # has_kernel contacts the Hub even when only cached weights are allowed.
        if local_only or capability[0] == 9 or has_kernel(repo_id, **selector):
            return load(repo_id, selector)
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


def _cuda_failure_reason(error, default):
    detail = str(error).lower()
    if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in detail:
        return "显存不足"
    if "illegal memory" in detail:
        return "非法内存访问"
    if "device-side assert" in detail:
        return "设备端断言失败"
    return default


def resolve_attention_backend(device, dtype, head_dim, requested=None, *, report=None):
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
        reason = _cuda_failure_reason(error, "无法读取 GPU 计算能力")
        raise RuntimeError(
            f"Attention 后端 {requested} 检测设备 {device} 失败，{reason}。原始错误：{error}"
        ) from error

    # Choose once from static constraints. Never retry a failed kernel.
    backend = requested
    if requested == "auto":
        backend = "fa3" if dtype == torch.bfloat16 and head_dim % 8 == 0 else "fa2"
    if report is not None:
        report.update(candidate=backend, capability=list(capability), stage="加载内核")
    try:
        _check_backend(backend, capability, dtype, head_dim)
        if backend == TORCH_FA2.name:
            if not torch.backends.cuda.is_flash_attention_available():
                raise RuntimeError("当前 PyTorch 未编译 CUDA FlashAttention 支持")
            return TORCH_FA2
        implementation = _load_flash_attention_3(device) if backend == "fa3" else _load_flash_attention_2()
        if implementation is None:
            raise RuntimeError("找不到兼容的内核版本")
        required_functions = ("flash_attn_func", "flash_attn_with_kvcache")
        if not all(callable(getattr(implementation, name, None)) for name in required_functions):
            raise RuntimeError("已安装内核缺少必需的 Attention 接口")
        if report is not None:
            report["kernel_module"] = getattr(implementation, "__name__", None)
            report["kernel_version"] = getattr(implementation, "__version__", None)
            if backend == "fa3":
                report["kernel_repo"] = fa3_repository(capability)
    except Exception as error:
        reason = _cuda_failure_reason(error, "内核不可用")
        raise RuntimeError(
            f"设备 {device} 加载 Attention 后端 {backend} 失败，{reason}。原始错误：{error}"
        ) from error
    return AttentionBackend(backend, implementation)


def preflight_attention_backend(backend, device, dtype, head_dim, n_head, n_kv_head,
                                window_sizes, *, batch_size, sequence_len, report=None):
    """Probe the selected training kernel without consuming the training RNG."""
    generator = torch.Generator(device=device).manual_seed(1730)
    for window in dict.fromkeys(window_sizes):
        stage = "分配输入"
        if report is not None:
            report.update(stage=stage, current_window=list(window))
        try:
            with torch.enable_grad():
                q, k, v = [
                    torch.randn(batch_size, sequence_len, heads, head_dim, device=device,
                                dtype=dtype, generator=generator, requires_grad=True)
                    for heads in (n_head, n_kv_head, n_kv_head)
                ]
                stage = "前向计算"
                out = flash_attn_func(q, k, v, causal=True, window_size=window, backend=backend)
                if out.shape != q.shape or not torch.isfinite(out).all().item():
                    raise RuntimeError("输出形状错误或含有 NaN/Inf")
                stage = "反向计算"
                grads = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
                if not all(torch.isfinite(g).all().item() for g in grads):
                    raise RuntimeError("梯度含有 NaN/Inf")
                del grads, out
            with torch.no_grad():
                stage = "KV 缓存预填充"
                size = min(sequence_len - 1, 8)
                kc = k.new_zeros((1, size + 1, n_kv_head, head_dim))
                vc = torch.zeros_like(kc)
                lengths = torch.zeros(1, device=device, dtype=torch.int32)
                for start, end in ((0, size), (size, size + 1)):
                    if start:
                        stage = "KV 缓存单步解码"
                        lengths.fill_(start)
                    cached = flash_attn_with_kvcache(
                        q[:1, start:end], kc, vc, k=k[:1, start:end], v=v[:1, start:end],
                        cache_seqlens=lengths, window_size=window, backend=backend,
                    )
                    if not torch.isfinite(cached).all().item():
                        raise RuntimeError("缓存输出含有 NaN/Inf")
                    if not torch.equal(kc[:, :end], k[:1, :end]) or not torch.equal(vc[:, :end], v[:1, :end]):
                        raise RuntimeError("KV 缓存写入结果不匹配")
            del q, k, v
            if report is not None:
                report.setdefault("checks", []).append(
                    dict(window=list(window), forward=True, backward=True,
                         kv_prefill=size, kv_decode=1, cache_batch=1)
                )
                report.pop("current_window")
        except Exception as error:
            if report is not None:
                report["stage"] = stage
            reason = _cuda_failure_reason(error, "预检失败")
            raise RuntimeError(
                f"Attention 后端 {backend.name} 在 {device} 的{stage}{reason}，"
                f"批量={batch_size}，序列长度={sequence_len}，Q/KV 头数={n_head}/{n_kv_head}，"
                f"头维度={head_dim}，类型={dtype}，窗口={window}。原始错误：{error}"
            ) from error




# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, causal, window_size, enable_gqa, dropout_p=0.0):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    left, right = window_size

    # Full bidirectional cross-attention never needs a quadratic mask.
    if not causal and left < 0 and right < 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa, dropout_p=dropout_p)

    # Full context with equal lengths can also use SDPA without a mask.
    if Tq == Tk and (left < 0 or left >= Tk - 1) and (causal or right < 0 or right >= Tk - 1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=enable_gqa, dropout_p=dropout_p)

    # A single query is aligned to the last key, so no future key exists.
    if Tq == 1:
        if left >= 0 and left < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (left + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa, dropout_p=dropout_p)

    # Unequal query/key lengths align to the lower right, as in FlashAttention.
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = torch.ones((Tq, Tk), dtype=torch.bool, device=device)

    if causal:
        mask = mask & (col_idx <= row_idx)
    if left >= 0:
        mask = mask & (col_idx >= row_idx - left)
    if right >= 0:
        mask = mask & (col_idx <= row_idx + right)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa, dropout_p=dropout_p)


def _document_attention_mask(positions, same_document, left):
    query_positions = positions[:, None]
    key_positions = positions[None, :]
    visible = key_positions <= query_positions
    if 0 <= left < positions.numel() - 1:
        visible = visible & (key_positions >= query_positions - left)
    return (visible & same_document).unsqueeze(1)


DOCUMENT_QUERY_BLOCK = 512


def packed_document_attention_masks(positions, starts, window_sizes):
    """Build one causal mask per distinct window for a full packed forward."""
    # Count transitions so reused document IDs cannot connect distant segments.
    segments = torch.cumsum(starts, dim=1, dtype=torch.int32)
    if positions.numel() > DOCUMENT_QUERY_BLOCK:
        return {window: (positions, segments, window[0]) for window in dict.fromkeys(window_sizes)}
    same_document = segments[:, :, None] == segments[:, None, :]
    return {
        window: _document_attention_mask(positions, same_document, window[0])
        for window in dict.fromkeys(window_sizes)
    }


def _document_block(q, k, v, positions, segments, start, end, left, dropout_p=0.0):
    first = max(0, start - left) if left >= 0 else 0
    rows = positions[start:end, None]
    cols = positions[None, first:end]
    visible = cols <= rows
    if left >= 0:
        visible = visible & (cols >= rows - left)
    same = segments[:, start:end, None] == segments[:, None, first:end]
    return F.scaled_dot_product_attention(
        q[:, :, start:end], k[:, :, first:end], v[:, :, first:end],
        attn_mask=(same & visible).unsqueeze(1), enable_gqa=q.size(1) != k.size(1), dropout_p=dropout_p,
    )


def _cpu_bf16(q, k, v):
    # CPU fused BF16 SDPA can round identical document-local Q/K/V differently
    # for an explicit packed mask and an implicit causal mask. Keep the stored
    # KV cache in its original dtype and round only after the attention kernel.
    return q.device.type == "cpu" and q.dtype == k.dtype == v.dtype == torch.bfloat16


def _segmented_sdpa_attention(q, k, v, mask, dropout_p=0.0):
    """Causal SDPA whose keys are restricted to the query's packed document."""
    sequence_length = q.size(1)
    if k.size(1) != sequence_length or v.size(1) != sequence_length:
        raise ValueError("Document-isolated attention requires equal query/key/value lengths.")

    promote = _cpu_bf16(q, k, v)
    if promote:
        q, k, v = q.float(), k.float(), v.float()
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if isinstance(mask, tuple):
        positions, segments, left = mask
        blocks = []
        for start in range(0, sequence_length, DOCUMENT_QUERY_BLOCK):
            end = min(start + DOCUMENT_QUERY_BLOCK, sequence_length)
            args = (q, k, v, positions, segments, start, end, left, dropout_p)
            # Rebuild each mask during backward instead of saving all blocks.
            if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                block = checkpoint(_document_block, *args, use_reentrant=False, preserve_rng_state=dropout_p > 0)
            else:
                block = _document_block(*args)
            blocks.append(block)
        output = torch.cat(blocks, dim=2)
    else:
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1), dropout_p=dropout_p,
        )
    return (output.bfloat16() if promote else output).transpose(1, 2)


def _torch_fa2_attention(q, k, v, causal, window_size, enable_gqa, dropout_p=0.0):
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
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=enable_gqa, dropout_p=dropout_p)


def _pytorch_attention(q, k, v, causal, window_size, backend, dropout_p=0.0):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    if backend == TORCH_FA2:
        output = _torch_fa2_attention(q, k, v, causal, window_size, enable_gqa, dropout_p)
    elif _cpu_bf16(q, k, v):
        output = _sdpa_attention(q.float(), k.float(), v.float(), causal, window_size, enable_gqa, dropout_p).bfloat16()
    else:
        output = _sdpa_attention(q, k, v, causal, window_size, enable_gqa, dropout_p)
    return output.transpose(1, 2)


def check_cached_attention_backend(backend, query_len, key_len, window_size, causal=True):
    """Reject cached-attention modes that a selected backend cannot execute."""
    if not causal or not isinstance(window_size, tuple) or len(window_size) != 2:
        raise ValueError("Cached attention requires causal=True and window_size=(left, 0)")
    left, right = window_size
    if isinstance(left, bool) or not isinstance(left, int) or left < -1 or right != 0:
        raise ValueError("Cached attention requires window_size=(left, 0), left >= -1")
    if backend.name == TORCH_FA2.name and query_len > 1 and 0 <= left < key_len - 1:
        raise RuntimeError("fa2-torch requires full attention for multi-token queries. Use --window-pattern=L.")


def _validate_cached_attention(q, k_cache, v_cache, k, v, cache_seqlens,
                               causal, window_size, backend, _validated_pos=None):
    """Validate the complete request before any backend can modify the cache."""
    if q.ndim != 4 or k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError("Q and KV cache must be four-dimensional")
    if k_cache.shape != v_cache.shape or q.size(0) != k_cache.size(0) or q.size(3) != k_cache.size(3):
        raise ValueError("Q and KV cache dimensions are incompatible")
    if (q.size(0) < 1 or q.size(1) < 1 or q.size(2) < 1
            or k_cache.size(2) < 1 or q.size(2) % k_cache.size(2)):
        raise ValueError("Invalid query length or grouped-query head dimensions")
    if (q.device != k_cache.device or v_cache.device != k_cache.device
            or q.dtype != k_cache.dtype or v_cache.dtype != k_cache.dtype):
        raise ValueError("Q, K and V cache device/dtype must match")
    batch = q.size(0)
    if (cache_seqlens is None or cache_seqlens.shape != (batch,)
            or cache_seqlens.dtype != torch.int32 or cache_seqlens.device != q.device):
        raise ValueError("cache_seqlens must be int32 (batch_size,) on the cache device")
    if _validated_pos is None:
        pos = int(cache_seqlens[0].item())
        positions_equal = bool(torch.all(cache_seqlens == pos))
    else:
        # GPT validated every row once at the start of this forward. Reusing
        # that position avoids a device-to-host synchronization in each layer.
        if isinstance(_validated_pos, bool) or not isinstance(_validated_pos, int):
            raise ValueError("_validated_pos must be an integer")
        pos = _validated_pos
        positions_equal = True
    if not positions_equal or not 0 <= pos <= k_cache.size(1):
        raise ValueError("Cache positions must be equal and within capacity")
    if (k is None) != (v is None):
        raise ValueError("K and V must be provided together")
    new_len = 0 if k is None else k.size(1)
    if new_len:
        expected = (batch, q.size(1), k_cache.size(2), q.size(3))
        if (k.shape != expected or v.shape != expected or k.device != q.device or v.device != q.device
                or k.dtype != q.dtype or v.dtype != q.dtype):
            raise ValueError("New K and V must match query length and cache dimensions")
    elif k is not None:
        raise ValueError("New K and V must contain at least one token")
    elif q.size(1) != 1 or pos == 0:
        raise ValueError("Read-only cache queries require one token and a non-empty cache")
    end_pos = pos + new_len
    if end_pos > k_cache.size(1):
        raise ValueError(f"KV cache capacity exceeded: pos={pos}, new={new_len}, capacity={k_cache.size(1)}")
    check_cached_attention_backend(backend, q.size(1), end_pos, window_size, causal)
    return pos, end_pos


# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1), *, backend=None,
                    document_ids=None, _document_mask=None, dropout_p=0.0):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.
        document_ids: Optional B x T packed-document identifiers. When supplied,
            causal attention is isolated by document using SDPA's explicit mask.
            This may use more memory and a slower kernel than unmasked FA2/FA3.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    if document_ids is not None or _document_mask is not None:
        if not causal:
            raise ValueError("Document-isolated attention currently requires causal=True.")
        if document_ids is not None:
            if _document_mask is not None:
                raise ValueError("Supply either document_ids or a prebuilt document mask.")
            if document_ids.shape != q.shape[:2] or document_ids.device != q.device:
                raise ValueError("document_ids must match the query batch, length, and device.")
            if document_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("document_ids must have an integer dtype.")
            positions = torch.arange(q.size(1), device=q.device)
            starts = torch.cat((torch.ones_like(document_ids[:, :1], dtype=torch.bool),
                                document_ids[:, 1:] != document_ids[:, :-1]), dim=1)
            _document_mask = packed_document_attention_masks(positions, starts, (window_size,))[window_size]
        return _segmented_sdpa_attention(q, k, v, _document_mask, dropout_p)
    if backend is None:
        backend = resolve_attention_backend(q.device, q.dtype, q.size(-1))
    if backend.implementation is not None:
        if dropout_p:
            if backend.name != "fa2":
                raise ValueError("Attention dropout requires SDPA or FA2")
            return backend.implementation.flash_attn_func(q, k, v, causal=causal, window_size=window_size,
                                                          dropout_p=dropout_p)
        return backend.implementation.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    return _pytorch_attention(q, k, v, causal, window_size, backend, dropout_p)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=True, window_size=(-1, 0), *, backend=None,
                            _validated_pos=None):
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
    pos, end_pos = _validate_cached_attention(
        q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size, backend,
        _validated_pos=_validated_pos,
    )
    if backend.implementation is not None:
        return backend.implementation.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    # The PyTorch implementations manage the KV cache explicitly.
    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:end_pos, :, :] = k
        v_cache[:, pos:end_pos, :, :] = v

    # Get full cache up to current position + new tokens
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
