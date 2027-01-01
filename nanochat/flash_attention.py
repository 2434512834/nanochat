"""统一选择和调用显式 FA2/FA3/FA4 与 PyTorch SDPA 注意力后端。

默认 auto 使用 PyTorch SDPA 自动分派，外部注意力后端由配置显式选择。
本模块集中处理后端加载、预检、张量形状及 KV 缓存约定。
"""
import logging
import os
from nanochat.offline import configure_offline_environment, fa3_repository, fa3_selector, offline_enabled

configure_offline_environment()

from dataclasses import dataclass, field
from functools import cache, partial
from importlib import import_module
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right


BACKEND_ENV = "NANOCHAT_ATTENTION_BACKEND"
ATTENTION_BACKENDS = (
    "auto", "sdpa-auto", "sdpa-math", "sdpa-flash", "sdpa-efficient", "sdpa-fa2",
    "sdpa", "fa2", "fa2-torch", "fa3", "fa4",
)
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttentionBackend:
    name: str
    implementation: ModuleType | None = None
    fa2_single_split: bool = False
    # A low-level descriptor may express a preference. A name resolved from
    # the CLI/environment carries the stricter user request across calls.
    requested: str | None = field(default=None, compare=False)
    cpu_attention: str = field(default="reference", compare=False)

    def __post_init__(self):
        if type(self.fa2_single_split) is not bool or (
                self.fa2_single_split and (self.name != "fa2" or self.implementation is None)):
            raise ValueError("Single-split KV requires an external FA2 implementation")


SDPA = AttentionBackend("sdpa")
SDPA_AUTO = AttentionBackend("sdpa-auto")
SDPA_MATH = AttentionBackend("sdpa-math")
SDPA_FLASH = AttentionBackend("sdpa-flash")
SDPA_EFFICIENT = AttentionBackend("sdpa-efficient")
SDPA_FA2 = AttentionBackend("sdpa-fa2")
TORCH_FA2 = AttentionBackend("fa2-torch")
NATIVE_SDPA = (SDPA, SDPA_AUTO, SDPA_MATH, SDPA_FLASH, SDPA_EFFICIENT, SDPA_FA2)
FUSED_SDPA = (SDPA_FLASH, SDPA_FA2)


def add_attention_backend_argument(parser, *, training=False):
    env = "NANOCHAT_TRAIN_ATTENTION_BACKEND" if training else BACKEND_ENV
    parser.add_argument(
        "--attention-backend", choices=ATTENTION_BACKENDS,
        help=f"Attention backend (default: ${env}, or PyTorch SDPA auto; external FA2/FA3/FA4 require explicit selection)",
    )


@cache
def _load_flash_attention_2():
    import flash_attn as implementation

    return implementation


@cache
def _load_flash_attention_4():
    return import_module("flash_attn.cute")


def _fa3_local_only():
    return offline_enabled() or os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


@cache
def _load_flash_attention_3(device):
    configure_offline_environment()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from kernels import get_kernel, has_kernel
    local_only = _fa3_local_only()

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
    if capability[0] not in (8, 9, 10, 12):
        raise RuntimeError(f"unsupported GPU compute capability {capability[0]}.{capability[1]}")
    if not 0 < head_dim <= 256:
        raise RuntimeError(f"head dimension {head_dim} must be between 1 and 256")
    if backend == "fa3":
        if capability[0] not in (8, 9):
            raise RuntimeError("FA3 requires an Ampere/Ada or Hopper GPU (compute capability 8.x/9.x)")
        if head_dim % 8:
            raise RuntimeError(f"FA3 requires a head dimension divisible by 8, got {head_dim}")
    if backend == "fa4" and capability[0] not in (9, 10, 12):
        raise RuntimeError("FA4 requires a Hopper or Blackwell GPU")
    supported_dtypes = (torch.bfloat16,)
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


def _record_fallback(candidate, reason, report):
    if report is None:
        _LOGGER.warning("Attention backend fallback from %s: %s", candidate, reason)
    else:
        report["fallbacks"].append(dict(candidate=candidate, reason=reason))
        report["fallback_count"] += 1


def _load_backend(backend, device, capability, report):
    if backend == TORCH_FA2.name:
        if not torch.backends.cuda.is_flash_attention_available():
            raise RuntimeError("当前 PyTorch 未编译 CUDA FlashAttention 支持")
        return None
    if backend == "fa4":
        implementation = _load_flash_attention_4()
    elif backend == "fa3":
        implementation = _load_flash_attention_3(device)
    else:
        implementation = _load_flash_attention_2()
    if implementation is None:
        raise FileNotFoundError("找不到兼容的内核版本")
    # FA4 currently exposes training kernels but no cache append interface.
    required_functions = (("flash_attn_func",) if backend == "fa4"
                          else ("flash_attn_func", "flash_attn_with_kvcache"))
    if not all(callable(getattr(implementation, name, None)) for name in required_functions):
        raise RuntimeError("已安装内核缺少必需的 Attention 接口")
    if report is not None:
        report["kernel_module"] = getattr(implementation, "__name__", None)
        report["kernel_version"] = getattr(implementation, "__version__", None)
        if backend == "fa3":
            report["kernel_repo"] = fa3_repository(capability)
    return implementation


def _check_packed_sdpa(name):
    if name in ("sdpa-flash", "sdpa-fa2"):
        raise ValueError(f"Attention backend {name} cannot apply packed document masks. "
                         "Use sdpa-auto, sdpa-math, or external fa2 with document offsets.")


def resolve_attention_backend(device, dtype, head_dim, requested=None, *, report=None, packed=False):
    """Select the requested backend without probing third-party extensions."""
    if requested is None:
        requested = os.environ.get(BACKEND_ENV)
    if requested is None:
        requested = "auto"
    if requested not in ATTENTION_BACKENDS:
        choices = ", ".join(ATTENTION_BACKENDS)
        raise ValueError(f"Invalid attention backend {requested!r}. Choose one of {choices}.")
    if report is not None:
        report.update(resolution_requested=requested, resolved_backend=None, fallback_count=0, fallbacks=[])

    def resolved(name, implementation=None):
        if report is not None:
            report["resolved_backend"] = name
        native = {
            "sdpa": SDPA, "sdpa-auto": SDPA_AUTO, "sdpa-math": SDPA_MATH,
            "sdpa-flash": SDPA_FLASH, "sdpa-efficient": SDPA_EFFICIENT,
            "sdpa-fa2": SDPA_FA2,
        }
        if name in native:
            return native[name]
        return AttentionBackend(name, implementation, requested=requested)

    if requested == "auto":
        return resolved("sdpa-auto" if torch.device(device).type == "cuda" else "sdpa")
    if requested.startswith("sdpa"):
        if torch.device(device).type != "cuda" and requested in ("sdpa-flash", "sdpa-fa2", "sdpa-efficient"):
            raise RuntimeError(f"Attention backend {requested} requires CUDA")
        if packed:
            _check_packed_sdpa(requested)
        return resolved(requested)
    device = torch.device(device)
    if device.type != "cuda":
        if requested == "auto":
            return resolved("sdpa")
        raise RuntimeError(f"Attention backend {requested} requires a CUDA device, got {device}.")
    try:
        capability = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError) as error:
        reason = _cuda_failure_reason(error, "无法读取 GPU 计算能力")
        raise RuntimeError(
            f"Attention 后端 {requested} 检测设备 {device} 失败，{reason}。原始错误：{error}"
        ) from error

    if report is not None:
        report.update(candidate=requested, capability=list(capability), stage="加载内核")
    try:
        _check_backend(requested, capability, dtype, head_dim)
        implementation = _load_backend(requested, device, capability, report)
    except Exception as error:
        reason = _cuda_failure_reason(error, "内核不可用")
        raise RuntimeError(
            f"设备 {device} 加载 Attention 后端 {requested} 失败，{reason}。原始错误：{error}"
        ) from error
    return resolved(requested, implementation)


def preflight_attention_backend(backend, device, dtype, head_dim, n_head, n_kv_head,
                                window_sizes, *, batch_size, sequence_len, packed=False, report=None):
    """Probe the selected training kernel without consuming the training RNG."""
    generator = torch.Generator(device=device).manual_seed(1730)
    for window in dict.fromkeys(window_sizes):
        stage = "分配输入"
        if report is not None:
            report.update(stage=stage, current_window=list(window))
        try:
            with torch.inference_mode(False), torch.enable_grad():
                q, k, v = [
                    torch.randn(batch_size, sequence_len, heads, head_dim, device=device,
                                dtype=dtype, generator=generator, requires_grad=True)
                    for heads in (n_head, n_kv_head, n_kv_head)
                ]
                stage = "前向计算"
                documents = None
                if packed:
                    positions = torch.arange(sequence_len, device=device)
                    documents = positions.div(max(1, sequence_len // 2), rounding_mode="floor").expand(batch_size, -1)
                out = flash_attn_func(q, k, v, causal=True, window_size=window, backend=backend, document_ids=documents)
                if out.shape != q.shape or not torch.isfinite(out).all().item():
                    raise RuntimeError("输出形状错误或含有 NaN/Inf")
                stage = "反向计算"
                grads = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
                if not all(torch.isfinite(g).all().item() for g in grads):
                    raise RuntimeError("梯度含有 NaN/Inf")
                del grads, out
            if packed:
                if report is not None:
                    report.setdefault("checks", []).append(dict(
                        window=list(window), kernel="packed_sdpa", forward=True, backward=True,
                    ))
                    report.pop("current_window")
                continue
            if backend.name == "fa4":
                # The available FA4 API has no KV-cache append kernel.
                if report is not None:
                    report.setdefault("checks", []).append(dict(
                        window=list(window), forward=True, backward=True, kv_cache="unsupported",
                    ))
                    report.pop("current_window")
                continue
            with torch.no_grad():
                stage = "KV 缓存预填充"
                # A one-token context has room for prefill only.
                total = min(sequence_len, 9)
                size = max(1, total - 1)
                kc = k.new_zeros((1, total, n_kv_head, head_dim))
                vc = torch.zeros_like(kc)
                lengths = torch.zeros(1, device=device, dtype=torch.int32)
                for start in range(0, total, size):
                    end = min(start + size, total)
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
                         kv_prefill=size, kv_decode=total - size, cache_batch=1)
                )
                report.pop("current_window")
        except Exception as error:
            if report is not None:
                report["stage"] = stage
            reason = _cuda_failure_reason(error, "预检失败")
            raise RuntimeError(
                f"Attention 后端 {backend.name} 在 {device} 的{stage}{reason}，"
                f"批量={batch_size}，序列长度={sequence_len}，Q/KV 头数={n_head}/{n_kv_head}，"
                f"头维度={head_dim}，类型={dtype}，窗口={window}，文档隔离={packed}。原始错误：{error}"
            ) from error




# =============================================================================
# SDPA helpers
# =============================================================================
def _enable_gqa(q, k):
    # SDPA requires a Python bool, not a SymBool. Guard the head relationship
    # while allowing sequence lengths to stay dynamic.
    return True if q.size(1) != k.size(1) else False


def _training_sdpa(q, k, v, **kwargs):
    """Use Math for the explicit SDPA reference route during BF16 training."""
    if (q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)):
        # The math kernel accumulates BF16 probabilities and gradients in
        # FP32. Fused Flash and Efficient SDPA round intermediates differently.
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q, k, v, **kwargs)
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def _selected_sdpa(q, k, v, *, backend=SDPA, training=False, **kwargs):
    """Pin a requested native kernel; retain legacy Math BF16 training for sdpa."""
    selected = {
        SDPA_MATH: SDPBackend.MATH,
        SDPA_FLASH: SDPBackend.FLASH_ATTENTION,
        SDPA_FA2: SDPBackend.FLASH_ATTENTION,
        SDPA_EFFICIENT: SDPBackend.EFFICIENT_ATTENTION,
    }.get(backend)
    if selected is not None:
        with sdpa_kernel(selected):
            return F.scaled_dot_product_attention(q, k, v, **kwargs)
    if backend == SDPA and training:
        return _training_sdpa(q, k, v, **kwargs)
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def _sdpa_attention(q, k, v, causal, window_size, enable_gqa, dropout_p=0.0, *, backend=SDPA,
                    training=False):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    left, right = window_size
    attention = partial(_selected_sdpa, backend=backend, training=training)

    # Full bidirectional cross-attention never needs a quadratic mask.
    if not causal and left < 0 and right < 0:
        return attention(q, k, v, is_causal=False, enable_gqa=enable_gqa, dropout_p=dropout_p)

    # Full context with equal lengths can also use SDPA without a mask.
    if Tq == Tk and (left < 0 or left >= Tk - 1) and (causal or right < 0 or right >= Tk - 1):
        return attention(q, k, v, is_causal=causal, enable_gqa=enable_gqa, dropout_p=dropout_p)

    # A single query is aligned to the last key, so no future key exists.
    if Tq == 1:
        if 0 <= left < Tk - 1:
            start = Tk - (left + 1)
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return attention(q, k, v, is_causal=False, enable_gqa=enable_gqa, dropout_p=dropout_p)

    if (causal and Tq < Tk and (left < 0 or left >= Tk - 1)
            and enable_gqa and k.size(1) == 1 and q.is_cuda and q.dtype == torch.bfloat16
            and not dropout_p and not torch.is_grad_enabled() and not torch.compiler.is_compiling()):
        # Preserve the lower-right alignment while letting SDPA use a native
        # causal kernel. A dense bool mask sends this MQA cache append through
        # a different reduction path from the full-prefix and single-token calls.
        bias = causal_lower_right(Tq, Tk)
        return attention(q, k, v, attn_mask=bias, enable_gqa=True)

    # Unequal query/key lengths align to the lower right, as in FlashAttention.
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    # Causality already implies the right bound for every nonnegative right.
    # Start with a comparison instead of materializing an all-true mask.
    if not causal and right < 0:
        mask = col_idx >= row_idx - left
    else:
        mask = col_idx <= (row_idx if causal or right == 0 else row_idx + right)
        if 0 <= left < Tk - 1:
            mask &= col_idx >= row_idx - left

    return attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa, dropout_p=dropout_p)


def _document_attention_mask(positions, same_document, left):
    query_positions = positions[:, None]
    key_positions = positions[None, :]
    visible = key_positions <= query_positions
    if 0 <= left < positions.numel() - 1:
        visible = visible & (key_positions >= query_positions - left)
    return (visible & same_document).unsqueeze(1)


def packed_document_attention_masks(positions, starts, window_sizes):
    """Build complete causal document masks for the requested attention windows."""
    # Count transitions so reused document IDs cannot connect distant segments.
    segments = torch.cumsum(starts, dim=1, dtype=torch.int32)
    same_document = segments[:, :, None] == segments[:, None, :]
    return {
        window: _document_attention_mask(positions, same_document, window[0])
        for window in dict.fromkeys(window_sizes)
    }


def _cpu_bf16(q, k, v):
    # CPU fused BF16 SDPA can round identical document-local Q/K/V differently
    # for an explicit packed mask and an implicit causal mask. Keep the stored
    # KV cache in its original dtype and round only after the attention kernel.
    return q.device.type == "cpu" and q.dtype == k.dtype == v.dtype == torch.bfloat16


def _cpu_sdpa_inputs(q, k, v, backend, dropout_p):
    route = backend.cpu_attention if backend is not None else "reference"
    promote = route != "native-bf16" and _cpu_bf16(q, k, v)
    if promote:
        q, k, v = q.float(), k.float(), v.float()
    if q.device.type == "cpu" and route != "reference" and not dropout_p and q.size(1) != k.size(1):
        group_size = q.size(1) // k.size(1)
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)
    return q, k, v, promote


def _cpu_packed_reference(q, k, v, mask, attention):
    """Keep CPU BF16 inference reductions local to each document before rounding."""
    # For causal document masks, the first subdiagonal identifies boundaries.
    # A zero-width window already isolates every position in one call.
    adjacent = mask[:, 0].diagonal(offset=-1, dim1=-2, dim2=-1)
    enable_gqa = _enable_gqa(q, k)
    if adjacent.all() or not adjacent.any():
        return attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)

    rows = []
    for row, visible in enumerate(mask[:, 0]):
        boundaries = (~adjacent[row]).nonzero().flatten().add(1).tolist()
        start = 0
        parts = []
        for end in [*boundaries, q.size(2)]:
            span = slice(start, end)
            parts.append(attention(
                q[row:row + 1, :, span], k[row:row + 1, :, span], v[row:row + 1, :, span],
                attn_mask=visible[span, span], enable_gqa=enable_gqa,
            ))
            start = end
        rows.append(torch.cat(parts, dim=2))
    return torch.cat(rows, dim=0)


def _document_sdpa_attention(q, k, v, mask, dropout_p=0.0, *, backend=None):
    """Causal SDPA whose keys are restricted to the query's packed document."""
    if backend is not None:
        _check_packed_sdpa(backend.name)
    sequence_length = q.size(1)
    if k.size(1) != sequence_length or v.size(1) != sequence_length:
        raise ValueError("Document-isolated attention requires equal query/key/value lengths.")

    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    q, k, v, promote = _cpu_sdpa_inputs(q, k, v, backend, dropout_p)
    attention = partial(_selected_sdpa, backend=backend or SDPA, training=True)
    if (promote and not dropout_p and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and (backend is None or backend.cpu_attention == "reference")):
        # Masked keys change the FP32 reduction order at BF16 rounding ties.
        output = _cpu_packed_reference(q, k, v, mask, attention)
    else:
        output = attention(
            q, k, v, attn_mask=mask, enable_gqa=_enable_gqa(q, k), dropout_p=dropout_p,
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


def _gqa_inference_block(q, k, v, window_size, tf32):
    if not tf32:
        return _sdpa_attention(q.float(), k.float(), v.float(), True, window_size, True).to(q.dtype)
    # With TF32 enabled, the GQA math kernel can round full and cached scores
    # differently. Fold KV heads into batch and broadcast, never repeat the cache.
    # This lets ordinary FP32 SDPA use its efficient kernel without global flags.
    if torch.backends.cuda.mem_efficient_sdp_enabled() and v.size(-1) == q.size(-1):
        batch, heads, length, dim = q.shape
        groups = heads // k.size(1)
        query = q.reshape(batch * k.size(1), groups, length, dim).float()
        key, value = (t.reshape(-1, 1, t.size(2), dim).float().expand(-1, groups, -1, -1)
                      for t in (k, v))
        params = torch.backends.cuda.SDPAParams(query, key, value, None, 0., True, False)
        if torch.backends.cuda.can_use_efficient_attention(params):
            out = _sdpa_attention(query, key, value, True, window_size, False)
            return out.reshape_as(q).to(q.dtype)
    # An explicitly selected math kernel must also respect the user's TF32
    # policy elsewhere. Widen only this bounded block, retaining the same mask.
    return _sdpa_attention(q.double(), k.double(), v.double(), True, window_size, True).to(q.dtype)


def _causal_gqa_inference(q, k, v, window_size):
    """Accumulate in at least FP32 for both full-prefix and cached masks."""
    # PyTorch can dispatch BF16 GQA to different kernels for the two forms.
    tf32 = q.is_cuda and torch.backends.cuda.matmul.allow_tf32
    with torch.autocast(device_type="cuda", enabled=False):
        return _gqa_inference_block(q, k, v, window_size, tf32)


def _pytorch_attention(q, k, v, causal, window_size, backend, dropout_p=0.0, *, training=False):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    q, k, v, promote = _cpu_sdpa_inputs(q, k, v, backend, dropout_p)
    enable_gqa = _enable_gqa(q, k)
    if backend == TORCH_FA2:
        output = _torch_fa2_attention(q, k, v, causal, window_size, enable_gqa, dropout_p)
    elif (backend in (SDPA, SDPA_AUTO) and causal and enable_gqa and not dropout_p and q.is_cuda
          and q.dtype == k.dtype == v.dtype == torch.bfloat16 and 0 < q.size(2) <= k.size(2)
          # The stabilized eager reader probes SDPA kernel eligibility at
          # runtime. Compiled calls use native SDPA in the graph.
          and not torch.compiler.is_compiling()
          and torch.is_inference_mode_enabled()):
        output = _causal_gqa_inference(q, k, v, window_size)
    else:
        output = _sdpa_attention(q, k, v, causal, window_size, enable_gqa, dropout_p,
                                 backend=backend, training=training)
    return (output.bfloat16() if promote else output).transpose(1, 2)


def check_cached_attention_backend(backend, query_len, key_len, window_size, causal=True):
    """Reject cached-attention modes that a selected backend cannot execute."""
    if not causal or not isinstance(window_size, tuple) or len(window_size) != 2:
        raise ValueError("Cached attention requires causal=True and window_size=(left, 0)")
    left, right = window_size
    if isinstance(left, bool) or not isinstance(left, int) or left < -1 or right != 0:
        raise ValueError("Cached attention requires window_size=(left, 0), left >= -1")
    if backend.name == "fa4":
        raise RuntimeError("FA4 currently supports training attention only; KV cache is unavailable")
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
                    document_ids=None, _document_mask=None, dropout_p=0.0, _softmax_scale=None,
                    deterministic=False):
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
    # SDPA otherwise broadcasts singleton batch/head axes, silently pairing
    # one row's keys with another row's values. GQA shares *both* K and V.
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or 0 in q.shape or 0 in k.shape or 0 in v.shape:
        raise ValueError("Q, K and V must be non-empty four-dimensional tensors")
    if (q.size(0) != k.size(0) or k.shape[:3] != v.shape[:3]
            or q.size(-1) != k.size(-1) or q.size(2) % k.size(2)):
        raise ValueError("Incompatible Q, K and V batch, length or head dimensions")
    if document_ids is not None or _document_mask is not None:
        if deterministic:
            raise ValueError("Deterministic FA2 requires a continuous sequence")
        if _softmax_scale is not None:
            raise ValueError("Custom attention scaling requires an unpacked sequence")
        if not causal:
            raise ValueError("Document-isolated attention currently requires causal=True.")
        requested = os.environ.get(BACKEND_ENV) if backend is None else backend.requested
        if requested not in (None, "auto", "sdpa", "sdpa-auto", "sdpa-math",
                             "sdpa-flash", "sdpa-efficient", "sdpa-fa2"):
            raise ValueError(f"Attention backend {requested} cannot run this packed input. "
                             "Use SDPA, or the GPT FA2 variable-length route with document offsets.")
        if backend is not None and backend not in NATIVE_SDPA:
            _record_fallback(backend.name, "packed document layout requires segmented SDPA", None)
        if backend not in NATIVE_SDPA:
            backend = {
                "sdpa": SDPA, "sdpa-auto": SDPA_AUTO, "sdpa-math": SDPA_MATH,
                "sdpa-flash": SDPA_FLASH, "sdpa-efficient": SDPA_EFFICIENT,
                "sdpa-fa2": SDPA_FA2,
            }.get(requested, SDPA_AUTO)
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
        return _document_sdpa_attention(q, k, v, _document_mask, dropout_p, backend=backend)
    if backend is None:
        backend = resolve_attention_backend(q.device, q.dtype, q.size(-1))
    if deterministic and (backend.name != "fa2" or backend.implementation is None):
        raise ValueError("Deterministic backward requires the external FA2 backend")
    if backend.implementation is not None:
        options = {"deterministic": True} if deterministic else {}
        if dropout_p:
            if backend.name != "fa2":
                raise ValueError("Attention dropout requires SDPA or FA2")
            options["dropout_p"] = dropout_p
        if _softmax_scale is not None:
            options["softmax_scale"] = _softmax_scale
        return backend.implementation.flash_attn_func(q, k, v, causal=causal, window_size=window_size, **options)

    if _softmax_scale is not None:
        # Dense GQA training uses the same explicit score scale as external FA2.
        if (backend not in NATIVE_SDPA or not causal or q.size(1) != k.size(1)
                or 0 <= window_size[0] < k.size(1) - 1):
            raise ValueError("Custom SDPA scaling requires full causal self-attention")
        return _selected_sdpa(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            backend=backend, training=backend == SDPA, is_causal=True,
            enable_gqa=q.size(2) != k.size(2), dropout_p=dropout_p, scale=_softmax_scale,
        ).transpose(1, 2)

    return _pytorch_attention(q, k, v, causal, window_size, backend, dropout_p,
                              training=backend == SDPA)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=True, window_size=(-1, 0), *, backend=None,
                            _validated_pos=None, _store_only=False):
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
        _store_only: Validate and append SDPA keys/values for a discarded final
            layer output. Returns None without reading the prefix.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    if backend is None:
        backend = resolve_attention_backend(q.device, q.dtype, q.size(-1))
    pos, end_pos = _validate_cached_attention(
        q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size, backend,
        _validated_pos=_validated_pos,
    )
    if _store_only and (backend not in NATIVE_SDPA or k is None):
        raise ValueError("Store-only prefill requires an SDPA cache append")
    if backend.implementation is not None:
        # The external FA2 API accepts num_splits=1 to disable cross-split KV reduction.
        options = {"num_splits": 1} if backend.fa2_single_split else {}
        return backend.implementation.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size, **options
        )

    # The PyTorch implementations manage the KV cache explicitly.
    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:end_pos, :, :] = k
        v_cache[:, pos:end_pos, :, :] = v
        if _store_only:
            return None

    # The first query is aligned to end_pos - Tq, also for read-only decode.
    # Exclude expired history before casts and matmuls: a mask cannot undo NaN * 0.
    left = window_size[0]
    start = max(0, end_pos - q.size(1) - left) if left >= 0 else 0
    return _pytorch_attention(q, k_cache[:, start:end_pos], v_cache[:, start:end_pos],
                              causal, window_size, backend)


# =============================================================================
# Export the shared attention interface.
# =============================================================================
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
