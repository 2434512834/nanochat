"""Shared FlashAttention 2, FlashAttention 3, and PyTorch SDPA interface."""
import logging
import os
import json
import signal
import subprocess
import sys
from nanochat.offline import configure_offline_environment, offline_enabled

configure_offline_environment()

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right


logger = logging.getLogger(__name__)
BACKEND_ENV = "NANOCHAT_ATTENTION_BACKEND"
ATTENTION_BACKENDS = ("auto", "fa2", "fa2-torch", "fa3", "sdpa")
ATTENTION_PREFLIGHT_TIMEOUT_SECONDS = 480  # below NCCL's usual 600 s collective timeout


class _AttentionProbeCleanupError(RuntimeError):
    """A failed worker cleanup must abort backend fallback."""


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
    configure_offline_environment()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from kernels import get_kernel, has_kernel

    def load(repo_id):
        try:
            return get_kernel(repo_id).flash_attn_interface
        except Exception as error:
            if offline_enabled():
                raise FileNotFoundError(
                    f"Compatible cached FA3 kernel {repo_id} is missing or cannot be loaded on {device}; "
                    "NANOCHAT_OFFLINE=1 forbids fetching one"
                ) from error
            raise

    with torch.cuda.device(device):
        major, _ = torch.cuda.get_device_capability(device)
        if major == 9:
            return load("varunneal/flash-attention-3")
        hf_kernel = "kernels-community/flash-attn3"
        if offline_enabled():
            # This installed kernels version implements has_kernel through the
            # Hub API, which cannot answer from cache in offline mode.
            return load(hf_kernel)
        if has_kernel(hf_kernel):
            return load(hf_kernel)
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


def preflight_attention_backend(backend, device, dtype, head_dim, n_head, n_kv_head,
                                window_sizes, *, sequence_len=None):
    """Check model head/window shapes without probing beyond its context length."""
    device = torch.device(device)
    if sequence_len is not None and (isinstance(sequence_len, bool)
                                     or not isinstance(sequence_len, int)
                                     or sequence_len < 1):
        raise ValueError("sequence_len must be a positive integer")
    prefill_len = 8 if sequence_len is None else min(8, max(1, sequence_len - 1))
    cache_capacity = 9 if sequence_len is None else min(sequence_len, prefill_len + 1)
    generator = torch.Generator(device=device).manual_seed(1730)
    checked = []
    for window_size in dict.fromkeys(window_sizes):
        # This deterministic check rejects unsupported cached chunk shapes
        # before a backend has a chance to mutate a real model cache.
        left = window_size[0]
        if left >= 0:
            query_len = 2 if sequence_len is None else min(2, sequence_len)
            key_len = left + 2 if sequence_len is None else min(left + 2, sequence_len)
            check_cached_attention_backend(backend, query_len, key_len, window_size)
        shape_q = (1, prefill_len, n_head, head_dim)
        shape_kv = (1, prefill_len, n_kv_head, head_dim)
        with torch.enable_grad():
            q = torch.randn(shape_q, device=device, dtype=dtype, generator=generator, requires_grad=True)
            k = torch.randn(shape_kv, device=device, dtype=dtype, generator=generator, requires_grad=True)
            v = torch.randn(shape_kv, device=device, dtype=dtype, generator=generator, requires_grad=True)
            output = flash_attn_func(q, k, v, causal=True, window_size=window_size, backend=backend)
            grads = torch.autograd.grad(output.float().square().mean(), (q, k, v))
            if not all(torch.isfinite(value).all().item() for value in (output, *grads)):
                raise RuntimeError(f"nonfinite attention output/gradient for window {window_size}")
        with torch.no_grad():
            k_cache = torch.zeros((1, cache_capacity, n_kv_head, head_dim), device=device, dtype=dtype)
            v_cache = torch.zeros_like(k_cache)
            lengths = torch.zeros(1, device=device, dtype=torch.int32)
            cached = flash_attn_with_kvcache(
                q.detach(), k_cache, v_cache, k=k.detach(), v=v.detach(),
                cache_seqlens=lengths, causal=True, window_size=window_size,
                backend=backend,
            )
            if not torch.isfinite(cached).all().item():
                raise RuntimeError(f"nonfinite cached attention output for window {window_size}")
            if not torch.equal(k_cache[:, :prefill_len], k.detach()):
                raise RuntimeError(f"cache write failed for window {window_size}")
            if cache_capacity > prefill_len:
                lengths.fill_(prefill_len)
                q1 = q[:, :1].detach()
                k1 = k[:, :1].detach()
                v1 = v[:, :1].detach()
                cached = flash_attn_with_kvcache(
                    q1, k_cache, v_cache, k=k1, v=v1, cache_seqlens=lengths,
                    causal=True, window_size=window_size, backend=backend,
                )
                if not torch.isfinite(cached).all().item():
                    raise RuntimeError(f"nonfinite cached decode for window {window_size}")
        checked.append(window_size)
    return checked


def _run_isolated_attention_probe(spec, *, timeout_seconds=ATTENTION_PREFLIGHT_TIMEOUT_SECONDS):
    """Probe one explicit backend in a disposable Python process."""
    with TemporaryDirectory(prefix="nanochat-attention-preflight-") as directory_name:
        directory = Path(directory_name)
        spec_path = directory / "spec.json"
        result_path = directory / "result.json"
        log_path = directory / "worker.log"
        spec_path.write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
        command = [sys.executable, "-m", "nanochat.attention_preflight_worker",
                   "--spec", str(spec_path), "--result", str(result_path)]
        environment = os.environ.copy()
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            environment.pop(key, None)
        timed_out = False
        with log_path.open("wb") as log:
            process = None
            try:
                process = subprocess.Popen(
                    command, cwd=Path(__file__).resolve().parents[1], env=environment,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                process.communicate(timeout=timeout_seconds)
            except BaseException as error:
                # The worker owns a separate session, so interrupting this
                # process does not interrupt it. Kill its group and reap the
                # direct child before propagating an interrupted call.
                cleanup_error = None
                if process is not None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except OSError as failure:
                        cleanup_error = failure
                    try:
                        process.wait(timeout=10)
                    except BaseException as failure:
                        cleanup_error = failure
                if isinstance(error, subprocess.TimeoutExpired):
                    if cleanup_error is not None:
                        raise _AttentionProbeCleanupError(
                            f"Could not clean up attention worker {process.pid}: {cleanup_error}"
                        ) from cleanup_error
                    timed_out = True
                else:
                    if cleanup_error is not None:
                        if isinstance(error, (KeyboardInterrupt, SystemExit)):
                            logger.warning("Attention worker cleanup failed after %s: %s",
                                           type(error).__name__, cleanup_error)
                            raise
                        raise _AttentionProbeCleanupError(
                            f"Could not clean up attention worker {process.pid}: {cleanup_error}"
                        ) from cleanup_error
                    raise
        try:
            worker = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            worker = None
        success = (not timed_out and process.returncode == 0
                   and isinstance(worker, dict) and worker.get("status") == "ok"
                   and worker.get("pid") == process.pid
                   and worker.get("backend") == spec["backend"])
        return {
            "status": "ok" if success else "error", "pid": process.pid,
            "exit_code": process.returncode, "timed_out": timed_out,
            "stage": worker.get("stage") if isinstance(worker, dict) else "process",
            "error": (None if success else
                      worker.get("message") if isinstance(worker, dict) else
                      log_path.read_bytes()[-4096:].decode("utf-8", errors="replace")),
            "checked_windows": worker.get("checked_windows") if success else None,
        }


def _gather_attention_reports(local):
    if not (dist.is_available() and dist.is_initialized()):
        return [local]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return gathered


def _resolve_isolated_attention_backend(device, dtype, head_dim, n_head, n_kv_head,
                                        window_sizes, effective, sequence_len=None):
    """Make every Rank choose a backend only after all isolated probes pass."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    signature = {
        "requested": effective, "dtype": str(dtype), "head_dim": head_dim,
        "n_head": n_head, "n_kv_head": n_kv_head,
        "window_sizes": [list(window) for window in window_sizes],
        "sequence_len": sequence_len,
    }
    signatures = _gather_attention_reports(signature)
    if any(item != signature for item in signatures):
        raise RuntimeError(f"Attention preflight configuration differs across ranks: {signatures}")
    candidates = ("fa3", "fa2", "sdpa") if effective == "auto" else (effective,)
    attempts = []
    for name in candidates:
        spec = {**signature, "backend": name, "device": str(device)}
        try:
            local = _run_isolated_attention_probe(spec)
        except _AttentionProbeCleanupError as error:
            local = {"status": "error", "pid": None, "stage": "cleanup",
                     "error": str(error), "cleanup_failed": True}
        except Exception as error:
            local = {"status": "error", "pid": None, "stage": "launch",
                     "error": f"{type(error).__name__}: {error}"}
        ranks = _gather_attention_reports(local)
        failures = [f"rank {index} worker {item.get('pid')}: "
                    f"{item.get('stage')}: {item.get('error')}"
                    for index, item in enumerate(ranks) if item.get("status") != "ok"]
        attempts.append({
            "backend": name, "stage": "passed" if not failures else "isolated_probe",
            "pid": local.get("pid"), "rank_reports": ranks,
            "error": "; ".join(failures) if failures else None,
        })
        if any(item.get("cleanup_failed") for item in ranks):
            raise RuntimeError(
                f"Attention backend {name} worker cleanup failed: {'; '.join(failures)}"
            )
        if failures:
            if effective != "auto":
                raise RuntimeError(f"Attention backend {name} isolated probe failed: {'; '.join(failures)}")
            logger.warning("Attention backend %s failed isolated probe: %s", name, "; ".join(failures))
            continue
        try:
            # Only safe loading and capability checks run in the training process.
            backend = resolve_attention_backend(device, dtype, head_dim, requested=name)
        except Exception as error:
            # Even a loader error can have an unknown CUDA side effect. Never
            # run a distributed collective in this parent after such an error.
            raise RuntimeError(
                f"Attention backend {name} changed after isolated probe: {error}"
            ) from error
        return backend, {
            "selected": backend.name, "device": str(device), "dtype": str(dtype),
            "head_dim": head_dim, "n_head": n_head, "n_kv_head": n_kv_head,
            "sequence_len": sequence_len,
            "windows": local["checked_windows"], "attempts": attempts,
            "isolated": True, "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
    raise RuntimeError(f"No Attention backend passed isolated preflight: {attempts}")


def resolve_isolated_attention_backend(device, dtype, head_dim, n_head, n_kv_head,
                                       window_sizes, requested=None, *, sequence_len=None):
    """Bind a backend; CUDA kernels are probed only in disposable workers."""
    effective = os.environ.get(BACKEND_ENV, "auto") if requested is None else requested
    if effective not in ATTENTION_BACKENDS:
        raise ValueError(f"Invalid attention backend {effective!r}")
    device = torch.device(device)
    if device.type == "cuda":
        return _resolve_isolated_attention_backend(
            device, dtype, head_dim, n_head, n_kv_head, window_sizes, effective,
            sequence_len=sequence_len,
        )
    name = "sdpa" if effective == "auto" else effective
    backend = resolve_attention_backend(device, dtype, head_dim, requested=name)
    if sequence_len is None:
        checked = preflight_attention_backend(
            backend, device, dtype, head_dim, n_head, n_kv_head, window_sizes,
        )
    else:
        checked = preflight_attention_backend(
            backend, device, dtype, head_dim, n_head, n_kv_head, window_sizes,
            sequence_len=sequence_len,
        )
    return backend, {
        "selected": backend.name, "device": str(device), "dtype": str(dtype),
        "head_dim": head_dim, "n_head": n_head, "n_kv_head": n_kv_head,
        "sequence_len": sequence_len,
        "windows": checked, "attempts": [
            {"backend": name, "stage": "passed", "error": None}],
        "isolated": False, "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _safe_auto_load_failure(error):
    """Only known availability failures may be retried in this direct probe API."""
    chain = []
    current = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    unsafe = (
        "device-side assert", "illegal memory", "cuda error", "cuda runtime",
        "out of memory", "unspecified launch failure", "misaligned address",
        "cublas_status", "cudnn_status",
    )
    if any(isinstance(item, torch.cuda.OutOfMemoryError)
           or any(fragment in str(item).lower() for fragment in unsafe)
           for item in chain):
        return False
    cause = chain[-1]
    if isinstance(cause, (ImportError, FileNotFoundError)):
        return True
    return any(fragment in str(cause).lower() for fragment in (
        "unsupported gpu compute capability", "unsupported dtype",
        "head dimension", "no compatible kernel build was found",
        "missing the required attention interfaces",
    ))


def resolve_preflighted_attention_backend(device, dtype, head_dim, n_head, n_kv_head,
                                         window_sizes, requested=None, *, sequence_len=None):
    """Direct probe API for disposable workers and existing callers.

    Production GPT configuration uses ``resolve_isolated_attention_backend``.
    """
    effective = os.environ.get(BACKEND_ENV, "auto") if requested is None else requested
    if effective not in ATTENTION_BACKENDS:
        raise ValueError(f"Invalid attention backend {effective!r}")
    device = torch.device(device)
    candidates = (("fa3", "fa2", "sdpa") if device.type == "cuda" and effective == "auto"
                  else ("sdpa",) if effective == "auto" else (effective,))
    attempts = []
    for name in candidates:
        backend = None
        try:
            backend = resolve_attention_backend(device, dtype, head_dim, requested=name)
            if sequence_len is None:
                checked = preflight_attention_backend(
                    backend, device, dtype, head_dim, n_head, n_kv_head, window_sizes,
                )
            else:
                checked = preflight_attention_backend(
                    backend, device, dtype, head_dim, n_head, n_kv_head, window_sizes,
                    sequence_len=sequence_len,
                )
            attempts.append({"backend": name, "stage": "passed", "error": None})
            return backend, {
                "selected": backend.name, "device": str(device), "dtype": str(dtype),
                "head_dim": head_dim, "n_head": n_head, "n_kv_head": n_kv_head,
                "sequence_len": sequence_len,
                "windows": checked, "attempts": attempts,
                "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            }
        except Exception as error:
            stage = "probe" if backend is not None else "load"
            summary = f"{type(error).__name__}: {error}"
            attempts.append({"backend": name, "stage": stage, "error": summary})
            if effective != "auto" or stage == "probe" or not _safe_auto_load_failure(error):
                raise RuntimeError(
                    f"Attention backend {name} failed {stage} on {device}, dtype={dtype}, "
                    f"heads={n_head}/{n_kv_head}, head_dim={head_dim}: {summary}"
                ) from error
            logger.warning("Attention backend %s is unavailable on %s: %s; trying next backend", name, device, summary)
    raise RuntimeError(f"No Attention backend passed preflight on {device}: {attempts}")


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, causal, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    left, right = window_size

    # Full bidirectional cross-attention never needs a quadratic mask.
    if not causal and left < 0 and right < 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Full context with equal lengths can also use SDPA without a mask.
    if Tq == Tk and (left < 0 or left >= Tk - 1) and (causal or right < 0 or right >= Tk - 1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=enable_gqa)

    # A single query is aligned to the last key, so no future key exists.
    if Tq == 1:
        if left >= 0 and left < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (left + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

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

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def _document_attention_mask(positions, same_document, left):
    query_positions = positions[:, None]
    key_positions = positions[None, :]
    visible = key_positions <= query_positions
    if 0 <= left < positions.numel() - 1:
        visible = visible & (key_positions >= query_positions - left)
    return (visible & same_document).unsqueeze(1)


def packed_document_attention_masks(positions, starts, window_sizes):
    """Build one causal mask per distinct window for a full packed forward."""
    # Count transitions so reused document IDs cannot connect distant segments.
    segments = torch.cumsum(starts, dim=1, dtype=torch.int32)
    same_document = segments[:, :, None] == segments[:, None, :]
    return {
        window: _document_attention_mask(positions, same_document, window[0])
        for window in dict.fromkeys(window_sizes)
    }


def _segmented_sdpa_attention(q, k, v, mask):
    """Causal SDPA whose keys are restricted to the query's packed document."""
    sequence_length = q.size(1)
    if k.size(1) != sequence_length or v.size(1) != sequence_length:
        raise ValueError("Document-isolated attention requires equal query/key/value lengths.")

    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    output = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1),
    )
    return output.transpose(1, 2)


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
        output = _sdpa_attention(q, k, v, causal, window_size, enable_gqa)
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
                    document_ids=None, _document_mask=None):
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
        return _segmented_sdpa_attention(q, k, v, _document_mask)
    if backend is None:
        backend = resolve_attention_backend(q.device, q.dtype, q.size(-1))
    if backend.implementation is not None:
        return backend.implementation.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    return _pytorch_attention(q, k, v, causal, window_size, backend)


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
