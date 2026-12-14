"""Compare the available Flash Attention backends with SDPA and test selection."""

import argparse
import os
from types import SimpleNamespace

import torch
import pytest
from torch.nn.attention import SDPBackend, sdpa_kernel
import nanochat.flash_attention as fa_module
from nanochat.flash_attention import (
    AttentionBackend,
    BACKEND_ENV,
    add_attention_backend_argument,
    flash_attn,
    resolve_attention_backend,
    resolve_preflighted_attention_backend,
)
from nanochat.engine import KVCache


def require_cuda_backend(name, dtype, head_dim):
    if not torch.cuda.is_available():
        if os.environ.get(BACKEND_ENV) == name:
            pytest.fail(f"CUDA is required to verify the requested {name} backend")
        pytest.skip("CUDA unavailable")
    try:
        return resolve_attention_backend("cuda", dtype, head_dim, requested=name)
    except RuntimeError as exc:
        if os.environ.get(BACKEND_ENV) == name:
            raise
        pytest.skip(str(exc))


def test_auto_kernel_probe_failure_does_not_retry_in_same_cuda_process(monkeypatch):
    visited = []

    def resolve(_device, _dtype, _head_dim, requested):
        visited.append(requested)
        return AttentionBackend(requested)

    def probe(backend, *_args):
        if backend.name == "fa3":
            raise RuntimeError("CUDA error: device-side assert triggered")
        return [(8, 0)]

    monkeypatch.setattr(fa_module, "resolve_attention_backend", resolve)
    monkeypatch.setattr(fa_module, "preflight_attention_backend", probe)
    with pytest.raises(RuntimeError, match="fa3 failed probe"):
        resolve_preflighted_attention_backend(
            "cuda:0", torch.bfloat16, 64, 2, 2, [(8, 0)], requested="auto",
        )
    assert visited == ["fa3"]


def test_auto_safe_kernel_import_failure_can_try_next_backend(monkeypatch):
    visited = []

    def resolve(_device, _dtype, _head_dim, requested):
        visited.append(requested)
        if requested == "fa3":
            raise RuntimeError("FA3 module unavailable") from ModuleNotFoundError("kernels")
        return AttentionBackend(requested)

    monkeypatch.setattr(fa_module, "resolve_attention_backend", resolve)
    monkeypatch.setattr(fa_module, "preflight_attention_backend", lambda *_args: [(8, 0)])
    backend, report = resolve_preflighted_attention_backend(
        "cuda:0", torch.bfloat16, 64, 2, 2, [(8, 0)], requested="auto",
    )
    assert backend.name == "fa2"
    assert visited == ["fa3", "fa2"]
    assert [attempt["stage"] for attempt in report["attempts"]] == ["load", "passed"]


def test_auto_wrapped_cuda_load_failure_does_not_retry(monkeypatch):
    visited = []

    def resolve(_device, _dtype, _head_dim, requested):
        visited.append(requested)
        try:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        except RuntimeError as cuda_error:
            try:
                raise FileNotFoundError("kernel cache unavailable") from cuda_error
            except FileNotFoundError as cache_error:
                raise RuntimeError("backend unavailable") from cache_error

    monkeypatch.setattr(fa_module, "resolve_attention_backend", resolve)
    with pytest.raises(RuntimeError, match="fa3 failed load"):
        resolve_preflighted_attention_backend(
            "cuda:0", torch.bfloat16, 64, 2, 2, [(8, 0)], requested="auto",
        )
    assert visited == ["fa3"]


def test_preflight_cached_chunk_stays_within_model_context(monkeypatch):
    calls = []

    def fake_forward(q, k, v, **_kwargs):
        return q + k + v

    def fake_cached(q, k_cache, v_cache, *, k, v, cache_seqlens, **_kwargs):
        position = int(cache_seqlens[0].item())
        calls.append((k_cache.size(1), position, q.size(1), k.size(1)))
        k_cache[:, position:position + k.size(1)].copy_(k)
        v_cache[:, position:position + v.size(1)].copy_(v)
        return q

    monkeypatch.setattr(fa_module, "flash_attn_func", fake_forward)
    monkeypatch.setattr(fa_module, "flash_attn_with_kvcache", fake_cached)
    fa2_torch = fa_module.AttentionBackend("fa2-torch")

    assert fa_module.preflight_attention_backend(
        fa2_torch, "cpu", torch.float32, 64, 1, 1, [(512, 0)],
        sequence_len=512,
    ) == [(512, 0)]
    assert calls == [(9, 0, 8, 8), (9, 8, 1, 1)]
    calls.clear()
    assert fa_module.preflight_attention_backend(
        fa2_torch, "cpu", torch.float32, 64, 1, 1, [(8, 0)],
        sequence_len=8,
    ) == [(8, 0)]
    assert calls == [(8, 0, 7, 7), (8, 7, 1, 1)]
    with pytest.raises(RuntimeError, match="full attention for multi-token"):
        fa_module.preflight_attention_backend(
            fa2_torch, "cpu", torch.float32, 64, 1, 1, [(128, 0)],
            sequence_len=512,
        )


def test_sdpa_public_attention_respects_noncausal_and_both_window_sides():
    q = torch.zeros(1, 4, 1, 8)
    k = torch.zeros_like(q)
    v = torch.arange(4, dtype=torch.float32).reshape(1, 4, 1, 1).expand_as(q)

    full = flash_attn.flash_attn_func(
        q, k, v, causal=False, window_size=(-1, -1), backend=fa_module.SDPA,
    )
    local = flash_attn.flash_attn_func(
        q, k, v, causal=False, window_size=(1, 1), backend=fa_module.SDPA,
    )
    causal = flash_attn.flash_attn_func(
        q, k, v, causal=True, window_size=(-1, -1), backend=fa_module.SDPA,
    )
    cross = flash_attn.flash_attn_func(
        q[:, :2], k, v, causal=False, window_size=(-1, -1), backend=fa_module.SDPA,
    )
    cross_local = flash_attn.flash_attn_func(
        q[:, :2], k, v, causal=False, window_size=(1, 0), backend=fa_module.SDPA,
    )

    torch.testing.assert_close(full[0, :, 0, 0], torch.full((4,), 1.5))
    torch.testing.assert_close(local[0, :, 0, 0], torch.tensor([0.5, 1.0, 2.0, 2.5]))
    torch.testing.assert_close(causal[0, :, 0, 0], torch.tensor([0.0, 0.5, 1.0, 1.5]))
    torch.testing.assert_close(cross[0, :, 0, 0], torch.full((2,), 1.5))
    torch.testing.assert_close(cross_local[0, :, 0, 0], torch.tensor([1.5, 2.5]))


@pytest.fixture(params=["fa2", "fa3"])
def compare_flash_with_sdpa(request):
    if not torch.cuda.is_available():
        require_cuda_backend(request.param, torch.bfloat16, 128)

    def compare(run, head_dim, dtype=torch.bfloat16):
        if request.param == "fa3" and dtype == torch.float16:
            pytest.skip("nanochat selects FA3 only for BF16")
        flash_backend = require_cuda_backend(request.param, dtype, head_dim)
        sdpa = resolve_attention_backend("cuda", dtype, head_dim, requested="sdpa")
        return run(flash_backend), run(sdpa)

    return compare


def assert_close(t1, t2, name, atol=1e-2, rtol=1e-2):
    """Assert two tensors are close, with helpful error message."""
    max_diff = (t1 - t2).abs().max().item()
    mean_diff = (t1 - t2).abs().mean().item()
    assert torch.allclose(t1, t2, atol=atol, rtol=rtol), \
        f"{name}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
    return max_diff, mean_diff


@pytest.mark.parametrize("backend_name", ["sdpa", "fa2", "fa2-torch", "fa3"])
def test_gpu_cached_read_only_sliding_window(backend_name):
    backend = require_cuda_backend(backend_name, torch.bfloat16, 64)
    q = torch.zeros(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.zeros(1, 4, 1, 64, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    v_cache[:, 0] = 10
    v_cache[:, 1] = 20
    v_cache[:, 2] = 30
    positions = torch.tensor([3], device="cuda", dtype=torch.int32)
    output = flash_attn.flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=positions,
        causal=True, window_size=(1, 0), backend=backend,
    )
    torch.testing.assert_close(output, torch.full_like(output, 25), atol=0, rtol=0)
    assert positions.item() == 3
    assert torch.all(v_cache[:, 3] == 0)


@pytest.mark.parametrize("backend_name", ["sdpa", "fa2", "fa2-torch", "fa3"])
def test_gpu_cached_overflow_preserves_state(backend_name):
    backend = require_cuda_backend(backend_name, torch.bfloat16, 64)
    q = torch.zeros(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.zeros(1, 2, 1, 64, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    positions = torch.tensor([2], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="capacity exceeded"):
        flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=q, v=q, cache_seqlens=positions,
            causal=True, window_size=(-1, 0), backend=backend,
        )
    assert positions.item() == 2
    assert torch.all(k_cache == 0)
    assert torch.all(v_cache == 0)


# =============================================================================
# Flash Attention vs SDPA comparison tests
# =============================================================================
class TestFlashAttentionVsSDPA:
    """Compare each available Flash Attention implementation with SDPA."""

    DEVICE = "cuda"
    DTYPE = torch.bfloat16

    def test_basic_causal(self, compare_flash_with_sdpa):
        """Basic causal attention."""
        B, T, H, D = 2, 64, 4, 32
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0), backend=backend)

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "basic_causal")
        print(f"basic_causal: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_full_context(self, compare_flash_with_sdpa):
        """Full context (window_size=-1)."""
        B, T, H, D = 2, 128, 4, 32
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(-1, -1), backend=backend)

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "full_context")
        print(f"full_context: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_sliding_window(self, compare_flash_with_sdpa):
        """Sliding window attention."""
        B, T, H, D = 2, 128, 4, 32
        window = 32
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(window, 0), backend=backend)

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "sliding_window")
        print(f"sliding_window: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_gqa(self, compare_flash_with_sdpa):
        """Group Query Attention (fewer KV heads than Q heads)."""
        B, T, D = 2, 64, 32
        n_heads = 8
        n_kv_heads = 2

        q = torch.randn(B, T, n_heads, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, n_kv_heads, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, n_kv_heads, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0), backend=backend)

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "gqa")
        print(f"gqa: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_larger_model(self, compare_flash_with_sdpa):
        """Larger dimensions closer to real model."""
        B, T, H, D = 4, 256, 12, 64
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(-1, -1), backend=backend)

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "larger_model")
        print(f"larger_model: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_kvcache_prefill(self, compare_flash_with_sdpa):
        """Test prefill (inserting multiple tokens into empty cache)."""
        B, T_max, H, D = 2, 64, 4, 32
        T_prefill = 16

        q = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            k_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            v_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            cache_seqlens = torch.zeros(B, dtype=torch.int32, device=self.DEVICE)
            return flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k, v=v,
                cache_seqlens=cache_seqlens,
                causal=True, window_size=(T_max, 0), backend=backend
            )

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "prefill")
        print(f"prefill: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_kvcache_single_token(self, compare_flash_with_sdpa):
        """Test single token generation (cache already has content)."""
        B, T_max, H, D = 2, 64, 4, 32
        T_prefill = 16

        k_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        q_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            k_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            v_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            k_cache[:, :T_prefill, :, :] = k_init
            v_cache[:, :T_prefill, :, :] = v_init
            cache_seqlens = torch.full((B,), T_prefill, dtype=torch.int32, device=self.DEVICE)
            return flash_attn.flash_attn_with_kvcache(
                q_single, k_cache, v_cache, k=k_single, v=v_single,
                cache_seqlens=cache_seqlens,
                causal=True, window_size=(T_max, 0), backend=backend
            )

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "single_token")
        print(f"single_token: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_kvcache_single_token_sliding_window(self, compare_flash_with_sdpa):
        """Test single token decode with sliding window smaller than cache size.

        This catches the bug where SDPA ignores window_size during Tq=1 decode.
        When window < Tk, FA3 only attends to the last (window+1) tokens,
        but SDPA was attending to all cached tokens.
        """
        B, T_max, H, D = 2, 64, 4, 32
        T_prefill = 32  # Enough tokens to exceed window
        window = 8      # Window SMALLER than cache size

        k_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        q_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run(backend):
            k_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            v_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            k_cache[:, :T_prefill, :, :] = k_init
            v_cache[:, :T_prefill, :, :] = v_init
            cache_seqlens = torch.full((B,), T_prefill, dtype=torch.int32, device=self.DEVICE)
            return flash_attn.flash_attn_with_kvcache(
                q_single, k_cache, v_cache, k=k_single, v=v_single,
                cache_seqlens=cache_seqlens,
                causal=True, window_size=(window, 0), backend=backend  # window=8 < Tk=33
            )

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "single_token_sliding_window")
        print(f"single_token_sliding_window: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    @pytest.mark.parametrize(
        "kv_heads, head_dim, dtype",
        [(4, 128, torch.bfloat16), (2, 128, torch.bfloat16), (2, 130, torch.float16)],
        ids=["mha-bf16", "gqa-bf16", "gqa-fp16-padded-head"],
    )
    def test_backward_gradients_match(self, compare_flash_with_sdpa, kv_heads, head_dim, dtype):
        """Verify Q, K and V gradients for both model head layouts and FA2 dtypes."""
        B, T, H, D = 2, 64, 4, head_dim
        window_size = (16, 0) if kv_heads < H else (T, 0)

        q_data = torch.randn(B, T, H, D, device=self.DEVICE, dtype=dtype)
        k_data = torch.randn(B, T, kv_heads, D, device=self.DEVICE, dtype=dtype)
        v_data = torch.randn(B, T, kv_heads, D, device=self.DEVICE, dtype=dtype)
        output_gradient = torch.randn_like(q_data)

        def run(backend):
            q = q_data.clone().requires_grad_(True)
            k = k_data.clone().requires_grad_(True)
            v = v_data.clone().requires_grad_(True)
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size, backend=backend)
            y.backward(output_gradient)
            return y.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        flash_result, sdpa_result = compare_flash_with_sdpa(run, D, dtype)
        y_flash, q_grad_flash, k_grad_flash, v_grad_flash = flash_result
        y_sdpa, q_grad_sdpa, k_grad_sdpa, v_grad_sdpa = sdpa_result

        max_diff, mean_diff = assert_close(y_flash, y_sdpa, "backward_output")
        print(f"backward_output: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        max_diff, mean_diff = assert_close(q_grad_flash, q_grad_sdpa, "q_grad", atol=0.05, rtol=0.05)
        print(f"q_grad: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        max_diff, mean_diff = assert_close(k_grad_flash, k_grad_sdpa, "k_grad", atol=0.05, rtol=0.05)
        print(f"k_grad: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        max_diff, mean_diff = assert_close(v_grad_flash, v_grad_sdpa, "v_grad", atol=0.05, rtol=0.05)
        print(f"v_grad: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_gqa_kvcache_chunk(self, compare_flash_with_sdpa):
        """Append a short chunk to a GQA cache with a causal sliding window."""
        B, H, kv_heads, D = 2, 4, 2, 128
        past, new, capacity = 8, 3, 16
        q = torch.randn(B, new, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, new, kv_heads, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn_like(k)
        initial_k = torch.randn(B, capacity, kv_heads, D, device=self.DEVICE, dtype=self.DTYPE)
        initial_v = torch.randn_like(initial_k)
        expected_k, expected_v = initial_k.clone(), initial_v.clone()
        expected_k[:, past:past + new] = k
        expected_v[:, past:past + new] = v

        def run(backend):
            k_cache, v_cache = initial_k.clone(), initial_v.clone()
            cache_seqlens = torch.full((B,), past, dtype=torch.int32, device=self.DEVICE)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
                causal=True, window_size=(4, 0), backend=backend,
            )
            torch.testing.assert_close(k_cache, expected_k, atol=0, rtol=0)
            torch.testing.assert_close(v_cache, expected_v, atol=0, rtol=0)
            assert torch.all(cache_seqlens == past)
            return y

        y_flash, y_sdpa = compare_flash_with_sdpa(run, D)
        assert_close(y_flash, y_sdpa, "GQA cache chunk")


# =============================================================================
# SDPA-only tests (run on any device)
# =============================================================================
class TestSDPAOnly:
    """Test SDPA fallback works correctly. Runs on any device."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    def test_basic_forward(self):
        """Test SDPA forward pass produces valid output."""
        B, T, H, D = 2, 64, 4, 32
        backend = resolve_attention_backend(self.DEVICE, self.DTYPE, D, requested="sdpa")
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0), backend=backend)

        assert y.shape == (B, T, H, D)
        assert not torch.isnan(y).any(), "Output contains NaN"

    def test_backward(self):
        """Test gradients flow through SDPA."""
        B, T, H, D = 2, 32, 4, 16
        backend = resolve_attention_backend(self.DEVICE, self.DTYPE, D, requested="sdpa")
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE, requires_grad=True)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE, requires_grad=True)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE, requires_grad=True)

        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0), backend=backend)
        loss = y.sum()
        loss.backward()

        assert q.grad is not None, "No gradient for q"
        assert k.grad is not None, "No gradient for k"
        assert v.grad is not None, "No gradient for v"
        assert not torch.isnan(q.grad).any(), "NaN in q gradient"

    def test_kvcache(self):
        """Test SDPA with KV cache."""
        B, T_max, H, D = 2, 64, 4, 32
        backend = resolve_attention_backend(self.DEVICE, self.DTYPE, D, requested="sdpa")
        n_layers = 1

        cache = KVCache(
            batch_size=B, num_heads=H, seq_len=T_max, head_dim=D,
            num_layers=n_layers, device=self.DEVICE, dtype=self.DTYPE
        )
        k_cache, v_cache = cache.get_layer_cache(0)

        # Prefill
        T_prefill = 16
        q = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)

        y = flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v,
            cache_seqlens=cache.cache_seqlens,
            causal=True, window_size=(T_max, 0), backend=backend,
        )
        cache.advance(T_prefill)

        assert y.shape == (B, T_prefill, H, D)
        assert cache.get_pos() == T_prefill

        # Generate single token
        q_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)

        y_single = flash_attn.flash_attn_with_kvcache(
            q_single, k_cache, v_cache, k=k_single, v=v_single,
            cache_seqlens=cache.cache_seqlens,
            causal=True, window_size=(T_max, 0), backend=backend,
        )
        cache.advance(1)

        assert y_single.shape == (B, 1, H, D)
        assert cache.get_pos() == T_prefill + 1


def test_cached_attention_rejects_full_cache_before_backend_dispatch():
    """A full cache must not silently drop a write or enter an external kernel."""
    q = torch.randn(1, 1, 1, 4)
    k_cache = torch.randn(1, 2, 1, 4)
    v_cache = torch.randn_like(k_cache)
    positions = torch.tensor([2], dtype=torch.int32)
    before = k_cache.clone(), v_cache.clone(), positions.clone()

    def forbidden_kernel(*args, **kwargs):
        pytest.fail("invalid write reached the backend")

    fake_backend = fa_module.AttentionBackend(
        "fa3", SimpleNamespace(flash_attn_with_kvcache=forbidden_kernel)
    )
    with pytest.raises((ValueError, RuntimeError)):
        flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=q, v=q, cache_seqlens=positions,
            causal=True, window_size=(-1, 0), backend=fake_backend,
        )
    for actual, original in zip((k_cache, v_cache, positions), before, strict=True):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)


def test_cached_attention_can_fill_last_slot_exactly():
    q = torch.zeros(1, 1, 1, 4)
    k = torch.ones_like(q)
    v = torch.full_like(q, 7)
    k_cache = torch.zeros(1, 3, 1, 4)
    v_cache = torch.zeros_like(k_cache)
    positions = torch.tensor([2], dtype=torch.int32)
    flash_attn.flash_attn_with_kvcache(
        q, k_cache, v_cache, k=k, v=v, cache_seqlens=positions,
        causal=True, window_size=(-1, 0), backend=fa_module.SDPA,
    )
    torch.testing.assert_close(k_cache[:, 2:3], k)
    torch.testing.assert_close(v_cache[:, 2:3], v)
    assert positions.item() == 2  # The model advances after all layers.


def test_validated_cache_position_matches_strict_path_without_scalar_reads(monkeypatch):
    q = torch.randn(2, 1, 2, 4)
    k = torch.randn(2, 1, 1, 4)
    v = torch.randn_like(k)
    initial_k = torch.randn(2, 5, 1, 4)
    initial_v = torch.randn_like(initial_k)
    positions = torch.tensor([2, 2], dtype=torch.int32)
    kwargs = dict(k=k, v=v, cache_seqlens=positions,
                  causal=True, window_size=(-1, 0), backend=fa_module.SDPA)

    strict_k, strict_v = initial_k.clone(), initial_v.clone()
    strict_output = flash_attn.flash_attn_with_kvcache(q, strict_k, strict_v, **kwargs)

    fast_k, fast_v = initial_k.clone(), initial_v.clone()
    original_item = torch.Tensor.item
    scalar_reads = []

    def record_item(tensor, *args, **kwargs):
        scalar_reads.append(1)
        return original_item(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", record_item)
        fast_output = flash_attn.flash_attn_with_kvcache(
            q, fast_k, fast_v, **kwargs, _validated_pos=2,
        )

    assert not scalar_reads
    torch.testing.assert_close(fast_output, strict_output)
    torch.testing.assert_close(fast_k, strict_k)
    torch.testing.assert_close(fast_v, strict_v)


@pytest.mark.parametrize(("position", "window", "error"), [
    (4, (-1, 0), ValueError),
    (2, (1, 0), RuntimeError),
])
def test_validated_cache_position_still_checks_capacity_and_backend(position, window, error):
    q = torch.randn(1, 2, 1, 4)
    k_cache = torch.randn(1, 4, 1, 4)
    v_cache = torch.randn_like(k_cache)
    positions = torch.tensor([position], dtype=torch.int32)
    before = k_cache.clone(), v_cache.clone(), positions.clone()

    with pytest.raises(error):
        flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=q, v=q, cache_seqlens=positions,
            causal=True, window_size=window,
            backend=fa_module.TORCH_FA2 if error is RuntimeError else fa_module.SDPA,
            _validated_pos=position,
        )
    for actual, original in zip((k_cache, v_cache, positions), before, strict=True):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)


@pytest.mark.parametrize("invalid", (
    "missing_v", "wrong_v_length", "wrong_q_length", "divergent_positions",
    "position_shape", "position_dtype", "noncausal", "right_window",
    "empty_read", "multitoken_read",
))
def test_cached_attention_prevalidates_inputs_without_mutation(invalid):
    """Predictable input errors should leave both KV tensors and positions intact."""
    backend = fa_module.SDPA
    q = torch.randn(2, 1, 2, 4)
    k = torch.randn(2, 1, 1, 4)
    v = torch.randn_like(k)
    k_cache = torch.randn(2, 4, 1, 4)
    v_cache = torch.randn_like(k_cache)
    positions = torch.tensor([2, 2], dtype=torch.int32)
    kwargs = dict(k=k, v=v, cache_seqlens=positions, causal=True,
                  window_size=(-1, 0), backend=backend)
    if invalid == "missing_v":
        kwargs["v"] = None
    elif invalid == "wrong_v_length":
        kwargs["v"] = torch.randn(2, 2, 1, 4)
    elif invalid == "wrong_q_length":
        q = torch.randn(2, 2, 2, 4)
    elif invalid == "divergent_positions":
        positions[1] = 1
    elif invalid == "position_shape":
        positions = positions[:, None]
        kwargs["cache_seqlens"] = positions
    elif invalid == "position_dtype":
        positions = positions.to(torch.int64)
        kwargs["cache_seqlens"] = positions
    elif invalid == "noncausal":
        kwargs["causal"] = False
    elif invalid == "right_window":
        kwargs["window_size"] = (-1, 1)
    elif invalid == "empty_read":
        kwargs["k"] = kwargs["v"] = None
        positions.zero_()
    elif invalid == "multitoken_read":
        kwargs["k"] = kwargs["v"] = None
        q = torch.randn(2, 2, 2, 4)

    before = k_cache.clone(), v_cache.clone(), positions.clone()
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, **kwargs)
    for actual, original in zip((k_cache, v_cache, positions), before, strict=True):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)


def test_cached_attention_read_only_uses_valid_prefix_and_left_window():
    """Read-only Q is aligned with the last valid KV position."""
    backend = fa_module.SDPA
    q = torch.zeros(1, 1, 1, 4)
    k_cache = torch.zeros(1, 5, 1, 4)
    v_cache = torch.zeros_like(k_cache)
    v_cache[0, :3, 0, :] = torch.tensor([2.0, 4.0, 12.0])[:, None]
    positions = torch.tensor([3], dtype=torch.int32)
    before = k_cache.clone(), v_cache.clone(), positions.clone()

    for window, expected in ((-1, 6.0), (1, 8.0), (0, 12.0)):
        output = flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, cache_seqlens=positions, causal=True,
            window_size=(window, 0), backend=backend,
        )
        torch.testing.assert_close(output, torch.full_like(output, expected))
    for actual, original in zip((k_cache, v_cache, positions), before, strict=True):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)


def test_torch_fa2_late_window_rejection_does_not_write_cache():
    """Reject an unsupported multi-token window before the PyTorch FA2 path writes KV."""
    q = torch.randn(1, 2, 1, 4)
    k_cache = torch.randn(1, 5, 1, 4)
    v_cache = torch.randn_like(k_cache)
    positions = torch.tensor([2], dtype=torch.int32)
    before = k_cache.clone(), v_cache.clone(), positions.clone()
    with pytest.raises((ValueError, RuntimeError)):
        flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=q, v=q, cache_seqlens=positions,
            causal=True, window_size=(1, 0), backend=fa_module.TORCH_FA2,
        )
    for actual, original in zip((k_cache, v_cache, positions), before, strict=True):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)


def test_torch_fa2_training():
    backend = require_cuda_backend("fa2-torch", torch.bfloat16, 64)
    sdpa = resolve_attention_backend("cuda", torch.bfloat16, 64, requested="sdpa")
    inputs = [torch.randn(2, 32, 4, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    directional_gradient = torch.randn_like(inputs[0])

    def run(selected):
        qkv = [tensor.clone().requires_grad_() for tensor in inputs]
        output = flash_attn.flash_attn_func(*qkv, causal=True, backend=selected)
        return output, torch.autograd.grad(output, qkv, directional_gradient)

    output, gradients = run(backend)
    with sdpa_kernel(SDPBackend.MATH):
        expected, expected_gradients = run(sdpa)
    assert_close(output, expected, "torch FA2 training output")
    for gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
        assert_close(gradient, expected_gradient, "torch FA2 training gradient", atol=0.05, rtol=0.05)


def test_torch_fa2_cached_decode():
    backend = require_cuda_backend("fa2-torch", torch.bfloat16, 64)
    sdpa = resolve_attention_backend("cuda", torch.bfloat16, 64, requested="sdpa")
    q, k, v = [torch.randn(2, 11, 4, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    with sdpa_kernel(SDPBackend.MATH):
        expected = flash_attn.flash_attn_func(q, k, v, causal=True, backend=sdpa)

    k_cache, v_cache = torch.empty_like(k), torch.empty_like(v)
    for start, end in ((0, 7), (7, 10), (10, 11)):
        positions = torch.full((q.size(0),), start, device=q.device, dtype=torch.int32)
        output = flash_attn.flash_attn_with_kvcache(
            q[:, start:end], k_cache, v_cache, k=k[:, start:end], v=v[:, start:end],
            cache_seqlens=positions, causal=True, window_size=(-1, 0), backend=backend,
        )
        assert_close(output, expected[:, start:end], "torch FA2 cached decode")
    torch.testing.assert_close(k_cache, k)
    torch.testing.assert_close(v_cache, v)


# =============================================================================
# Backend selection tests that run without CUDA hardware
# =============================================================================
@pytest.fixture
def mock_flash_loaders(monkeypatch):
    def unused_kernel(*args, **kwargs):
        pytest.fail("Selecting a backend should not run its kernel")

    implementations = {
        name: SimpleNamespace(flash_attn_func=unused_kernel, flash_attn_with_kvcache=unused_kernel)
        for name in ("fa2", "fa3")
    }
    calls = []

    def load(name):
        calls.append(name)
        return implementations.get(name)

    monkeypatch.delenv(BACKEND_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    monkeypatch.setattr(fa_module, "_load_flash_attention_2", lambda: load("fa2"))
    monkeypatch.setattr(fa_module, "_load_flash_attention_3", lambda device: load("fa3"))
    return implementations, calls


@pytest.mark.parametrize(
    ("missing", "expected", "expected_calls"),
    [
        ((), "fa3", ["fa3"]),
        (("fa3",), "fa2", ["fa3", "fa2"]),
        (("fa3", "fa2"), "sdpa", ["fa3", "fa2"]),
    ],
)
def test_auto_selection_order(mock_flash_loaders, missing, expected, expected_calls):
    implementations, calls = mock_flash_loaders
    for name in missing:
        implementations.pop(name)

    selected = resolve_attention_backend("cuda:0", torch.bfloat16, 128)

    assert selected.name == expected
    assert selected.implementation is implementations.get(expected)
    assert calls == expected_calls


def test_cli_overrides_environment(monkeypatch, mock_flash_loaders):
    _, calls = mock_flash_loaders
    monkeypatch.setenv(BACKEND_ENV, "fa3")
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention")
    add_attention_backend_argument(parser)

    assert parser.parse_args([]).attention_backend is None
    args = parser.parse_args(["--attention=gqa-2", "--attention-backend=fa2"])
    assert args.attention == "gqa-2"
    assert resolve_attention_backend("cuda:0", torch.bfloat16, 128, args.attention_backend).name == "fa2"
    assert calls == ["fa2"]


def test_environment_backend(monkeypatch, mock_flash_loaders):
    _, calls = mock_flash_loaders
    monkeypatch.setenv(BACKEND_ENV, "fa2")
    assert resolve_attention_backend("cuda:0", torch.float16, 128).name == "fa2"
    assert calls == ["fa2"]


@pytest.mark.parametrize("name", ["fa2", "fa3"])
def test_explicit_unavailable_backend_raises(mock_flash_loaders, name):
    implementations, calls = mock_flash_loaders
    implementations.pop(name)
    with pytest.raises(RuntimeError, match=f"(?i){name}"):
        resolve_attention_backend("cuda:0", torch.bfloat16, 128, requested=name)
    assert calls == [name]


def test_unsupported_dtype_rejects_explicit_fa2(mock_flash_loaders):
    _, calls = mock_flash_loaders
    with pytest.raises(RuntimeError, match="(?i)fa2"):
        resolve_attention_backend("cuda:0", torch.float32, 128, requested="fa2")
    assert calls == []


def test_sdpa_and_cpu_paths_skip_flash_loaders(mock_flash_loaders):
    _, calls = mock_flash_loaders
    assert resolve_attention_backend("cuda:0", torch.bfloat16, 128, requested="sdpa").name == "sdpa"
    assert resolve_attention_backend("cpu", torch.float32, 128).name == "sdpa"
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        resolve_attention_backend("cpu", torch.bfloat16, 128, requested="fa2")
    assert calls == []


def test_invalid_environment_backend_raises(monkeypatch, mock_flash_loaders):
    _, calls = mock_flash_loaders
    monkeypatch.setenv(BACKEND_ENV, "unknown")
    with pytest.raises(ValueError, match="unknown"):
        resolve_attention_backend("cpu", torch.float32, 128)
    assert calls == []


if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name()}")
        major, minor = torch.cuda.get_device_capability()
        print(f"Compute capability: {major}.{minor}")
    print()

    pytest.main([__file__, "-v", "-s"])
