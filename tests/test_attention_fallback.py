"""Compare the available Flash Attention backends with SDPA and test selection."""

import argparse
import json
import os
from types import SimpleNamespace

import torch
import pytest
from torch.nn.attention import SDPBackend, sdpa_kernel
import nanochat.flash_attention as fa_module
from nanochat.attention_report import configure_training_attention
from nanochat.flash_attention import (
    BACKEND_ENV,
    add_attention_backend_argument,
    flash_attn,
    resolve_attention_backend,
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


@pytest.mark.parametrize("packed", [False, True])
def test_cpu_bf16_sdpa_rounds_after_attention(packed):
    generator = torch.Generator().manual_seed(21)
    inputs = [torch.randn(2, 29, 4, 8, generator=generator).bfloat16().requires_grad_() for _ in range(3)]
    reference = [x.detach().float().requires_grad_() for x in inputs]
    docs = (torch.arange(29) >= 5).long().expand(2, -1) if packed else None
    kwargs = dict(causal=True, document_ids=docs, backend=fa_module.SDPA)
    actual = flash_attn.flash_attn_func(*inputs, **kwargs)
    expected = flash_attn.flash_attn_func(*reference, **kwargs)
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
    actual.float().sum().backward()
    expected.sum().backward()
    for x, ref in zip(inputs, reference):
        torch.testing.assert_close(x.grad, ref.grad.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("left", [-1, 0, 4])
def test_blocked_document_attention_matches_dense(monkeypatch, left):
    ids = torch.tensor([[1, 1, 1, 2, 2, 1, 1, 1, 1, 1], [0] * 10])
    inputs = [torch.randn(2, 10, heads, 8, requires_grad=True) for heads in (4, 2, 2)]
    kwargs = dict(causal=True, window_size=(left, 0), document_ids=ids)
    expected = flash_attn.flash_attn_func(*inputs, **kwargs)
    grad = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, inputs, grad)
    monkeypatch.setattr(fa_module, "DOCUMENT_QUERY_BLOCK", 3)
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        actual = flash_attn.flash_attn_func(*inputs, **kwargs)
    assert not any(shape[-2:] == (10, 10) for shape in saved)
    torch.testing.assert_close(actual, expected)
    for result, target in zip(torch.autograd.grad(actual, inputs, grad), reference):
        torch.testing.assert_close(result, target)
    with torch.no_grad():
        torch.testing.assert_close(flash_attn.flash_attn_func(*inputs, **kwargs), expected)


@pytest.mark.parametrize("name", ["fa2", "fa3"])
def test_training_preflight_cuda(name):
    backend = require_cuda_backend(name, torch.bfloat16, 64)
    fa_module.preflight_attention_backend(
        backend, "cuda", torch.bfloat16, 64, 4, 2, [(8, 0), (-1, 0)],
        batch_size=2, sequence_len=64,
    )


def test_preflight_populates_empty_report_without_changing_rng():
    report = {}
    rng = torch.get_rng_state()
    fa_module.preflight_attention_backend(
        fa_module.SDPA, "cpu", torch.float32, 8, 4, 2, [(2, 0), (-1, 0), (2, 0)],
        batch_size=2, sequence_len=12, report=report,
    )
    assert "current_window" not in report
    assert report["checks"] == [
        dict(window=[left, 0], forward=True, backward=True, kv_prefill=8, kv_decode=1, cache_batch=1)
        for left in (2, -1)
    ]
    assert torch.equal(torch.get_rng_state(), rng)


def test_preflight_stops_on_backward_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch.autograd, "grad", fail)
    rng = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="反向计算显存不足.*CUDA out of memory"):
        fa_module.preflight_attention_backend(
            fa_module.SDPA, "cpu", torch.float32, 8, 4, 2, [(2, 0)], batch_size=2, sequence_len=12,
        )
    assert torch.equal(torch.get_rng_state(), rng)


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


@pytest.mark.parametrize("dtype, expected", [(torch.bfloat16, "fa3"), (torch.float16, "fa2")])
def test_auto_selects_once_and_never_retries(mock_flash_loaders, dtype, expected):
    implementations, calls = mock_flash_loaders
    selected = resolve_attention_backend("cuda:0", dtype, 128)
    assert selected.implementation is implementations.pop(expected)
    assert calls == [expected]
    calls.clear()
    with pytest.raises(RuntimeError, match=f"{expected}.*找不到兼容"):
        resolve_attention_backend("cuda:0", dtype, 128)
    assert calls == [expected]


def test_auto_import_failure_is_archived_without_retry(tmp_path, mock_flash_loaders, monkeypatch):
    from nanochat.gpt import GPT, GPTConfig

    _, calls = mock_flash_loaders
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")

    def missing(device):
        calls.append("fa3")
        raise ImportError("missing extension")

    monkeypatch.setattr(fa_module, "_load_flash_attention_3", missing)
    model = SimpleNamespace(
        config=GPTConfig(n_embd=128, n_head=2, n_kv_head=1, sequence_len=16),
        cos=torch.zeros(1, dtype=torch.bfloat16), window_sizes=[(8, 0)],
    )
    model.configure_attention_backend = GPT.configure_attention_backend.__get__(model)
    with pytest.raises(RuntimeError, match="加载内核失败.*missing extension"):
        configure_training_attention(model, torch.device("cuda"), "auto", 2, False, tmp_path, 1)
    assert calls == ["fa3"]
    path, = (tmp_path / "attention_preflight").glob("rank1-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["candidate"] == "fa3"
    assert report["selected"] is None and "missing extension" in report["error"]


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


@pytest.mark.parametrize("dtype,head_dim,reason", [
    (torch.float16, 128, "unsupported dtype"),
    (torch.bfloat16, 130, "divisible by 8"),
])
def test_fa3_rejects_unsupported_inputs_before_loading(mock_flash_loaders, dtype, head_dim, reason):
    _, calls = mock_flash_loaders
    with pytest.raises(RuntimeError, match=reason):
        resolve_attention_backend("cuda:0", dtype, head_dim, requested="fa3")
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


@pytest.mark.parametrize("error, reason", [
    (torch.cuda.OutOfMemoryError("CUDA out of memory"), "显存不足"),
    (RuntimeError("CUDA error: illegal memory access"), "非法内存访问"),
    (RuntimeError("CUDA error: device-side assert triggered"), "设备端断言失败"),
    (AssertionError("CUDA unavailable"), "无法读取 GPU 计算能力"),
])
def test_auto_capability_failure_stops_selection(mock_flash_loaders, monkeypatch, error, reason):
    _, calls = mock_flash_loaders

    def fail(device):
        raise error

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail)
    with pytest.raises(RuntimeError, match=reason) as exc:
        resolve_attention_backend("cuda:0", torch.bfloat16, 64, "auto")
    assert exc.value.__cause__ is error
    assert "cuda:0" in str(exc.value)
    assert str(error) in str(exc.value)
    assert calls == []


def test_auto_does_not_retry_after_cuda_fault(mock_flash_loaders, monkeypatch):
    _, calls = mock_flash_loaders

    def fail(device):
        try:
            raise RuntimeError("CUDA error: illegal memory access")
        except RuntimeError as error:
            raise FileNotFoundError("kernel unavailable") from error

    monkeypatch.setattr(fa_module, "_load_flash_attention_3", fail)
    with pytest.raises(RuntimeError, match="fa3"):
        resolve_attention_backend("cuda:0", torch.bfloat16, 64, "auto")
    assert calls == []
