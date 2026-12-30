"""Explicit third-party attention selection and PyTorch SDPA defaults."""

from types import SimpleNamespace

import pytest
import torch

import nanochat.flash_attention as attention


@pytest.fixture
def mock_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    return torch.device("cuda:0")


@pytest.mark.parametrize("requested", [None, "auto", "sdpa-auto"])
def test_default_uses_pytorch_dispatch_without_loading_extensions(mock_gpu, monkeypatch, requested):
    monkeypatch.delenv(attention.BACKEND_ENV, raising=False)
    monkeypatch.setattr(attention, "_load_flash_attention_2", lambda: pytest.fail("FA2 loaded"))
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: pytest.fail("FA3 loaded"))
    report = {}
    selected = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, requested, report=report)
    assert selected == attention.SDPA_AUTO
    assert report["resolved_backend"] == "sdpa-auto"
    assert report["fallback_count"] == 0


def test_explicit_math_reference_remains_available(mock_gpu):
    report = {}
    assert attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "sdpa", report=report) == attention.SDPA
    assert report["resolved_backend"] == "sdpa"


def test_third_party_fa2_loads_only_when_requested(mock_gpu, monkeypatch):
    implementation = SimpleNamespace(flash_attn_func=lambda *args, **kwargs: None,
                                     flash_attn_with_kvcache=lambda *args, **kwargs: None)
    monkeypatch.setattr(attention, "_load_flash_attention_2", lambda: implementation)
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: pytest.fail("FA3 loaded"))
    selected = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "fa2")
    assert selected.name == "fa2" and selected.implementation is implementation


def test_third_party_failure_is_not_retried_with_another_backend(mock_gpu, monkeypatch):
    def missing():
        raise ModuleNotFoundError("No module named 'flash_attn'", name="flash_attn")

    monkeypatch.setattr(attention, "_load_flash_attention_2", missing)
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: pytest.fail("FA3 loaded"))
    report = {}
    with pytest.raises(RuntimeError, match="flash_attn"):
        attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "fa2", report=report)
    assert report["fallback_count"] == 0 and report["resolved_backend"] is None


def test_fa3_rejects_blackwell_before_loading(mock_gpu, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: pytest.fail("FA3 loaded"))
    with pytest.raises(RuntimeError, match="Ampere/Ada or Hopper"):
        attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "fa3")


def test_fa3_ampere_is_explicit_only(mock_gpu, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
    implementation = SimpleNamespace(flash_attn_func=lambda *args, **kwargs: None,
                                     flash_attn_with_kvcache=lambda *args, **kwargs: None)
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: implementation)
    selected = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "fa3")
    assert selected.name == "fa3"


def test_explicit_fa3_does_not_silently_replace_packed_attention(mock_gpu, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    implementation = SimpleNamespace(flash_attn_func=lambda *args, **kwargs: None,
                                     flash_attn_with_kvcache=lambda *args, **kwargs: None)
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: implementation)
    backend = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "fa3")
    q, k, v = (torch.randn(1, 4, heads, 8) for heads in (4, 2, 2))
    docs = torch.tensor([[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="fa3.*packed"):
        attention.flash_attn_func(q, k, v, causal=True, document_ids=docs, backend=backend)


def test_implicit_packed_attention_respects_explicit_backend_environment(monkeypatch):
    monkeypatch.setenv(attention.BACKEND_ENV, "fa2-torch")
    q, k, v = (torch.randn(1, 4, heads, 8) for heads in (4, 2, 2))
    docs = torch.tensor([[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="fa2-torch.*packed"):
        attention.flash_attn_func(q, k, v, causal=True, document_ids=docs)


def test_packed_auto_preserves_document_boundaries_without_extension_loading(mock_gpu, monkeypatch):
    monkeypatch.setattr(attention, "_load_flash_attention_2", lambda: pytest.fail("FA2 loaded"))
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: pytest.fail("FA3 loaded"))
    backend = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "auto", packed=True)
    q, k, v = (torch.randn(1, 4, heads, 8, requires_grad=True) for heads in (4, 2, 2))
    docs = torch.tensor([[0, 0, 1, 1]])
    value = attention.flash_attn_func(q, k, v, causal=True, document_ids=docs, backend=backend)
    grads = torch.autograd.grad(value[:, 2:].square().sum(), (q, k, v))
    assert all(torch.count_nonzero(grad[:, :2]) == 0 for grad in grads)


def test_sdpa_auto_skips_math_reference_wrapper(monkeypatch):
    monkeypatch.setattr(attention, "_training_sdpa", lambda *args, **kwargs: pytest.fail("Math wrapper used"))
    q, k, v = (torch.randn(1, 4, heads, 8, requires_grad=True) for heads in (4, 2, 2))
    value = attention.flash_attn_func(q, k, v, causal=True, backend=attention.SDPA_AUTO)
    assert value.shape == q.shape


@pytest.mark.parametrize("name,expected", [
    ("sdpa-math", attention.SDPBackend.MATH),
    ("sdpa-flash", attention.SDPBackend.FLASH_ATTENTION),
    ("sdpa-efficient", attention.SDPBackend.EFFICIENT_ATTENTION),
    ("sdpa-fa2", attention.SDPBackend.FLASH_ATTENTION),
])
def test_explicit_sdpa_pins_requested_kernel(monkeypatch, name, expected):
    selected = []

    class KernelContext:
        def __init__(self, kernel):
            selected.append(kernel)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(attention, "sdpa_kernel", KernelContext)
    q, k, v = (torch.randn(1, 4, heads, 8) for heads in (4, 2, 2))
    backend = getattr(attention, name.upper().replace("-", "_"))
    value = attention.flash_attn_func(q, k, v, causal=True, backend=backend)
    assert value.shape == q.shape
    assert selected == [expected]


def test_fa4_requires_hopper_or_blackwell_before_loading(mock_gpu, monkeypatch):
    monkeypatch.setattr(attention, "_load_flash_attention_4", lambda: pytest.fail("FA4 loaded"))
    with pytest.raises(RuntimeError, match="Hopper or Blackwell"):
        attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "fa4")
