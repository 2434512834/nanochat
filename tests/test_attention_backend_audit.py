"""Explicit attention requests and automatically selected candidate diagnostics."""

from types import SimpleNamespace

import pytest
import torch

import nanochat.flash_attention as attention


def _missing(name):
    return ModuleNotFoundError(f"No module named '{name}'", name=name)


@pytest.fixture
def mock_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    return torch.device("cuda:0")


def test_auto_incompatible_dtype_records_static_sdpa_fallback(mock_gpu, monkeypatch):
    def unexpected():
        pytest.fail("Known-incompatible dtype should be rejected before importing FA2")

    monkeypatch.setattr(attention, "_load_flash_attention_2", unexpected)
    report = {}
    resolved = attention.resolve_attention_backend(mock_gpu, torch.float32, 64, "auto", report=report)
    assert resolved.name == "sdpa"
    assert report["resolution_requested"] == "auto"
    assert report["resolved_backend"] == "sdpa"
    assert report["fallback_count"] == 1
    assert report["fallbacks"][0]["candidate"] == "fa2"
    assert "dtype" in report["fallbacks"][0]["reason"]


def test_auto_missing_fa3_package_uses_available_fa2(mock_gpu, monkeypatch):
    monkeypatch.setattr(attention, "_fa3_local_only", lambda: False)

    def missing(_device):
        raise _missing("kernels")

    implementation = SimpleNamespace(flash_attn_func=lambda *args, **kwargs: None,
                                     flash_attn_with_kvcache=lambda *args, **kwargs: None)
    monkeypatch.setattr(attention, "_load_flash_attention_3", missing)
    monkeypatch.setattr(attention, "_load_flash_attention_2", lambda: implementation)
    report = {}
    assert attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "auto", report=report).name == "fa2"
    assert report["resolved_backend"] == "fa2" and report["fallback_count"] == 1
    assert report["fallbacks"][0]["candidate"] == "fa3"
    assert "kernels" in report["fallbacks"][0]["reason"]


def test_auto_missing_extensions_falls_back_but_explicit_request_fails(mock_gpu, monkeypatch):
    monkeypatch.setattr(attention, "_fa3_local_only", lambda: False)

    def missing_fa3(_device):
        raise _missing("kernels")

    def missing_fa2():
        raise _missing("flash_attn")

    monkeypatch.setattr(attention, "_load_flash_attention_3", missing_fa3)
    monkeypatch.setattr(attention, "_load_flash_attention_2", missing_fa2)
    report = {}
    assert attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "auto", report=report).name == "sdpa"
    assert report["fallback_count"] == 2
    assert [row["candidate"] for row in report["fallbacks"]] == ["fa3", "fa2"]
    report = {}
    monkeypatch.delenv(attention.BACKEND_ENV, raising=False)
    assert attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, report=report).name == "sdpa"
    assert report["fallback_count"] == 2
    for requested, dependency in (("fa2", "flash_attn"), ("fa3", "kernels")):
        with pytest.raises(RuntimeError, match=dependency):
            attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, requested, report=report)
        assert report["resolution_requested"] == requested
        assert report["fallback_count"] == 0 and report["resolved_backend"] is None


@pytest.mark.parametrize("requested", [None, "auto"])
def test_packed_training_falls_back_without_loading_unsegmented_fa3(mock_gpu, monkeypatch, requested):
    monkeypatch.delenv(attention.BACKEND_ENV, raising=False)
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: pytest.fail("unexpected FA3"))

    def missing_fa2():
        raise _missing("flash_attn")

    monkeypatch.setattr(attention, "_load_flash_attention_2", missing_fa2)
    report = {}
    resolved = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, requested, report=report, packed=True)
    assert resolved.name == "sdpa"
    assert report["fallback_count"] == 1 and report["fallbacks"][0]["candidate"] == "fa2"


def test_explicit_fa3_does_not_silently_replace_packed_attention(mock_gpu, monkeypatch):
    def unused(*args, **kwargs):
        pytest.fail("Unsupported packed mode must fail before running a kernel")

    implementation = SimpleNamespace(flash_attn_func=unused, flash_attn_with_kvcache=unused)
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: implementation)
    backend = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "fa3")
    q, k, v = (torch.randn(1, 4, heads, 8) for heads in (4, 2, 2))
    docs = torch.tensor([[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="fa3.*packed"):
        attention.flash_attn_func(q, k, v, causal=True, document_ids=docs, backend=backend)


def test_implicit_packed_attention_does_not_ignore_explicit_backend_environment(monkeypatch):
    monkeypatch.setenv(attention.BACKEND_ENV, "fa2-torch")
    q, k, v = (torch.randn(1, 4, heads, 8) for heads in (4, 2, 2))
    docs = torch.tensor([[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="fa2-torch.*packed"):
        attention.flash_attn_func(q, k, v, causal=True, document_ids=docs)


def test_packed_auto_fallback_is_logged_per_execution(mock_gpu, monkeypatch, caplog):
    def unused(*args, **kwargs):
        pytest.fail("The unsegmented FA3 kernel cannot cover this mask")

    implementation = SimpleNamespace(flash_attn_func=unused, flash_attn_with_kvcache=unused)
    monkeypatch.setattr(attention, "_load_flash_attention_3", lambda _: implementation)
    backend = attention.resolve_attention_backend(mock_gpu, torch.bfloat16, 64, "auto")
    q, k, v = (torch.randn(1, 4, heads, 8, requires_grad=True) for heads in (4, 2, 2))
    docs = torch.tensor([[0, 0, 1, 1]])
    for _ in range(2):
        value = attention.flash_attn_func(q, k, v, causal=True, document_ids=docs, backend=backend)
        grads = torch.autograd.grad(value[:, 2:].square().sum(), (q, k, v))
        assert all(torch.count_nonzero(grad[:, :2]) == 0 for grad in grads)
    assert sum("fallback from fa3: packed document" in record.message for record in caplog.records) == 2
