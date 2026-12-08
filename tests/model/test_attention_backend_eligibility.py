import pytest
import torch

from nanochat.model import flash_attention


@pytest.fixture
def fa2_module_available(monkeypatch):
    monkeypatch.setattr(flash_attention, "HAS_FA2", True)
    monkeypatch.setattr(flash_attention, "HAS_FA3", False)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fa2_checks_the_requested_cuda_device(monkeypatch, fa2_module_available, dtype):
    def capability(device):
        return [(7, 5), (8, 9)][device.index]

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    args = {"dtype": dtype, "head_dim": 64}
    assert flash_attention.can_use_fa2_for(device="cuda:1", **args)
    assert not flash_attention.can_use_fa2_for(device="cuda:0", **args)
    backend, reason = flash_attention.explain_attention_backend(device="cuda:0", **args)
    assert backend == "torch_sdpa"
    assert "sm75" in reason


def test_fa2_capability_probe_failure_reports_sdpa(monkeypatch, fa2_module_available):
    def unavailable(_device):
        raise RuntimeError("CUDA device properties are unavailable")

    monkeypatch.setattr(torch.cuda, "get_device_capability", unavailable)
    backend, reason = flash_attention.explain_attention_backend(
        device="cuda:1", dtype=torch.float16, head_dim=64,
    )
    assert backend == "torch_sdpa"
    assert "capability" in reason


def test_global_token_mask_reports_effective_sdpa_on_eligible_fa2(
    monkeypatch, fa2_module_available,
):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 9))
    args = {"device": "cuda:0", "dtype": torch.bfloat16, "head_dim": 64}
    assert flash_attention.resolve_attention_backend(**args) == "flash_attention_2"
    assert flash_attention.resolve_attention_backend(**args, global_tokens=3) == "torch_sdpa"
    with flash_attention.attention_backend("fa2"), pytest.raises(RuntimeError, match="global-token"):
        flash_attention.resolve_attention_backend(**args, global_tokens=3)


@pytest.mark.gpu
def test_ineligible_fa2_automatic_fallback_and_forced_error(monkeypatch, fa2_module_available):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    q = torch.randn(1, 4, 2, 32, device="cuda", dtype=torch.float16)
    kv = q[:, :, :1]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (7, 5))

    with flash_attention.attention_backend("sdpa"):
        expected = flash_attention.flash_attn_func(q, kv, kv, causal=True)
    with flash_attention.trace_attention_dispatch() as routes:
        actual = flash_attention.flash_attn_func(q, kv, kv, causal=True)
    assert routes == {"full_sdpa"}
    torch.testing.assert_close(actual, expected)
    with flash_attention.attention_backend("fa2"), pytest.raises(RuntimeError, match="sm75"):
        flash_attention.flash_attn_func(q, kv, kv, causal=True)
