"""Check compatibility math and trust boundaries without installing a Torch build."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts.cloud_torch24_compat import probe_runtime
from scripts.cloud_torch24_compat.sitecustomize import _ForceEagerStance, _fp32_mm, _gqa, _pre_hook
from scripts.bench_bf16_gradient_reference import metrics


def test_grouped_attention_reduces_repeated_kv_gradients_against_independent_heads():
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(2, 4, 5, 8, dtype=torch.float64, generator=generator).requires_grad_()
    k = torch.randn(2, 2, 5, 8, dtype=torch.float64, generator=generator).requires_grad_()
    v = torch.randn(2, 2, 5, 8, dtype=torch.float64, generator=generator).requires_grad_()
    actual = _gqa(F.scaled_dot_product_attention, q, k, v, enable_gqa=True, is_causal=True)
    expected = torch.cat([F.scaled_dot_product_attention(q[:, head:head+1], k[:, head//2:head//2+1],
                                                        v[:, head//2:head//2+1], is_causal=True)
                          for head in range(q.shape[1])], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    for got, wanted in zip(torch.autograd.grad(actual.square().sum(), (q, k, v)),
                           torch.autograd.grad(expected.square().sum(), (q, k, v)), strict=True):
        torch.testing.assert_close(got, wanted, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="Invalid GQA head ratio"):
        _gqa(F.scaled_dot_product_attention, q, k, v[:, :1], enable_gqa=True)


def test_fp32_mm_passthrough_and_unsupported_output_request():
    a, b = torch.eye(3), torch.full((3, 2), 1.5)
    torch.testing.assert_close(_fp32_mm(torch.mm, a, b), a @ b)
    with pytest.raises(TypeError, match="CUDA FP16/BF16"):
        _fp32_mm(torch.mm, a.bfloat16(), b.bfloat16(), torch.float32)


def test_private_pre_hook_preserves_module_binding():
    model = torch.nn.Linear(3, 2, bias=False)
    seen = []

    def rewrite(module, state, prefix, *_):
        seen.append(module)
        state[prefix + "weight"] = torch.zeros_like(state[prefix + "weight"])

    with _pre_hook(model, rewrite):
        model.load_state_dict({"weight": torch.ones_like(model.weight)})
    assert seen == [model] and model.weight.count_nonzero() == 0


def test_force_eager_context_changes_and_restores_actual_setting():
    config = SimpleNamespace(disable=False)
    with _ForceEagerStance(config, "force_eager"):
        assert config.disable
        with _ForceEagerStance(config, "force_eager"):
            assert config.disable
        assert config.disable
    assert not config.disable
    with pytest.raises(ValueError, match="force_eager"):
        _ForceEagerStance(config, "default")


def test_native_probe_and_wrong_adapter_request(monkeypatch):
    monkeypatch.delenv("NANOCHAT_TORCH24_COMPAT", raising=False)
    if torch.__version__.startswith("2.4."):
        with pytest.raises(RuntimeError, match="requires NANOCHAT_TORCH24_COMPAT"):
            probe_runtime()
        return
    assert probe_runtime()["mode"] == "native"
    assert probe_runtime()["torch_version"] == torch.__version__
    monkeypatch.setenv("NANOCHAT_TORCH24_COMPAT", "1")
    with pytest.raises(RuntimeError, match="native PyTorch"):
        probe_runtime()


def test_gradient_metrics_report_nonfinite_and_undefined_zero_reference():
    row = metrics(torch.tensor([1.0, float("nan"), float("inf")]), torch.zeros(3))
    assert row["actual_nan"] == row["actual_inf"] == 1
    assert row["max_abs"] is None and row["relative_l2"] is None
    row = metrics(torch.ones(3), torch.zeros(3))
    assert row["max_abs"] == row["mean_abs"] == 1.0
    assert row["relative_l2"] is None and row["cosine"] is None
