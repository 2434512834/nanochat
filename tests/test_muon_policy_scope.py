"""An inference precision policy must not reduce FP32 Muon precision."""
import pytest
import torch

from nanochat import optim


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA TF32 policy")
def test_fp32_polar_restores_matmul_policy_when_kernel_raises(monkeypatch):
    original = torch.get_float32_matmul_precision()
    calls = []

    def observe(operand, steps):
        calls.append(torch.get_float32_matmul_precision())
        raise RuntimeError("probe")

    monkeypatch.setattr(optim, "_polar_batched", observe)
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="probe"):
            optim._polar_with_precision(torch.ones(2, 2, 2, device="cuda"), 5)
        assert calls == ["highest"]
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(original)
