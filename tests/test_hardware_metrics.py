import pytest
import torch

from nanochat.hardware_metrics import (modeled_utilization_percent, nominal_peaks,
                                       training_memory_components)


def test_known_bf16_roof_has_provenance_and_unknown_or_fp32_is_unavailable():
    bf16 = nominal_peaks("NVIDIA A100-SXM4-80GB", torch.bfloat16)
    assert bf16["peak_flops_per_sec"] > 0
    assert bf16["peak_bandwidth_bytes_per_sec"] > 0
    assert "nominal" in bf16["compute_peak_source"]
    fp32 = nominal_peaks("NVIDIA A100-SXM4-80GB", torch.float32)
    assert fp32["peak_flops_per_sec"] is None
    assert fp32["peak_bandwidth_bytes_per_sec"] == bf16["peak_bandwidth_bytes_per_sec"]
    unknown = nominal_peaks("Unknown Test Accelerator", torch.bfloat16)
    assert unknown["peak_flops_per_sec"] is None
    assert unknown["peak_bandwidth_bytes_per_sec"] is None


@pytest.mark.parametrize("device,compute,bw", [
    ("L4", 121e12, 300e9),
    ("L40", 181.05e12, 864e9),
    ("L40S", 362e12, 864e9),
    ("RTX A4000", None, None),
    ("GeForce RTX 4090", 165.2e12, 1.01e12),
    ("GeForce RTX 4090 Laptop GPU", None, None),
    ("GeForce RTX 4090 D", None, None),
    ("GeForce RTX 5090 Laptop GPU", None, None),
    ("A100-SXM4-40GB", 312e12, 1555e9),
    ("A100 PCIe 40 GB", 312e12, 1555e9),
    ("A100-SXM4-80GB", 312e12, 2039e9),
    ("A100-PCIE-80GB", 312e12, 1935e9),
    ("A100", 312e12, None),
])
def test_gpu_variants(device, compute, bw):
    peaks = nominal_peaks("NVIDIA " + device, torch.bfloat16)
    assert peaks["peak_flops_per_sec"] == compute
    assert peaks["peak_bandwidth_bytes_per_sec"] == bw


def test_missing_peak_produces_unavailable_utilization():
    assert modeled_utilization_percent(10, 2, None) is None
    assert modeled_utilization_percent(10, 2, 20) == 25
    with pytest.raises(ValueError, match="positive"):
        modeled_utilization_percent(10, 0, 20)


def test_training_memory_components_count_live_parameter_gradient_and_state_storage():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    report = training_memory_components(model, optimizer, torch.device("cpu"))
    assert report["parameter_bytes"] == sum(p.numel() * p.element_size() for p in model.parameters())
    assert report["gradient_bytes"] == report["parameter_bytes"]
    assert report["optimizer_state_bytes"] > 0
    assert report["live_allocated_bytes"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_training_memory_components_resolves_the_current_cuda_device():
    device = torch.device("cuda", torch.cuda.current_device())
    model = torch.nn.Linear(4, 4, device=device)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 4, device=device)).sum().backward()
    optimizer.step()

    report = training_memory_components(model, optimizer, "cuda")
    assert report == training_memory_components(model, optimizer, device)
    assert report["parameter_bytes"] == sum(p.numel() * p.element_size() for p in model.parameters())
    assert report["gradient_bytes"] == report["parameter_bytes"]
    assert report["optimizer_state_bytes"] > 0
