import pytest
import torch

from nanochat.update_diagnostics import capture_update_probe, summarize_update_probe


def test_update_probe_reports_sampled_ratio_and_nonfinite_parameter():
    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    optimizer = torch.optim.SGD([{"params": [parameter], "kind": "test"}], lr=1.0)
    probe = capture_update_probe(optimizer)
    with torch.no_grad():
        parameter.add_(torch.tensor([0.0, 1.0]))
    result = summarize_update_probe(probe)
    assert result["all_finite"]
    assert result["groups"][0]["update_ratio"] == pytest.approx(0.2)
    with torch.no_grad():
        parameter[0] = float("nan")
    result = summarize_update_probe(probe)
    assert not result["all_finite"]
    assert result["groups"][0]["update_ratio"] is None


def test_noncontiguous_parameter_is_reread_after_update():
    parameter = torch.nn.Parameter(torch.arange(1.0, 13.0).reshape(3, 4).t())
    assert not parameter.is_contiguous()
    optimizer = torch.optim.SGD([{"params": [parameter], "kind": "test"}], lr=1.0)
    probe = capture_update_probe(optimizer, values_per_group=3)
    with torch.no_grad():
        parameter[0, 0] += 1.0
    result = summarize_update_probe(probe)
    assert result["all_finite"]
    assert result["groups"][0]["update_ratio"] > 0
