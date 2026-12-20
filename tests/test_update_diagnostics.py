import pytest
import torch

from nanochat.update_diagnostics import capture_update_probe, probe_residual_gates, summarize_update_probe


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


def test_gate_probe_preserves_training_mode_and_reports_each_stream():
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.residual import StreamGate

    model = GPT(GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=32, sequence_len=8,
                          vocab_size=64, qsa_budget=4, text_profile="qwen4",
                          qwen_gated_streams=True, compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for module in model.modules():
        if isinstance(module, StreamGate):
            torch.nn.init.zeros_(module.up.weight)
            if module.inject is not None:
                torch.nn.init.zeros_(module.inject.weight)
    inputs = torch.tensor([[1, 2, 3]])
    report = probe_residual_gates(model, inputs)
    assert model.training
    assert report["stream_readout.read"] == {"mean": [.5] * 4, "saturation": [0.] * 4}
    assert report["transformer.h.0.attn_stream.write"] == report["stream_readout.read"]
