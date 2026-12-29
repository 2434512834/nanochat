"""Qwen4 reference-only BF16 GDN gated-norm cast order."""

import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.gdn import GatedDeltaNet
from nanochat.gpt import GPT
from nanochat.model_config import GPTConfig


class FixedGate(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", values)

    def forward(self, _x):
        return self.values


def test_reference_gdn_norm_uses_official_bf16_cast_order_only_when_enabled():
    config = GPTConfig(n_embd=32, n_head=4, n_layer=4, text_profile="qwen4", attention_layout="grouped-qsa",
                       qsa_reference_graph=True)
    layer = GatedDeltaNet(config, 0).to(torch.bfloat16)
    layer.c_proj = torch.nn.Identity()
    x = torch.arange(4 * 32, dtype=torch.float32).reshape(1, 4, 32).sin().to(torch.bfloat16)
    raw = torch.arange(4 * 8 * 8, dtype=torch.float32).reshape(1, 4, 8, 8).mul(0.173).sin()
    normalized = F.rms_norm(raw, (8,), eps=1e-6)
    gate = torch.arange(4 * 64, dtype=torch.float32).reshape(1, 4, 64).mul(0.147).cos().to(torch.bfloat16)
    layer.gate = FixedGate(gate)
    with torch.no_grad():
        layer.output_scale.copy_(torch.tensor([[1.015625, 0.96875, 1.0625, 0.9375,
                                                1.0, 1.03125, 0.984375, 1.125]],
                                              dtype=torch.bfloat16))
    gate_by_head = gate.reshape_as(normalized)
    expected = ((normalized.to(x.dtype) * layer.output_scale) *
                gate_by_head.float().sigmoid()).to(x.dtype).flatten(-2)
    assert layer.reference_gated_norm
    assert torch.equal(layer._output(normalized, x), expected)
    layer.reference_gated_norm = False
    assert not torch.equal(layer._output(normalized, x), expected)


def test_reference_gate_preserves_batch_token_and_head_order_and_gradients():
    torch.manual_seed(73)
    config = GPTConfig(n_embd=24, n_head=3, n_layer=4, text_profile="qwen4", attention_layout="grouped-qsa",
                       qsa_reference_graph=True)
    layer = GatedDeltaNet(config, 0)
    x = torch.randn(2, 5, 24, requires_grad=True)
    values = torch.randn(2, 5, 6, 8, requires_grad=True)
    actual = layer._output(values, x)
    by_head = F.linear(x, layer.gate.weight).reshape(2, 5, 6, 8)
    gated = values * layer.output_scale * by_head.sigmoid()
    expected = F.linear(gated.reshape(2, 5, 48), layer.c_proj.weight)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    inputs = (values, x, layer.output_scale, layer.gate.weight, layer.c_proj.weight)
    upstream = torch.randn_like(actual)
    got = torch.autograd.grad(actual, inputs, upstream)
    want = torch.autograd.grad(expected, inputs, upstream)
    for result, reference in zip(got, want):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


def test_default_training_mode_keeps_original_gdn_path():
    config = GPTConfig(n_embd=32, n_head=4, n_layer=4, text_profile="qwen4", attention_layout="grouped-qsa")
    assert not GatedDeltaNet(config, 0).reference_gated_norm


@pytest.mark.parametrize("profile", ["native", "qwen4"])
@pytest.mark.parametrize("layout", ["standard", "grouped-qsa"])
def test_gdn_initialization_follows_constructed_layout(profile, layout):
    config = GPTConfig(n_layer=4, n_embd=32, n_head=4, n_kv_head=2, vocab_size=64, sequence_len=16,
                       compute_dtype="float32", text_profile=profile, attention_layout=layout, qsa_budget=8)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    layer = model.transformer.h[0].attn
    assert isinstance(layer, GatedDeltaNet)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.fill_(torch.nan)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        model.init_weights()

    assert all(parameter.isfinite().all() for parameter in layer.parameters())
    assert layer.taps.count_nonzero() > 0
    assert bool(layer.c_proj.weight.count_nonzero()) == (profile == "qwen4")
    grouped = layout == "grouped-qsa"
    assert layer.grouped_values == grouped
    scale_parameters = {"decay_log_scale", "decay_bias", "output_scale"}
    assert scale_parameters.intersection(dict(layer.named_parameters())) == (scale_parameters if grouped else set())
    if grouped:
        decay = layer.decay_log_scale.exp()
        assert ((decay >= .01) & (decay <= 16)).all()
        torch.testing.assert_close(layer.decay_bias, torch.ones_like(layer.decay_bias), atol=0, rtol=0)
        torch.testing.assert_close(layer.output_scale, torch.ones_like(layer.output_scale), atol=0, rtol=0)
