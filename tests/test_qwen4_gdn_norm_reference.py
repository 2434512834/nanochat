"""Qwen4 reference-only BF16 GDN gated-norm cast order."""

import torch
import torch.nn.functional as F

from nanochat.attention.gdn import GatedDeltaNet
from nanochat.model_config import GPTConfig


class FixedGate(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", values)

    def forward(self, _x):
        return self.values


def test_reference_gdn_norm_uses_official_bf16_cast_order_only_when_enabled():
    config = GPTConfig(n_embd=32, n_head=4, n_layer=4, text_profile="qwen4",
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
    expected = ((normalized.to(x.dtype) * layer.output_scale) * gate.float().sigmoid()).to(x.dtype).flatten(-2)
    assert layer.reference_gated_norm
    assert torch.equal(layer._output(normalized, x), expected)
    layer.reference_gated_norm = False
    assert not torch.equal(layer._output(normalized, x), expected)


def test_default_training_mode_keeps_original_gdn_path():
    config = GPTConfig(n_embd=32, n_head=4, n_layer=4, text_profile="qwen4")
    assert not GatedDeltaNet(config, 0).reference_gated_norm
