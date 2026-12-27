import pytest
import torch

from nanochat.attention.patterns import ReformerAttention
from nanochat.attention.reference import causal_layout
from nanochat.gpt import GPTConfig


def test_packed_reference_descriptor_retains_the_window():
    x = torch.zeros(1, 6, 32)
    positions = torch.arange(6)
    segments = torch.tensor([[0, 0, 0, 0, 1, 1]])
    _, mask = causal_layout(x, 0, (positions, segments, 1))
    expected = (positions[:, None] - positions[None, :]).clamp_min(-1)
    expected = (expected >= 0) & (expected <= 1) & (segments[:, :, None] == segments[:, None, :])
    torch.testing.assert_close(mask, expected)


@pytest.mark.parametrize("training", [True, False])
def test_reformer_tiled_layout_matches_explicit_mask(training):
    torch.manual_seed(31)
    cfg = GPTConfig(n_layer=2, n_head=2, n_kv_head=2, n_embd=32, sequence_len=33)
    layer = ReformerAttention(cfg, 0).train(training)
    layer.reset_attention_parameters()
    layer.routing_mask_elements = 2 * 33 * 4
    layer.training_routing_mask_elements = layer.routing_mask_elements
    x = torch.randn(1, 33, 32, requires_grad=True)
    pos = torch.arange(33)
    seg = (pos >= 13).long().unsqueeze(0)
    cos_sin = (torch.ones(1,33,1,8), torch.zeros(1,33,1,8))
    distance = pos[:,None] - pos[None,:]
    explicit = ((distance >= 0) & (distance <= 8) & (seg[:,:,None] == seg[:,None,:]))[:,None]
    actual = layer(x, cos_sin, (8,0), None, document_mask=(pos,seg,8))
    ref = layer(x, cos_sin, (8,0), None, document_mask=explicit)
    torch.testing.assert_close(actual, ref)
    actual_grad, = torch.autograd.grad(actual.square().sum(), x)
    ref_grad, = torch.autograd.grad(ref.square().sum(), x)
    torch.testing.assert_close(actual_grad, ref_grad)
