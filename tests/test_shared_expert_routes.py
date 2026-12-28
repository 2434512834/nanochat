"""Regression checks for the routed and shared MoE paths."""

import pytest
import torch

from nanochat.gpt import GPTConfig, MLP
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.training_routes.experts import SparseExperts


def _layer(shared, width=None):
    config = GPTConfig(n_embd=32, n_head=1, n_kv_head=1, n_layer=2,
                       experts=4, expert_top_k=2, shared_expert=shared,
                       shared_expert_hidden_dim=width, ffn_hidden_dim=48)
    return SparseExperts(config, MLP)


def test_shared_path_fuses_and_receives_gradients():
    torch.manual_seed(7)
    layer = _layer(True, 40)
    routed = _layer(False)
    routed.load_state_dict({key: value for key, value in layer.state_dict().items()
                            if not key.startswith("shared.")}, strict=True)
    x = torch.randn(2, 3, 32, requires_grad=True)
    output = layer(x)
    expected = routed(x) + layer.shared(x.flatten(0, -2)).view_as(x)
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    assert layer.shared.c_fc.weight.grad is not None
    assert torch.isfinite(layer.shared.c_fc.weight.grad).all()
    assert layer.router.weight.grad is not None
    assert sum(p.grad is not None for expert in layer.experts for p in expert.parameters()) > 0
    assert layer.shared.c_fc.out_features == 40
    assert layer.router.out_features == 4


@pytest.mark.parametrize("shared", [False, True])
def test_schema_records_shared_expert(shared):
    config = GPTConfig(experts=4, expert_top_k=2, shared_expert=shared)
    bound = bind_model_config(config)
    assert bound["model_config"]["shared_expert"] is shared
    assert parse_model_config(bound, require_digest=True).shared_expert is shared
    legacy = bind_model_config(config, schema_version=1)
    assert parse_model_config(legacy, require_digest=True).shared_expert is shared
