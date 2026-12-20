"""Exact miniature fixtures for the checkpoint mapper; not official parity."""

import pytest
import torch

from scripts.qwen4_weight_mapping_gate import (
    install_mapped_parameter, transform_tensor, validate_fanout_slices,
)


TEXT = {"num_experts": 2, "moe_intermediate_size": 2, "num_attention_heads": 2,
        "head_dim": 2, "indexer_n_heads": 2, "indexer_kv_heads": 1,
        "indexer_head_dim": 2}


def run(kind, value, **details):
    return transform_tensor({"sources": ["source"], "transform": kind, **details},
                            {"source": value}, TEXT)


def test_qsa_and_expert_splits_are_exact():
    q = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    assert torch.equal(run("qsa_interleaved_query", q), q[[0, 1, 4, 5]])
    assert torch.equal(run("qsa_interleaved_gate", q), q[[2, 3, 6, 7]])
    packed = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    assert torch.equal(run("expert_gate_slice", packed, expert=1), packed[1, :2])
    assert torch.equal(run("expert_up_slice", packed, expert=1), packed[1, 2:])
    index = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    assert torch.equal(run("index_query_slice", index), index[:4])
    assert torch.equal(run("index_key_slice", index), index[4:])


def test_norm_conv_ple_and_missing_source():
    norm = torch.arange(8, dtype=torch.float32)
    assert torch.equal(run("one_plus_grouped_norm", norm, shape=[2, 4]),
                       (norm + 1).reshape(2, 4))
    delta = torch.tensor([0.00390625, 0.01171875], dtype=torch.bfloat16)
    scale = run("one_plus_grouped_norm", delta, shape=[1, 2])
    assert scale.dtype == torch.float32
    assert torch.equal(scale.flatten(), 1 + delta.float())
    assert not torch.equal(scale, scale.bfloat16().float())
    conv = torch.arange(12, dtype=torch.float32).reshape(3, 1, 4)
    assert torch.equal(run("squeeze_and_transpose_conv", conv), conv[:, 0].T)
    with pytest.raises(KeyError):
        transform_tensor({"sources": ["missing"], "transform": "identity"}, {}, TEXT)
    with pytest.raises(ValueError):
        run("index_query_slice", torch.zeros(5, 3))
    with pytest.raises(TypeError):
        transform_tensor({"sources": ["source"], "transform": "identity"},
                         {"source": torch.zeros(2, 3)}, TEXT,
                         expected_dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        transform_tensor({"sources": ["source"], "transform": "identity",
                          "source_shapes": [[3, 2]]}, {"source": torch.zeros(2, 3)}, TEXT)
    with pytest.raises(TypeError):
        transform_tensor({"sources": ["source"], "transform": "identity",
                          "source_dtypes": ["BF16"]}, {"source": torch.zeros(2, 3)}, TEXT)


def test_fanout_validator_rejects_overlapping_expert_slices():
    source = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    plan = {str(i): {"sources": [source], "transform": kind, "expert": expert,
                     "source_slice": [expert, bounds]}
            for i, (expert, kind, bounds) in enumerate((
                (0, "expert_gate_slice", [0, 2]), (0, "expert_up_slice", [0, 2]),
                (1, "expert_gate_slice", [0, 2]), (1, "expert_up_slice", [2, 4])))}
    errors, checked = validate_fanout_slices(plan, {source: {"shape": [2, 4, 3]}}, TEXT)
    assert checked == 1 and errors


def test_reference_loader_retains_fp32_scale():
    model = torch.nn.Module()
    model.scale = torch.nn.Parameter(torch.ones(1, 2, dtype=torch.bfloat16))
    scale = torch.tensor([[1.00390625, 1.01171875]], dtype=torch.float32)
    install_mapped_parameter(model, "scale", scale, expected_shape=[1, 2],
                             expected_dtype=torch.float32)
    assert model.scale.dtype == torch.float32
    assert torch.equal(model.scale, scale)
