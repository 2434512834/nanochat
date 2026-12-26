"""Trainable GPT parameter coverage and BASE learning rates across expert partitioning."""

from types import SimpleNamespace

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.decay import base_optimizer_lineage
from nanochat.training_routes.parallel import partition_experts
from scripts.chat_sft_core import base_optimizer_layout


def _model(**options):
    model = GPT(GPTConfig(
        sequence_len=32, vocab_size=64, n_layer=2, n_head=4, n_kv_head=2,
        n_embd=32, compute_dtype="float32", **options,
    ))
    model.init_weights()
    return model


@pytest.mark.parametrize("matrix_optimizer", ["muon", "adamw"])
def test_frozen_vision_and_other_frozen_parameters_are_absent(matrix_optimizer):
    model = _model(vision_image_size=16, vision_patch_size=8)
    model.vision.requires_grad_(False)
    model.transformer.h[0].requires_grad_(False)
    model.lm_head.requires_grad_(False)
    frozen = {p: p.detach().clone() for p in model.parameters() if not p.requires_grad}
    optimizer = model.setup_optimizer(matrix_optimizer=matrix_optimizer)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    assert all(group["params"] for group in optimizer.param_groups)
    assert len(params) == len(set(params))
    assert set(params) == {p for p in model.parameters() if p.requires_grad}
    active = model.transformer.wte.weight
    before = active.detach().clone()
    for p in params:
        p.grad = torch.full_like(p, 0.125)
    optimizer.step()
    assert not torch.equal(before, active)
    for p, snapshot in frozen.items():
        assert torch.equal(p, snapshot)
        assert p not in optimizer.state


def test_only_vision_trainable_and_fully_frozen_model():
    model = _model(vision_image_size=16, vision_patch_size=8)
    model.requires_grad_(False)
    with pytest.raises(ValueError, match="trainable"):
        model.setup_optimizer()
    model.vision.requires_grad_(True)
    groups = model.setup_optimizer().param_groups
    assert {p for g in groups if g["kind"] == "adamw" for p in g["params"]} == {model.vision.positions.weight}
    assert {p for g in groups if g["kind"] == "muon" for p in g["params"]} == set(model.vision.projection_parameters())


@pytest.mark.parametrize("rank", [0, 1])
def test_sft_splits_base_peaks_by_original_bucket_and_flags_ownership_change(rank):
    model = _model(experts=4, shared_expert=True)
    original = model.setup_optimizer().param_groups
    rates = [(index + 1) / 1000 for index in range(len(original))]
    expected = {p: rate for g, rate in zip(original, rates, strict=True) for p in g["params"]}
    partition_experts(model, model.state_dict(), SimpleNamespace(rank=rank, size=2))
    groups = model.setup_optimizer().param_groups
    assert len(groups) > len(original)

    base = dict(checkpoint_id="base", user_config={"expert_parallel": False},
                optimizer_group_initial_lrs=rates)
    lineage = base_optimizer_lineage(base)["base_optimizer"]
    assert lineage["user_config"]["expert_parallel"] is False
    with pytest.raises(ValueError, match="must declare expert_parallel"):
        base_optimizer_layout({"optimizer_group_initial_lrs": rates}, groups, expert_parallel=True)
    for source in (base, lineage):
        aligned, changed = base_optimizer_layout(source, groups, expert_parallel=True)
        assert changed
        for group, peak in zip(groups, aligned, strict=True):
            assert {expected[p] for p in group["params"]} == {peak}

    partitioned = [(index + 1) / 2000 for index in range(len(groups))]
    same = dict(user_config={"expert_parallel": True}, optimizer_group_initial_lrs=partitioned)
    assert base_optimizer_layout(same, groups, expert_parallel=True) == (partitioned, False)
    for invalid in (rates[:-1], partitioned, [float("nan"), *rates[1:]]):
        with pytest.raises(ValueError):
            base_optimizer_layout(dict(base, optimizer_group_initial_lrs=invalid), groups, expert_parallel=True)
    with pytest.raises(ValueError):
        base_optimizer_layout(dict(same, optimizer_group_initial_lrs=rates), groups, expert_parallel=True)


def test_distinct_muon_block_layouts_and_expert_only_buckets_keep_their_peaks():
    matrix = torch.empty(16, 16)
    groups = [
        dict(kind="muon", params=[matrix], block_rows=0, expert_local=True),
        dict(kind="muon", params=[matrix.clone()], block_rows=4),
    ]
    rates = [0.01, 0.02]
    source = dict(user_config={"expert_parallel": False}, optimizer_group_initial_lrs=rates)
    # Equal counts do not imply equal ownership or compatible momentum buffers.
    assert base_optimizer_layout(source, groups, expert_parallel=True) == (rates, True)
