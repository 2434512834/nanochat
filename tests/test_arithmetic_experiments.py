from dataclasses import replace
from pathlib import Path

import pytest
import torch

from scripts.arithmetic_run import assert_optimizer_equal, check_exposure, train_smoke
from scripts.reasoning_run import read_config


def test_equal_update_count_does_not_substitute_for_matched_exposure():
    record = {"questions": 2, "exposure": {"0": 4, "1": 4}}
    assert check_exposure([record, record, record]) == [4, 4]
    with pytest.raises(ValueError, match="same question exposures"):
        check_exposure([record, record | {"exposure": {"0": 3, "1": 5}}])


def test_smoke_rejects_extended_budget_before_creating_directory(tmp_path):
    config = replace(read_config(Path("runs/reasoning_smoke.yaml")), sft_steps=3)
    output = tmp_path / "long"
    with pytest.raises(ValueError, match="capped"):
        train_smoke(config, tmp_path, tmp_path, output)
    assert not output.exists()


def test_resume_comparison_checks_tensor_slots_and_optimizer_metadata():
    optimizer = {"slots": [torch.ones(2)], "param_groups": [{"kind": "adamw", "lr": 0.1, "flag": None}]}
    assert_optimizer_equal(optimizer, optimizer)
    with pytest.raises(ValueError, match="param_groups/0/lr"):
        assert_optimizer_equal(optimizer | {"param_groups": [{"kind": "adamw", "lr": 0.2, "flag": None}]}, optimizer)
