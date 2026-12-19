from dataclasses import replace
import json
import sys
from pathlib import Path

import pytest
import torch

from experiments.arithmetic.arithmetic_run import assert_optimizer_equal, check_exposure, train_smoke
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


def test_profiles_cover_all_experiments_and_forward_overrides(monkeypatch):
    from experiments.arithmetic import __main__ as launcher

    directory = Path(launcher.__file__).parent
    profiles = json.loads((directory / "profiles.json").read_text())
    assert {value[0] for value in profiles.values()} == {
        path.stem for path in directory.glob("*.py") if not path.name.startswith("_")
    }
    calls = []
    monkeypatch.setattr(sys, "argv", ["arithmetic", "sum", "--steps=2"])
    monkeypatch.setattr(launcher.runpy, "run_module",
                        lambda module, **kwargs: calls.append((module, sys.argv[1:])))
    launcher.main()
    assert calls == [("experiments.arithmetic.window_sum", [*profiles["sum"][1:], "--steps=2"])]
