from dataclasses import replace
import json
import sys
from pathlib import Path

import pytest
import torch

from experiments.arithmetic import sum_sweep
from experiments.arithmetic.arithmetic_run import assert_optimizer_equal, check_exposure, train_smoke
from experiments.arithmetic.sum_holdout import _fresh_rows
from experiments.arithmetic.window_sum import pair
from scripts.reasoning_run import read_config


def test_equal_update_count_does_not_substitute_for_matched_exposure():
    record = {"questions": 2, "exposure": {"0": 4, "1": 4}}
    assert check_exposure([record, record, record]) == [4, 4]
    with pytest.raises(ValueError, match="same question exposures"):
        check_exposure([record, record | {"exposure": {"0": 3, "1": 5}}])


def test_smoke_rejects_extended_budget_before_creating_directory(tmp_path):
    config = replace(read_config(Path("configs/training/reasoning_smoke.yaml")), sft_steps=3)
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


def test_original_sweep_uses_only_requested_prefix_and_checks_intermediate_steps(tmp_path, monkeypatch):
    validation = list(sum_sweep.expand([{"terms": ["1", "2", "4"], "answer": "7"}]))
    original = tmp_path / "train.jsonl"
    original.write_text('{"terms":["9","6"]}\n{"terms":["4","3"]}\n')
    monkeypatch.setattr(sum_sweep.random, "Random", lambda seed: pytest.fail("unexpected random training data"))
    assert sum_sweep._training_pairs(validation, 1, original) == [["9", "6"]]
    with pytest.raises(ValueError, match="overlap"):
        sum_sweep._training_pairs(validation, 2, original)
    with pytest.raises(ValueError, match="Requested 3 training pairs, found 2"):
        sum_sweep._training_pairs(validation, 3, original)


def test_generated_sweep_and_holdout_reserve_unordered_pairs():
    train = sum_sweep._training_pairs([], 8)
    assert sum_sweep._training_pairs([train[0][::-1]], 7) == train[1:]
    held = {pair(*terms) for terms in train}
    first = _fresh_rows([2, 4], 42, held)
    reserved = {pair(*terms) for terms in sum_sweep.expand(first)}
    assert reserved <= held
    second = _fresh_rows([2, 4], 42, held)
    assert reserved.isdisjoint(pair(*terms) for terms in sum_sweep.expand(second))


@pytest.mark.parametrize("options", [["0"], ["1", "-2"], ["1", "--steps=0"]])
def test_sweep_rejects_nonpositive_budgets_before_loading(options, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sweep", *options, "--init=model", "--data-dir=data"])
    with pytest.raises(SystemExit):
        sum_sweep.main()
    assert "sizes and steps must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("validation", ["", '{"terms":["1","2"],"answer":"3"}\n{"terms":["1"],"answer":"1"}'])
def test_sweep_rejects_empty_validation_before_creating_output(tmp_path, monkeypatch, capsys, validation):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "init.pt").touch()
    (tmp_path / "val.jsonl").write_text(validation)
    monkeypatch.setattr(sys, "argv", ["sweep", "1", "--init=init.pt", "--data-dir=.", "--tokenizer=."])
    with pytest.raises(SystemExit):
        sum_sweep.main()
    assert "at least one addition" in capsys.readouterr().err
    assert not sum_sweep.ROOT.exists()
