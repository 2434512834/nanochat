import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts.scaling_law import execute_grid, plan


@pytest.fixture
def grid(tmp_path, monkeypatch):
    root = tmp_path / "comparison"
    root.mkdir()
    base = tmp_path / "base"
    names = ("baseline", "longnet")
    tags = {name: f"trial-0123456789ab-{name}" for name in names}
    scores = {"baseline": 1.0, "longnet": 0.75}
    contracts = {
        name: dict(rank=0, world_size=1, split="train", shuffle_seed=42,
                   dataset_signature="a" * 64, buffer_size=4)
        for name in names
    }
    stop = set()

    def checkpoint(path, step, *, purpose):
        assert step == 1 and purpose == "model"
        name = path.name.split("-", 2)[2]
        return dict(
            tokenizer={"sha256": "b" * 64}, validation_data_fingerprint="c" * 64,
            validation_protocol="same", val_bpb=scores[name], step=step, checkpoint_id=path.name,
            training_schedule={"num_iterations": 1, "total_batch_size": 32},
            dataloader={"states": [{"config": contracts[name]}]},
            optimization_run={"eligible_for_full_schedule_ranking": True,
                              "final_evaluation_complete": True},
        )

    def launch(command, *, check, env):
        assert check
        tag = command[-1].split("=", 1)[1]
        name = tag.split("-", 2)[2]
        if name in stop:
            raise subprocess.CalledProcessError(1, command)
        row = dict(tag=tag, checkpoint_dir=str(base / "base_checkpoints" / tag), checkpoint_saved=True,
                   steps=1, tokens=32, bpb=scores[name], params=100 if name == "baseline" else 200)
        Path(env["NANOCHAT_TRIAL_RESULT"]).write_text(json.dumps(row))

    monkeypatch.setattr("nanochat.common.get_base_dir", lambda: str(base))
    monkeypatch.setattr("nanochat.checkpoint_manager._verify_candidate_checkpoint", checkpoint)
    monkeypatch.setattr("scripts.scaling_law.subprocess.run", launch)
    monkeypatch.setattr("scripts.scaling_law._verify_planned_trial", lambda *args: None)

    def run(*, checked=True, resume=False, seeds=(42, 42)):
        spec = dict(base={"attention": "gqa-2"}, variants={"longnet": {"attention": "longnet"}})
        if checked:
            spec["verify_training_data"] = True
        jobs = {name: ["python", f"--model-tag={tags[name]}"] for name in names}
        options = {name: SimpleNamespace(data_shuffle_seed=seed) for name, seed in zip(names, seeds, strict=True)}
        execute_grid(root, jobs, spec, ablation=True, resume=resume, trial_options=options)

    return root, run, contracts, stop


@pytest.mark.parametrize(("field", "value"), [("dataset_signature", "d" * 64), ("buffer_size", 8)])
def test_resumed_grid_rejects_changed_training_input(grid, field, value):
    root, run, contracts, stop = grid
    stop.add("longnet")
    with pytest.raises(subprocess.CalledProcessError):
        run()
    assert (root / "baseline.result.json").is_file()
    stop.clear()
    contracts["longnet"][field] = value
    with pytest.raises(ValueError, match="Training data or packing changed between trials at longnet"):
        run(resume=True)
    assert not (root / "longnet.result.json").exists()
    assert not (root / "summary.json").exists()


def test_same_data_allows_different_architectures_and_planned_seeds(grid):
    root, run, contracts, _ = grid
    contracts["longnet"]["shuffle_seed"] = 43
    run(seeds=(42, 43))
    report = json.loads((root / "summary.json").read_bytes())
    assert report["delta_bpb"]["longnet"] == -0.25
    assert report["trials"]["baseline"]["params"] != report["trials"]["longnet"]["params"]
    assert {row["train_dataset_signature"] for row in report["trials"].values()} == {"a" * 64}


def test_checkpoint_shuffle_seed_must_match_the_trial(grid):
    root, run, contracts, _ = grid
    contracts["longnet"]["shuffle_seed"] = 43
    with pytest.raises(ValueError, match="Inconsistent training data or seed"):
        run()
    assert not (root / "summary.json").exists()


def test_resume_rechecks_receipt_against_checkpoint(grid):
    root, run, _, _ = grid
    run()
    result = root / "baseline.result.json"
    row = json.loads(result.read_bytes())
    row.pop("train_dataset_signature")
    result.write_text(json.dumps(row))
    run(resume=True)
    summary = json.loads((root / "summary.json").read_bytes())
    assert summary["trials"]["baseline"]["train_dataset_signature"] == "a" * 64
    row["train_dataset_signature"] = "d" * 64
    result.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Saved trial train_dataset_signature differs from checkpoint"):
        run(resume=True)


def test_other_grids_keep_their_configuration_and_old_grid_cannot_opt_in_on_resume(grid):
    root, run, contracts, _ = grid
    contracts["longnet"]["dataset_signature"] = "d" * 64
    run(checked=False)
    assert (root / "summary.json").is_file()
    with pytest.raises(ValueError, match="Grid configuration or checkpoint root changed"):
        run(resume=True)


def test_attention_comparison_enables_training_data_verification():
    config = Path(__file__).resolve().parents[1] / "configs/model/attention/attention_comparison.json"
    spec = json.loads(config.read_bytes())
    assert spec["verify_training_data"] is True
    assert next(plan(spec, ablation=True))[0] == "baseline"
    with pytest.raises(ValueError, match="verify_training_data must be a boolean"):
        next(plan({**spec, "verify_training_data": "true"}, ablation=True))
