"""Exercise launcher failure and checkpoint routing with commands that do no training."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from scripts import training_result


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launch(tmp_path):
    calls = tmp_path / "calls.log"
    python = tmp_path / "python"
    python.write_text(r"""#!/bin/bash
printf '%s\t%s\t%s\n' "$NANOCHAT_BASE_DIR" "$*" "${PYTHONUNBUFFERED:-}" >> "$NC_CALLS"
if [[ "$*" == *"scripts.fp8_preflight"* ]]; then exit "${NC_FP8_EXIT:-0}"; fi
if [[ "$*" == *"scripts.base_train"* ]]; then
    echo 'Validation bpb: 1.234567 | Unique documents: 20 | Scored bytes: 9000'
    exit "$NC_BASE_EXIT"
fi
if [[ "$*" == *"scripts.training_result sync"* ]]; then
    mkdir -p -- "$4/completed"
    exit 0
fi
if [[ "$*" == *"scripts.training_result checkpoint"* ]]; then
    if [[ "${!#}" == base ]]; then echo 123; else echo 456; fi
fi
""")
    python.chmod(0o755)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "base_checkpoints" / "d24").mkdir(parents=True)
    env = os.environ | {
        "NANOCHAT_TRAIN_PYTHON": str(python), "NANOCHAT_DATASET_DIR": str(dataset),
        "NANOCHAT_BASE_DIR": str(storage), "NC_CALLS": str(calls),
        "SKIP_SETUP": "1", "NPROC_PER_NODE": "1",
    }

    def run(name, exit_code, *args, extra_env=None):
        result = subprocess.run(["bash", str(ROOT / "runs" / f"{name}.sh"), *args],
                                cwd=tmp_path, env=env | {"NC_BASE_EXIT": str(exit_code)} | (extra_env or {}),
                                capture_output=True, text=True, timeout=45)
        return result, calls.read_text().splitlines() if calls.exists() else [], storage

    return run


def test_h100_fp8_failure_blocks_training(launch):
    result, calls, _ = launch("H100_speedrun", 0, extra_env={"NC_FP8_EXIT": "13"})
    assert result.returncode == 13
    probe = next(call for call in calls if "scripts.fp8_preflight" in call)
    assert all(flag in probe.split() for flag in ("--nproc_per_node=8", "--require-h100",
                                                  "--depth=24", "--device-batch-size=16", "--fp8"))
    assert not any("scripts.base_train" in call for call in calls)


@pytest.mark.parametrize("name", ["runcpu", "H100_speedrun", "miniseries", "scaling_laws"])
def test_failed_base_stops_launcher_and_never_records_completion(launch, name):
    result, calls, storage = launch(name, 42)
    assert result.returncode == 42, result.stdout + result.stderr
    assert sum("scripts.base_train" in call for call in calls) == 1
    assert all("scripts.base_eval" not in call and "scripts.chat_sft" not in call
               and "training_result record" not in call for call in calls)
    if name in ("miniseries", "scaling_laws"):
        assert [path.read_text().strip() for path in storage.rglob("failed.exit")] == ["42"]


@pytest.mark.parametrize(("name", "tag"), [("runcpu", "d6"), ("H100_speedrun", "d24")])
def test_launcher_binds_stages_to_the_new_run_and_verified_steps(launch, name, tag):
    result, calls, storage = launch(name, 0)
    assert result.returncode == 0, result.stdout + result.stderr
    training = [call for call in calls if any(module in call for module in (
        "scripts.base_train", "scripts.base_eval", "scripts.chat_sft", "scripts.chat_eval",
    ))]
    run_paths = {Path(call.split("\t")[0]) for call in training}
    assert len(run_paths) == 1
    assert run_paths.pop().parent == storage / "runs"
    assert all(f"--model-tag={tag}" in call for call in training)
    assert "--step=123" in next(call for call in training if "scripts.base_eval" in call)
    assert "--model-step=123" in next(call for call in training if "scripts.chat_sft" in call)
    if name == "H100_speedrun":
        assert "--step=456" in next(call for call in training if "scripts.chat_eval" in call)


@pytest.mark.parametrize(("name", "points", "tokens"), [
    ("scaling_laws", 24, 52428800), ("miniseries", 8, 41943040), ("H100_speedrun", 1, 41943040),
])
def test_compute_presets_keep_final_validation_budget_without_periodic_bpb(launch, name, points, tokens):
    result, calls, _ = launch(name, 0)
    assert result.returncode == 0, result.stdout + result.stderr
    training = [call.split("\t") for call in calls if "scripts.base_train" in call]
    assert len(training) == points
    for _, command, unbuffered in training:
        assert "--eval-final-only" in command.split()
        assert f"--eval-tokens={tokens}" in command.split()
        if name != "H100_speedrun":
            assert unbuffered == "1"


@pytest.mark.parametrize(("step_arg", "workers", "prefix"), [
    ("--model-step=1", "1", "-m scripts.chat_rl"),
    ("--resume-from-step=3", "2", "-m torch.distributed.run --standalone --nproc_per_node=2 -m scripts.chat_rl"),
])
def test_rl_launch_routes_explicit_checkpoint_without_pretraining_dataset(launch, step_arg, workers, prefix):
    result, calls, storage = launch("rl", 0, "--model-tag=rl-tag", step_arg, "--run=trial",
                                    extra_env={"NANOCHAT_DATASET_DIR": "", "NPROC_PER_NODE": workers})
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == [f"{storage}\t{prefix} --require-explicit-source --model-tag=rl-tag {step_arg} --run=trial\t1"]


def test_sweep_uses_structured_metrics_and_effective_batch(tmp_path, monkeypatch):
    meta = {"model_config": {"n_layer": 2, "n_embd": 96},
            "training_schedule": {"total_batch_size": 320}, "checkpoint_id": "abc"}
    event = {"validation_bpb": 1.234567, "core_score": 0.2, "attempt_wall_seconds": 3.0,
             "final_evaluation_complete": True, "total_batch_size": 320, "scaling_parameters": 80,
             "parameter_counts": {"total": 110, "wte": 10, "lm_head": 10,
                                  "transformer_matrices": 70, "scalars": 20}}
    (tmp_path / "train.log").write_text("Validation bpb: 1.234567 | Scored bytes: 9000\n")
    monkeypatch.setattr(training_result, "_completed_checkpoint", lambda *_: (5, meta, event))
    row = training_result._sweep_row(tmp_path, "example", 2, None)
    assert (row["val_bpb"], row["model_dim"], row["tokens_trained"]) == (1.234567, 96, 1600)
    training_result._write_results(tmp_path, "series", tag="example", row=row)
    training_result._write_results(tmp_path, "series")
    assert json.loads((tmp_path / "completed" / "example.json").read_text())["checkpoint_id"] == "abc"
    assert (tmp_path / "results.csv").read_text().count("1.234567") == 1
    event["validation_bpb"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        training_result._sweep_row(tmp_path, "example", 2, None)
