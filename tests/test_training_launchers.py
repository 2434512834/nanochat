"""Exercise launcher failure and checkpoint routing with commands that do no training."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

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
if [[ "$*" == *"scripts.training_result verify"* ]]; then exit "${NC_VERIFY_EXIT:-0}"; fi
if [[ "$*" == *"scripts.chat_sft"* ]]; then exit "${NC_SFT_EXIT:-0}"; fi
if [[ "$*" == *"torch.cuda.device_count()"* ]]; then echo "${NC_DETECTED_WORKERS:-1}"; fi
if [[ "$*" == *"scripts.training_result checkpoint"* ]]; then
    if [[ "${!#}" == base ]]; then printf '%s\n' "${NC_BASE_STEP:-123}"; else echo 456; fi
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
    assert all("eval.base_eval" not in call and "scripts.chat_sft" not in call
               and "training_result record" not in call for call in calls)
    if name in ("miniseries", "scaling_laws"):
        assert [path.read_text().strip() for path in storage.rglob("failed.exit")] == ["42"]


@pytest.mark.parametrize(("name", "tag"), [("runcpu", "d6"), ("H100_speedrun", "d24")])
def test_launcher_binds_stages_to_the_new_run_and_verified_steps(launch, name, tag):
    result, calls, storage = launch(name, 0)
    assert result.returncode == 0, result.stdout + result.stderr
    training = [call for call in calls if any(module in call for module in (
        "scripts.base_train", "eval.base_eval", "scripts.chat_sft", "eval.chat_eval",
    ))]
    run_paths = {Path(call.split("\t")[0]) for call in training}
    assert len(run_paths) == 1
    assert run_paths.pop().parent == storage / "runs"
    assert all(f"--model-tag={tag}" in call for call in training)
    assert "--step=123" in next(call for call in training if "eval.base_eval" in call)
    assert "--model-step=123" in next(call for call in training if "scripts.chat_sft" in call)
    if name == "H100_speedrun":
        assert "--step=456" in next(call for call in training if "eval.chat_eval" in call)


@pytest.mark.parametrize("name", ["runcpu", "H100_speedrun"])
def test_launchers_reject_polluted_step_output(launch, name):
    result, calls, _ = launch(name, 0, extra_env={"NC_BASE_STEP": "Padding vocab_size from 303 to 320\n4"})
    assert result.returncode == 2 and "Invalid base final checkpoint step" in result.stderr
    assert not any("eval.base_eval" in call or "scripts.chat_sft" in call for call in calls)


@pytest.mark.parametrize("name", ["runcpu", "H100_speedrun"])
def test_launchers_propagate_sft_qualification_failure(launch, name):
    result, calls, _ = launch(name, 0, extra_env={"NC_SFT_EXIT": "2"})
    assert result.returncode == 2
    assert any("scripts.chat_sft" in call for call in calls)
    assert not any("scripts.training_result checkpoint" in call and call.split("\t")[1].endswith(" sft")
                   for call in calls)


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
             "attempt_updates": 5, "nominal_tokens": 1600,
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


def test_sweep_rejects_early_stop_even_when_compute_is_close_to_budget(tmp_path):
    from test_checkpoint_selection import publish_base

    tag, step, scheduled = "scaling", 99, 100
    batch, scaling_params = 320, 80
    budget = 6 * scaling_params * batch * scheduled
    directory = tmp_path / "base_checkpoints" / tag
    metadata = publish_base(directory, step)
    metadata["training_schedule"]["num_iterations"] = scheduled
    (directory / f"meta_{step:06d}.json").write_text(json.dumps(metadata), encoding="utf-8")

    assert 6 * scaling_params * batch * step / budget == pytest.approx(.99)
    with pytest.raises(ValueError, match="all scheduled updates"):
        training_result._sweep_row(tmp_path, tag, 2, budget)


def test_scaling_launcher_defaults_to_one_worker_for_one_visible_gpu(launch):
    result, calls, _ = launch(
        "scaling_laws", 17,
        extra_env={"NPROC_PER_NODE": "", "CUDA_VISIBLE_DEVICES": "0"},
    )
    if result.returncode != 17:
        pytest.fail(result.stdout + result.stderr)
    base_command, = [line.split("\t")[1] for line in calls if "-m scripts.base_train" in line]
    assert "--nproc_per_node=1" in base_command.split()


@pytest.mark.parametrize("launcher", ["scaling_laws", "miniseries"])
@pytest.mark.parametrize("visible,detected,explicit,expected", [
    ("0", 1, "", 1), ("2,5", 2, "", 2), ("0,1", 2, "1", 1), ("", 1, "", 1),
    ("GPU-deadbeef", 1, "", 1), ("0,1,2", 2, "", 2),
])
def test_sweep_worker_selection(launch, launcher, visible, detected, explicit, expected):
    result, calls, _ = launch(launcher, 17, extra_env={
        "NPROC_PER_NODE": explicit, "CUDA_VISIBLE_DEVICES": visible, "NC_DETECTED_WORKERS": str(detected),
    })
    assert result.returncode == 17
    assert any("torch.cuda.device_count()" in call for call in calls) == (not explicit)
    command, = [c.split("\t")[1] for c in calls if "scripts.base_train" in c]
    assert f"--nproc_per_node={expected}" in command.split()


@pytest.mark.parametrize("workers", ["0", "-1", "1.5"])
def test_sweep_rejects_invalid_worker_count(launch, workers):
    result, calls, _ = launch("miniseries", 17, extra_env={"NPROC_PER_NODE": workers})
    assert result.returncode == 2 and "NPROC_PER_NODE" in result.stderr
    assert not any("scripts.base_train" in call for call in calls)


def test_sweep_rechecks_existing_record_before_skipping(tmp_path, launch):
    completed = tmp_path / "storage/scaling_laws_results_jan26/verified/completed"
    completed.mkdir(parents=True)
    (completed / "scaling_1e18_d10.json").write_text("{}")
    result, calls, _ = launch("scaling_laws", 17, extra_env={"NC_VERIFY_EXIT": "2"})
    assert result.returncode == 2 and "Skipping" not in result.stdout
    verify, = [call for call in calls if "scripts.training_result verify" in call]
    assert "scaling scaling_1e18_d10 10 --budget 1e18" in verify
    assert not any("scripts.base_train" in call for call in calls)


def _finished_scaling_attempt(tmp_path):
    from dataclasses import asdict
    from nanochat.checkpoint_manager import _read_metadata, publish_checkpoint_labels, save_checkpoint
    from nanochat.gpt import GPT
    from test_checkpoint_manager import base_resume_metadata, make_tokenizer, optimizer_fixture, small_config
    from test_checkpoint_selection import write_manifest

    tag, step = "scaling_1e18_d1", 5
    identity = {"run_id": "a" * 32, "attempt_id": "b" * 32}
    root = tmp_path / "attempt"
    source = root / "base_checkpoints" / tag
    log = source / "run_records" / identity["run_id"] / identity["attempt_id"] / "events.jsonl"
    log.parent.mkdir(parents=True)
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    model = GPT(config)
    model.init_weights()
    counts = model.num_scaling_params()
    meta = {**base_resume_metadata(total=step), "run_identity": identity, "val_bpb": 1.1,
            "optimization_run": {"status": "complete", "terminal_work_complete": True,
                                 "final_evaluation_complete": True}, "model_config": asdict(config)}
    meta["loop_state"]["min_val_bpb"] = 1.1
    meta["user_config"].update(target_flops=1e18, model_tag=tag)
    save_checkpoint(source, step, model.state_dict(), optimizer_fixture(step=step), meta, tokenizer=tokenizer)
    saved = _read_metadata(source, step)
    write_manifest(source, "base", saved, steps=step, data={"validation": saved["validation_data_fingerprint"]})
    publish_checkpoint_labels(source, step, final=True)
    event = {**identity, "event": "finished", "phase": "base", "status": "complete", "step": step,
             "attempt_updates": step, "nominal_tokens": step * meta["training_schedule"]["total_batch_size"],
             "validation_bpb": 1.1, "core_score": 0.2, "attempt_wall_seconds": 3.0,
             "final_evaluation_complete": True, "total_batch_size": meta["training_schedule"]["total_batch_size"],
             "scaling_parameters": counts["lm_head"] + counts["transformer_matrices"], "parameter_counts": counts}
    log.write_text(json.dumps(event) + "\n")
    return root, tag, log


def test_sweep_workers_with_cuda_hidden():
    # Use the actual training interpreter. The launcher fixture returns a
    # positive count even if the runtime would detect zero CUDA devices.
    result = subprocess.run(
        ["bash", "-eu", "-c",
         'source runs/training_helpers.sh; python=$1; nanochat_sweep_workers; echo "$NPROC_PER_NODE"',
         "sweep", sys.executable],
        cwd=ROOT, env=os.environ | {"CUDA_VISIBLE_DEVICES": "", "NPROC_PER_NODE": ""},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "1"


def test_sweep_cli_reuses_only_complete_records(tmp_path):
    root, tag, _ = _finished_scaling_attempt(tmp_path)
    results = tmp_path / "sweep results"
    env = os.environ | {"NANOCHAT_BASE_DIR": str(tmp_path), "CUDA_VISIBLE_DEVICES": ""}
    env.pop("NPROC_PER_NODE", None)

    def run(*command):
        return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)

    cli = [sys.executable, "-m", "scripts.training_result"]
    recorded = run(*cli, "record", results, "scaling", root, tag, "1", "--budget", "1e18")
    assert recorded.returncode == 0, recorded.stdout + recorded.stderr
    report = results / "results.csv"
    original = report.read_bytes()
    row, = csv.DictReader(original.decode().splitlines())
    assert (row["depth"], row["val_bpb"], row["core_score"]) == ("1", "1.1", "0.2")

    # Run the same Bash helper as the launchers, including its real CLI verify.
    point = ["bash", "-eu", "-c",
             'source runs/training_helpers.sh; python=$1; nanochat_sweep_point scaling "$2" "$3" 1 1e18',
             "sweep", sys.executable, results, tag]
    reused = run(*point)
    assert reused.returncode == 0, reused.stdout + reused.stderr
    assert f"Skipping {tag} (verified completion)" in reused.stdout

    path = results / "completed" / f"{tag}.json"
    partial = b'{"depth":1,"flops_budget":"1e18"}'
    path.write_bytes(partial)
    for command in (point, [*cli, "sync", results, "scaling"]):
        failed = run(*command)
        assert failed.returncode == 2, failed.stdout + failed.stderr
        assert "invalid sweep record" in failed.stderr and "Skipping" not in failed.stdout
        assert path.read_bytes() == partial and report.read_bytes() == original
    assert not list(results.glob(f"{tag}-*"))


@pytest.mark.parametrize("fault", [
    "partial", "stale-id", "missing-run", "step", "tag", "metrics", "kind", "depth", "budget", "collision",
    "optimizer", "duplicate-key", "changed-tag", "invalid-count",
])
def test_sweep_rebuilds_committed_row_and_preserves_previous_csv(tmp_path, fault):
    root, tag, log = _finished_scaling_attempt(tmp_path)
    source = root / "base_checkpoints" / tag
    event = json.loads(log.read_text())
    step = event["step"]
    meta_path = source / f"meta_{step:06d}.json"
    meta = json.loads(meta_path.read_text())
    row = training_result._sweep_row(root, tag, 1, "1e18")
    training_result._write_results(tmp_path, "scaling", tag=tag, row=row)
    training_result._write_results(tmp_path, "scaling")
    path = tmp_path / "completed" / f"{tag}.json"
    assert training_result._verified_row(path, "scaling", depth=1, budget="1e18") == row
    original = (tmp_path / "results.csv").read_bytes()
    if fault == "partial":
        path.write_text(json.dumps({"depth": 1, "flops_budget": "1e18"}))
    elif fault == "stale-id":
        path.write_text(json.dumps(dict(row, checkpoint_id="d" * 32)))
    elif fault == "missing-run":
        path.write_text(json.dumps(dict(row, run_dir=str(tmp_path / "missing"))))
    elif fault == "step":
        log.write_text(json.dumps(dict(event, step=4)))
    elif fault == "tag":
        path = path.rename(path.with_name("other.json"))
    elif fault == "metrics":
        path.write_text(json.dumps(dict(row, core_score=1.0)))
    elif fault == "optimizer":
        (source / f"optim_{step:06d}_rank0.pt").write_bytes(b"truncated")
    elif fault == "duplicate-key":
        path.write_text('{"depth": 1,' + path.read_text()[1:])
    elif fault == "changed-tag":
        meta["user_config"]["model_tag"] = "other"
        meta_path.write_text(json.dumps(meta))
    elif fault == "invalid-count":
        event["parameter_counts"]["scalars"] = True
        log.write_text(json.dumps(event))
    previous = path.read_bytes()
    with pytest.raises((OSError, ValueError)):
        if fault == "collision":
            training_result._write_results(tmp_path, "scaling", tag=tag, row=dict(row, checkpoint_id="d" * 32))
        elif fault in {"depth", "budget"}:
            training_result._verified_row(path, "scaling", depth=12 if fault == "depth" else 1,
                                          budget="1e19" if fault == "budget" else "1e18")
        else:
            training_result._write_results(tmp_path, "series" if fault == "kind" else "scaling")
    assert path.read_bytes() == previous and (tmp_path / "results.csv").read_bytes() == original
