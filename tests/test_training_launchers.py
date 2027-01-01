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


@pytest.mark.parametrize(("memory", "precision", "batch"), [
    (8, False, 1), (16, True, 2), (40, True, 4),
])
def test_consumer_resolves_batch_precision_and_accumulation(memory, precision, batch):
    from scripts.run_training import GIB, trainer_args
    from scripts.training_cli import base_parser

    devices = [{"memory_bytes": memory * GIB, "bf16": precision}]
    args = base_parser().parse_args(trainer_args("base", ["--max-seq-len=1024"], devices, None))
    assert args.device_batch_size == batch
    assert args.total_batch_size == batch * 1024 * 4
    assert args.compute_dtype == ("bfloat16" if precision else "float32")
    args = base_parser().parse_args(trainer_args(
        "base", ["--device-batch-size", "1", "--compute-dtype=float32", "--max-seq-len=256"], devices, 3))
    assert (args.device_batch_size, args.total_batch_size, args.compute_dtype) == (1, 768, "float32")


@pytest.mark.parametrize("mode", ["base", "sft"])
def test_strict_fp32_is_compatible_with_automatic_precision(mode):
    from scripts.run_training import GIB, trainer_args
    from scripts.training_cli import base_parser, sft_parser

    devices = [{"memory_bytes": 16 * GIB, "bf16": True}]
    parser = base_parser() if mode == "base" else sft_parser()
    args = parser.parse_args(trainer_args(mode, ["--strict-fp32"], devices, None))
    assert args.strict_fp32 and args.compute_dtype == "float32"


@pytest.mark.parametrize("name", ["NVIDIA GeForce GTX 1660 Ti", "NVIDIA TITAN RTX"])
def test_consumer_detection_supports_unnamed_turing_profiles(name, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from scripts.run_training import GIB, cuda_devices

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(
        name=name, major=7, minor=5, total_memory=6 * GIB,
    ))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    assert cuda_devices("consumer", 1) == [
        {"name": name, "capability": (7, 5), "memory_bytes": 6 * GIB, "bf16": False}
    ]


def test_gpu_launcher_preserves_config_batch_and_fp32_matmul_mode(tmp_path):
    from nanochat.data_profile import parse_data_profile
    from scripts.run_training import GIB, trainer_args
    from scripts.training_cli import base_parser

    recipe = tmp_path / "base.json"
    recipe.write_text(json.dumps({
        "version": 1,
        "base": {"device-batch-size": 1, "max-seq-len": 512, "fp32-matmul-mode": "tf32"},
    }))
    devices = [{"memory_bytes": 40 * GIB, "bf16": True}]
    flags = trainer_args("base", ["--training-config", str(recipe)], devices, None)
    args = parse_data_profile(base_parser(), "base", flags)
    assert args.device_batch_size == 1
    assert args.total_batch_size == 2048
    assert args.compute_dtype == "float32"


def test_only_base_supports_automatic_global_batch():
    from scripts.run_training import GIB, trainer_args
    from scripts.training_cli import base_parser

    devices = [{"memory_bytes": 16 * GIB, "bf16": True}]
    flags = ["--total-batch-size=-1"]
    args = base_parser().parse_args(trainer_args("base", flags, devices, None))
    assert args.total_batch_size == -1
    for context in ([], ["--max-seq-len=1024"]):
        with pytest.raises(ValueError, match="--total-batch-size"):
            trainer_args("sft", [*context, *flags], devices, None)


@pytest.mark.parametrize("flags, option", [
    (["check", "--dry-run"], "--dry-run"),
    (["check", "--accumulation-steps=2"], "--accumulation-steps"),
    (["rl", "--", "--device-type=cpu"], "--device-type"),
])
def test_gpu_rejects_incompatible_options(flags, option, monkeypatch, capsys):
    from scripts import run_training

    monkeypatch.setattr(run_training, "cuda_devices", lambda *unused: pytest.fail("probed CUDA devices"))
    monkeypatch.setattr(run_training.os, "execv", lambda *unused: pytest.fail("started trainer"))
    with pytest.raises(SystemExit) as error:
        run_training.main(["gpu", "consumer", *flags])
    assert error.value.code == 2
    assert option in capsys.readouterr().err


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


def test_launch_command_uses_torchrun_only_for_multiple_ranks():
    from scripts.run_training import command

    assert command("scripts.base_train") == [sys.executable, "-m", "scripts.base_train"]
    assert command("scripts.base_train", 2)[-4:] == [
        "--standalone", "--nproc-per-node=2", "--module", "scripts.base_train",
    ]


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

    point = [*cli, "verify", results, "scaling", tag, "1", "--budget", "1e18"]
    reused = run(*point)
    assert reused.returncode == 0, reused.stdout + reused.stderr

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
