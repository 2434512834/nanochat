"""Regression coverage for experiment configuration and bounded data reuse."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from data.verifiable_tasks import load_sft_splits, load_split, write_dataset
from nanochat import local_recipe
from nanochat.engine import RowState
from scripts import chat_sft_offline as offline
from scripts.bench_attention import kv_heads
from scripts.training_cli import base_parser
from test_chat_sft_offline import options


@pytest.mark.parametrize("argv,expected", [
    ([], 5), (["--muon-ns-steps=8"], 8), (["--muon-ns-steps", "3"], 3),
])
def test_muon_cli_policy(argv, expected):
    assert base_parser().parse_args(argv).muon_ns_steps == expected


@pytest.mark.parametrize("steps", ["0", "invalid"])
def test_muon_cli_rejects_invalid_steps(steps):
    with pytest.raises(SystemExit):
        base_parser().parse_args([f"--muon-ns-steps={steps}"])


def test_muon_experiment_four_step_replay(tmp_path, monkeypatch):
    import test_base_four_step_resume as replay
    prepare = replay._prepare

    def experiment(*args):
        full, part, argv = prepare(*args)
        argv.append("--muon-ns-steps=3")
        return full, part, argv

    monkeypatch.setattr(replay, "_prepare", experiment)
    replay.test_base_four_updates_match_two_plus_two(tmp_path, monkeypatch, False, False)


@pytest.mark.skipif(os.getenv("NANOCHAT_RUN_LCCC_REPLAY") != "1",
                    reason="opt-in single-GPU LCCC launcher replay")
def test_gpu_lccc_launcher_restore(tmp_path, monkeypatch):
    import test_base_four_step_resume as replay

    full, part, flags = replay._prepare(tmp_path, monkeypatch, "")
    flags[0] = "--device-type=cuda"
    flags.extend(["--compute-dtype=float32", "--cuda-graph=off", "--muon-ns-steps=3"])
    for folder in (full, part):
        args = [sys.executable, "-m", "scripts.bench_lccc_pipeline", *flags]
        if folder == part:
            # Only expose committed steps through the checkpoint being restored.
            shutil.copytree(full / "base_checkpoints", part / "base_checkpoints",
                            ignore=shutil.ignore_patterns("*_000003*", "*_000004*"))
            args.append("--resume-from-step=2")
        stats = folder / "stats.json"
        env = dict(os.environ, NANOCHAT_BASE_DIR=str(folder), TRANSFER="default",
                   BENCH_STATS=str(stats), NANOCHAT_OFFLINE="1", NANOCHAT_DTYPE="float32",
                   OMP_NUM_THREADS="1", WANDB_MODE="disabled", TORCH_COMPILE_DISABLE="1")
        subprocess.run(args, cwd=Path(__file__).resolve().parents[1], env=env, check=True, timeout=180)
        assert json.loads(stats.read_bytes())["ns"] == 3
        checkpoint = folder / "base_checkpoints" / "trajectory"
        state = replay.checkpoints.load_checkpoint_with_tokenizer(
            checkpoint, 4, torch.device("cpu"), load_optimizer=True)
        assert state[2]["user_config"]["muon_ns_steps"] == 3
        assert {g["ns_steps"] for g in state[1]["param_groups"] if g["kind"] == "muon"} == {3}
        if folder == full:
            reference = state[:2]
        else:
            replay._exact(reference, state[:2])


def test_attention_names():
    assert kv_heads("GQA-2") == kv_heads("gqa-2") == 2
    assert kv_heads("GQA-4") == 4
    assert kv_heads("MHA") == 8
    with pytest.raises(ValueError):
        kv_heads("gqa-12")


def test_shared_prompt():
    prompt = tuple(range(8192))
    a, b = RowState(prompt), RowState(prompt)
    assert a._prompt is b._prompt is prompt
    a._generated.append(123)
    assert a.current_tokens == [*prompt, 123]
    assert b.current_tokens == list(prompt)


def test_two_phase_integrity(tmp_path, monkeypatch):
    root = tmp_path / "tasks"
    write_dataset(root, train_per_task=2, dev_per_task=1, test_per_task=1)
    reference = {key: load_split(root, key) for key in ("train", "dev", "test")}
    reads = []
    read = Path.read_bytes

    def observe(path):
        if path.suffix == ".jsonl":
            reads.append(path.name)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", observe)
    assert load_sft_splits(root) == {k: reference[k] for k in ("train", "dev")}
    assert load_sft_splits(root, include_test=True) == reference
    assert sorted(reads) == sorted(["train.jsonl", "dev.jsonl", "test.jsonl"] * 2)
    (root / "test.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch: test"):
        load_sft_splits(root)
    with pytest.raises(ValueError, match="only read"):
        load_split(root, "dev", for_training=True)


def test_offline_recipe_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    path = tmp_path / "recipe.json"
    path.write_text('{"format":"local-sft-v1"}')
    snapshot = {}
    kwargs = options(tmp_path, dataset_path=None, sampling_recipe=path, recipe_snapshot=snapshot)
    issues = offline.sft_offline_issues(**kwargs)
    assert not any("smol-smoltalk" in msg for msg in issues)
    assert local_recipe.read_recipe(path, snapshot=snapshot) is snapshot["recipe"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        local_recipe.read_recipe(path, snapshot=snapshot)
    path.write_text("{")
    issues = offline.sft_offline_issues(**dict(kwargs, recipe_snapshot={}))
    assert any("SFT recipe" in msg for msg in issues)
    assert not any("smol-smoltalk" in msg for msg in issues)


@pytest.mark.parametrize("source", ["sft_dataset_path", "verifiable_task_dir"])
def test_offline_inherits_local_source(tmp_path, monkeypatch, source):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    root = tmp_path / "chatsft_checkpoints" / "d1"
    root.mkdir(parents=True)
    (root / "meta_000001.json").write_text("{}")
    config = {source: str(tmp_path / "local-missing"), "chatcore_every": -1}

    def resolve(root, **kwargs):
        assert root == tmp_path / "chatsft_checkpoints"
        assert kwargs["purpose"] == "resume"
        return SimpleNamespace(metadata={
            "sft_resume": {"config": config}, "optimizer_ranks": [0], "tokenizer": {"sha256": "fixture"},
        })

    monkeypatch.setattr(offline, "resolve_checkpoint", resolve)
    monkeypatch.setattr(offline, "require_training_chat_binding", lambda *_: None)
    issues = offline.sft_offline_issues(**options(tmp_path, source="sft", dataset_path=None))
    assert any("local-missing" in msg for msg in issues)
    assert not any("smol-smoltalk" in msg for msg in issues)


def test_resume_without_repeating_local_dataset(tmp_path):
    from test_sft_trajectory import _prepare_run, _run, _updates

    argv, full, part = _prepare_run(tmp_path, False)
    reference = _run(argv, full)
    assert reference.returncode == 0, reference.stderr
    stopped = _run(argv, part, crash=True)
    assert stopped.returncode == 75, stopped.stderr
    resume = [arg for arg in argv if not arg.startswith(("--model-step=", "--sft-dataset-path="))]
    continued = _run([*resume, "--resume-step=1"], part)
    assert continued.returncode == 0, continued.stderr
    assert len(_updates(full)) == 2 and _updates(full) == _updates(part)
