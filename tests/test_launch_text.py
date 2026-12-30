"""Offline contracts for the text launchers. No real training in these tests."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from scripts import launch_text
from scripts.mid_train import ORDER, compile_plan

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("entry,family", [
    ("a100a800", "a100"), ("a100a800", "a800"), ("3090", "3090"),
    ("4060_full", "rtx"), ("4060", "rtx"),
])
def test_shell_ablation_does_not_start_default_training(entry, family, tmp_path):
    runner = tmp_path / "show-args"
    runner.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    runner.chmod(0o755)
    env = os.environ | {"NANOCHAT_TRAIN_PYTHON": str(runner), "NANOCHAT_4060_PROFILE": "formal"}
    args = ["ablation", "my grid.json", "--output", "experiment dir", "--estimate"]
    script = str(ROOT / "runs" / (entry + ".sh"))
    card = [family] if entry == "a100a800" else []
    result = subprocess.run(["bash", script, *card, *args], env=env, cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ["-m", "scripts.launch_text", family, *args]
    if entry == "4060":
        typo = subprocess.run(["bash", script, "abltion"], env=env, cwd=tmp_path,
                              capture_output=True, text=True)
        assert typo.returncode == 2 and "Unknown command" in typo.stderr


@pytest.mark.parametrize("gpu", ["a100", "a800"])
def test_shared_ampere_shell_dispatch(gpu, tmp_path):
    runner = tmp_path / "show-args"
    runner.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    runner.chmod(0o755)
    script = ROOT / "runs" / "a100a800.sh"
    env = os.environ | {"NANOCHAT_TRAIN_PYTHON": str(runner)}
    result = subprocess.run(["bash", str(script), gpu, "--plan"], env=env,
                            capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ["-m", "scripts.launch_text", gpu, "--plan"]
    invalid = subprocess.run(["bash", str(script), "h100"], env=env,
                             capture_output=True, text=True)
    assert invalid.returncode == 2


@pytest.mark.parametrize("family,gpu", [("rtx", "4060"), ("3090", "3090"), ("a100", "a100"), ("a800", "a800")])
def test_ablation_launcher_binds_gpu_before_execution(family, gpu, tmp_path, capsys):
    output = tmp_path / "grid"
    args = [family, "ablation", "runs/gate_ablation.json", "--output", str(output)]
    launch_text.main(args)
    jobs = json.loads(capsys.readouterr().out)
    assert len(jobs) == 18 and not output.exists()
    for command in jobs.values():
        assert f"--gpu-model={gpu}" in command and "--device-type=cuda" in command
    with pytest.raises(SystemExit):
        launch_text.main([*args, "--workers=2", "--execute"])
    assert not output.exists()


def test_gpu_profile_names_match_across_grid_and_curriculum(tmp_path, capsys):
    spec = json.loads((ROOT / "runs/gate_ablation.json").read_bytes())
    path = tmp_path / "grid.json"
    args = ["rtx", "ablation", str(path), "--output", str(tmp_path / "out")]
    spec["base"]["gpu-model"] = "RTX 4060 Ti"
    path.write_text(json.dumps(spec))
    launch_text.main(args)
    assert all("--gpu-model=4060" in job for job in json.loads(capsys.readouterr().out).values())
    for invalid in (3090, "A800"):
        spec["base"]["gpu-model"] = invalid
        path.write_text(json.dumps(spec))
        with pytest.raises(SystemExit):
            launch_text.main(args)
    assert not (tmp_path / "out").exists()


def test_missing_teacher_requires_explicit_choice(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launch_text, "PACK", tmp_path)
    with pytest.raises(SystemExit):
        launch_text.main(["a800", "--plan"])
    assert "Missing teacher manifest" in capsys.readouterr().err
    launch_text.main(["a800", "--plan", "--no-teacher"])
    plan = json.loads(capsys.readouterr().out)
    assert not any("qwen4_teacher" in s for s in plan["stages"])


@pytest.mark.parametrize("backend", [None, "standard", "torch"])
def test_dsa_frozen_plan_preserves_even_an_omitted_backend(tmp_path, capsys, backend):
    argv = ["a800", "--plan", "--no-teacher", "--run-dir", str(tmp_path)]
    launch_text.main(argv)
    frozen = json.loads(capsys.readouterr().out)
    flags = frozen["stages"][1]["args"]
    index = flags.index("--full-sequence-backend=torch")
    if backend is None:
        flags.pop(index)
    else:
        flags[index] = f"--full-sequence-backend={backend}"
    (tmp_path / "plan.json").write_text(json.dumps(frozen))
    launch_text.main(argv)
    assert json.loads(capsys.readouterr().out) == frozen


def test_stage_promotion_override_is_bound_to_plan(tmp_path, capsys):
    path = tmp_path / "policy.json"
    rules = {"base": dict(metric="val_bpb", op="max", value=1.5)}
    path.write_text(json.dumps(rules))
    launch_text.main(["a800", "--no-teacher", "--plan", "--stage-promotion", str(path)])
    assert json.loads(capsys.readouterr().out)["stage_promotion"] == rules
    path.write_text('{"base": {}, "base": {}}')
    with pytest.raises(SystemExit):
        launch_text.main(["a800", "--no-teacher", "--plan", "--stage-promotion", str(path)])


@pytest.mark.parametrize("entry,gpu", [
    ("4060_full", "4060"), ("4060_full", "4090"), ("4060_full", "5090"),
    ("a100a800", "a100"), ("a100a800", "a800"),
])
def test_shell_plan(tmp_path, entry, gpu):
    directory = tmp_path / "a run"
    result = subprocess.run(
        ["bash", str(ROOT / "runs" / (entry + ".sh")), *([gpu] if entry == "a100a800" else []),
         "--plan", "--run-dir", str(directory),
         "--gpu-model", gpu, "--distill", "training file", "val", "8",
         "--dpo", "chosen", "other", "4"],
        cwd=tmp_path, capture_output=True, check=True, text=True, timeout=90,
        env=os.environ | {"NANOCHAT_TRAIN_PYTHON": sys.executable, "CUDA_VISIBLE_DEVICES": ""},
    )
    spec = json.loads(result.stdout)
    assert spec["run_dir"] == str(directory) and not directory.exists()
    assert "strict_policy" in spec and "self_improve" in spec
    assert all(g["min_accuracy"] > 0 for g in spec["evaluations"])
    mid = compile_plan(spec["mid_training"], tmp_path)["stages"]
    assert tuple(s["name"] for s in mid) == ORDER
    assert "--extend-context-to" in mid[-2]["args"]
    modes = [s["mode"] for s in spec["stages"]]
    assert set(spec["stage_promotion"]) == ({"base", "cpt", "indexer"} if "indexer" in modes else {"base", "cpt"})
    sft = spec["stages"][modes.index("sft")]["args"]
    assert not any(arg.startswith(("--isolate-conversations", "--reset-conversation-positions")) for arg in sft)
    assert modes == ["tokenizer", "base"] + (["indexer"] if gpu.startswith("a") else []) + [
        "sft", "cold_start", "distill", "joint", "agent", "dpo"]
    for s in spec["stages"][1:] + mid:
        assert s.get("processes", 1) == 1
        assert "--parallel=data" not in s.get("args", [])
        if s["mode"] == "indexer":
            assert "args" not in s and s["device"] == "cuda"
            continue
        backend = "fa2" if gpu in ("4060", "4090") else "sdpa"
        for arg in ("--compute-dtype=bfloat16", f"--attention-backend={backend}",
                    "--cuda-graph=off", "--gpu-model=" + gpu):
            assert s["args"].count(arg) == 1
    base = spec["stages"][1]["args"]
    assert ("--weight-decay=0" in base) == (entry == "4060_full")
    if entry == "4060_full":
        assert "--eval-tokens=8192" in spec["stages"][modes.index("sft")]["args"]
    if entry != "4060_full":
        for mode, expected in (("base", 128), ("sft", 64)):
            args = spec["stages"][modes.index(mode)]["args"]
            batch = dict(arg.split("=", 1) for arg in args if "=" in arg)
            assert int(batch["--device-batch-size"]) == 1
            assert int(batch["--total-batch-size"]) == expected * int(batch["--max-seq-len"])
    assert "--compile-projection=off" in base and "--compile-rmsnorm=off" in base
    assert "--train=training file" in spec["stages"][modes.index("distill")]["args"]


@pytest.mark.parametrize("args", [
    ["a100", "--gpu-model", "a800"], ["rtx", "--gpu-model", "3090"],
    ["rtx", "--processes", "2"], ["a800", "--processes", "8"], ["a100", "--processes", "2"],
    ["a100", "--dpo", "train", "val", "0"], ["rtx", "--run", "--plan"],
    ["a100", "--backbone=gqa-4", "--full-sequence-backend=torch"],
    ["a800", "--backbone=plain", "--full-sequence-backend=torch"],
    ["3090", "--full-sequence-backend=standard"], ["rtx", "--full-sequence-backend=torch"],
])
def test_reject_invalid_plan(args, monkeypatch):
    monkeypatch.setattr(launch_text.training_cycle, "run_cycle", lambda *x: pytest.fail("started training"))
    with pytest.raises(SystemExit) as exc:
        launch_text.main([*args, "--plan"])
    assert exc.value.code == 2


def test_gpu_requires_one_card(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: ["NVIDIA A100-SXM4-80GB", "NVIDIA A800"][i])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 0))
    with pytest.raises(ValueError):
        launch_text.choose_device("a100", "auto", live=True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert launch_text.choose_device("a100", "auto", live=True) == "a100"
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError):
        launch_text.choose_device("a100", "auto", live=True)


@pytest.mark.parametrize("entry", ["a100", "a800"])
@pytest.mark.parametrize("mask,expected", [(None, "0"), ("3,1", "3"), ("GPU-abc", "GPU-abc"), ("", "")])
def test_single_gpu_shell_mask(tmp_path, entry, mask, expected):
    runner = tmp_path / "show-device"
    runner.write_text('#!/usr/bin/env bash\nprintf "%s" "$CUDA_VISIBLE_DEVICES"\n')
    runner.chmod(0o755)
    env = os.environ | {"NANOCHAT_TRAIN_PYTHON": str(runner)}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if mask is not None:
        env["CUDA_VISIBLE_DEVICES"] = mask
    result = subprocess.run(["bash", str(ROOT / "runs" / "a100a800.sh"), entry],
                            env=env, capture_output=True, text=True, check=True)
    assert result.stdout == expected


def test_dispatch_and_propagate_rejection(monkeypatch):
    from scripts import text_inventory
    calls = []
    monkeypatch.setattr(launch_text, "check_inputs", lambda spec: calls.append("check") or [])
    monkeypatch.setattr(text_inventory, "prepare_view",
                        lambda *a: (Path("fixture"), {"stats": {}, "inventory_digest": "a" * 64}))
    monkeypatch.setattr(launch_text, "choose_device", lambda *a, **kw: "4090")
    for key in ("NANOCHAT_TRAIN_ATTENTION_BACKEND", "NANOCHAT_INFER_ATTENTION_BACKEND"):
        monkeypatch.setenv(key, "auto")
    monkeypatch.delenv("NANOCHAT_ATTENTION_BACKEND", raising=False)

    def reject(spec, run_native, evaluate, rejected):
        assert spec["parquet_view"]["inventory_digest"] == "a" * 64
        assert os.environ["NANOCHAT_ATTENTION_BACKEND"] == "fa2"
        assert run_native is launch_text.run_pipeline
        assert evaluate is launch_text.evaluate_dev
        calls.append("cycle")
        raise rejected("validation")

    monkeypatch.setattr(launch_text.training_cycle, "run_cycle", reject)
    launch_text.main(["rtx"])
    with pytest.raises(launch_text.GateRejected):
        launch_text.main(["rtx", "--run"])
    assert calls == ["check", "check", "cycle"]
    assert "NANOCHAT_ATTENTION_BACKEND" not in os.environ
    assert os.environ["NANOCHAT_TRAIN_ATTENTION_BACKEND"] == "auto"
    assert os.environ["NANOCHAT_INFER_ATTENTION_BACKEND"] == "auto"
