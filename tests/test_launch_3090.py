"""Check the standalone cloud experiment, including its real shell and failure boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from scripts import launch_text
from scripts.mid_train import compile_plan


def test_plan_from_shell(tmp_path):
    script = Path(__file__).resolve().parents[1] / "runs" / "3090.sh"
    result = subprocess.run(
        ["bash", str(script), "--plan", "--base-steps=32", "--mid-steps=4", "--sft-steps=10",
         "--run-dir", str(tmp_path / "new run"), "--dpo", "pref-train", "pref-val", "4"],
        env=os.environ | {"NANOCHAT_TRAIN_PYTHON": sys.executable, "CUDA_VISIBLE_DEVICES": ""},
        cwd=tmp_path, text=True, capture_output=True, check=True, timeout=90,
    )
    plan = json.loads(result.stdout)
    assert not (tmp_path / "new run").exists()
    stages = plan["stages"]
    assert [s["mode"] for s in stages] == [
        "tokenizer", "base", "sft", "cold_start", "distill", "joint", "agent", "dpo"]
    assert stages[1]["steps"] == 32 and stages[2]["steps"] == 10
    assert "--depth=6" in stages[1]["args"] and "--model-type=dense" in stages[1]["args"]
    assert stages[4]["qwen4_teacher"]["manifest"]["train"]["count"] > 0
    assert all(gate["min_accuracy"] > 0 for gate in plan["evaluations"])
    mid = compile_plan(plan["mid_training"], tmp_path)["stages"]
    assert len(mid) == 7 and all(stage["steps"] == 4 for stage in mid)
    for s in stages[1:] + mid:
        assert s.get("processes", 1) == 1
        assert {"--gpu-model=3090", "--attention-backend=sdpa", "--cuda-graph=off",
                "--compute-dtype=bfloat16"} <= set(s["args"])


def test_cloud_requires_matching_device_before_writes(monkeypatch):
    for env in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "NVIDIA GeForce RTX 3090")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 6))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(ValueError, match="BF16"):
        launch_text.choose_device("3090", "auto", live=True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(launch_text, "probe_gqa", lambda _: 1)
    assert launch_text.choose_device("3090", "auto", live=True) == "3090"
    with pytest.raises(ValueError):
        launch_text.choose_device("3090", "4090", live=True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 9))
    with pytest.raises(ValueError, match="expected SM"):
        launch_text.choose_device("3090", "auto", live=True)


def test_gqa_preflight_detects_mask_loss(monkeypatch):
    state = torch.get_rng_state()
    launch_text.probe_gqa("cpu")
    assert torch.equal(state, torch.get_rng_state())
    original = torch.nn.functional.scaled_dot_product_attention
    def unmasked(q, k, v, **kwargs):
        return original(q, k, v, enable_gqa=True)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", unmasked)
    with pytest.raises(ValueError, match="Invalid BF16"):
        launch_text.probe_gqa("cpu")


@pytest.mark.parametrize("which", [0, 1, 2])
def test_gqa_probe_detects_each_disconnected_gradient(which, monkeypatch):
    original = torch.nn.functional.scaled_dot_product_attention

    def disconnect(*tensors, **kwargs):
        values = list(tensors)
        x = values[which]
        values[which] = x.detach() + x * 0
        return original(*values, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", disconnect)
    with pytest.raises(ValueError, match="Invalid BF16"):
        launch_text.probe_gqa("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GQA preflight")
def test_gqa_cuda():
    launch_text.probe_gqa("cuda")


def test_exact_view_reaches_trainer_or_fails_closed(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.text_inventory import verify_view

    monkeypatch.chdir(tmp_path)
    spec = {"stages": [{"mode": "base", "args": ["--dataset-path=data/base"]}], "run_dir": "never",
            "mid_training": {"stages": []}}
    for name, column in (("base", "text"), ("dialogue", "turns")):
        for split in ("train", "val"):
            path = tmp_path / "data" / name / split
            path.mkdir(parents=True)
            value = split + name if name == "base" else [split + name, "ok"]
            pq.write_table(pa.table({column: [value, value]}), path / "a.parquet")
    monkeypatch.setattr(launch_text, "build_plan", lambda *a: spec)
    monkeypatch.setattr(launch_text, "choose_device", lambda *a, **kw: "3090")
    monkeypatch.setattr(launch_text, "check_inputs", lambda s: [{"messages": "dev"}])
    calls = []
    monkeypatch.setattr(launch_text.training_cycle, "run_cycle", lambda plan, *a: calls.append(plan))
    launch_text.main(["3090", "--run", "--exact-view"])
    view = calls[0]["parquet_view"]
    verify_view(Path(view["directory"]), view)
    assert view["stats"]["base/train"]["kept"] == 1
    assert view["directory"] in spec["stages"][0]["args"][0]
    with pytest.raises(SystemExit):
        launch_text.main(["3090", "--exact-view", "--plan"])
    assert len(calls) == 1


def test_held_out_includes_repair_teacher_and_mid(tmp_path, monkeypatch):
    from nanochat.training_routes.admission import prompt_key, questions
    from scripts import prepare_exact_view, text_inventory
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    spec = json.loads(Path("runs/formal_cycle.json").read_bytes())
    # The seven-stage schedule ships without the private MID corpus. Keep all
    # replay/task aliases and exercise the actual split audit with isolated files.
    mid = json.loads(Path(spec["mid_training"]).read_bytes())
    def fixture(path):
        target = tmp_path / Path(path).name
        target.write_text(json.dumps({"text": f"unique MID document {target.stem}"}) + "\n")
        return str(target)

    for key in ("replay", "replay_validation"):
        mid[key] = fixture(mid[key])
    for stage in mid["stages"]:
        for key in ("train", "validation"):
            stage[key] = fixture(stage[key])
        stage["tasks"] = {name: fixture(path) for name, path in stage["tasks"].items()}
    spec["mid_training"] = mid
    spec["stages"].append({"mode": "distill", "args": [
        "--train=data/teachers/qwen4_35b_a3b/train.jsonl",
        "--validation=data/teachers/qwen4_35b_a3b/validation.jsonl"]})
    cases = launch_text.check_inputs(spec, check_parquet=False)
    keys = {key for case in cases for key in questions(case["messages"])}
    for path in [mid["replay_validation"], *(stage["validation"] for stage in mid["stages"])]:
        assert prompt_key(json.loads(Path(path).read_bytes())["text"]) in keys
    for path in ("data/repair/dev.jsonl", "data/repair/validation.jsonl",
                 "data/formal/index-validation.jsonl", "data/teachers/qwen4_35b_a3b/validation.jsonl"):
        row = json.loads(Path(path).read_text(encoding="utf8").splitlines()[0])
        assert set(questions(row.get("prompt", row.get("messages", row.get("text"))))) <= keys
    dev = json.loads(Path("data/repair/dev.jsonl").read_text(encoding="utf8").splitlines()[0])["prompt"]
    assert prompt_key(dev) in keys
    for name in ("base", "dialogue"):
        for split in ("train", "val"):
            path = tmp_path / "data" / name / split
            path.mkdir(parents=True)
            row = {"text": [dev if split == "train" else "safe"]} if name == "base" else {"turns": [["ok", "a"]]}
            pq.write_table(pa.table(row), path / "a.parquet")
    for prepare in (prepare_exact_view.prepare_exact_view, text_inventory.prepare_view):
        with pytest.raises(ValueError, match="Development prompt"):
            prepare(tmp_path / "data", tmp_path / "cache", cases)
