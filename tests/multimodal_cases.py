"""Small real file fixtures and command-line round trips for local media models."""

import json
import math
import os
import runpy
import sys
import wave
from importlib import import_module
from pathlib import Path

import numpy as np
import torch


def manifest(root, rows):
    path = root / "samples.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def config(name, task):
    return Path(__file__).resolve().parents[1] / "configs" / "multimodal" / name / (task + ".json")


def waves(root):
    rows = []
    for label, hz in [("低", 220), ("高", 1320)]:
        x = (np.sin(np.arange(4000) * (2 * np.pi * hz / 8000)) * 20000).astype("<i2")
        name = f"{hz}.wav"
        with wave.open(str(root / name), "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", "NONE"))
            f.writeframes(x.tobytes())
        rows.append({"audio": name, "label": label})
    return rows


def roundtrip(root, name, task, rows, monkeypatch, capsys):
    device = os.environ.get("NANOCHAT_MEDIA_DEVICE", "cpu")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    data = manifest(root, rows)
    path = root / "model.pt"
    module = "nanochat.multimodal." + name
    spec = import_module(module + ".data").SPEC
    from nanochat.multimodal.runner import restore

    def run(command, *args):
        monkeypatch.setattr(
            sys, "argv", [module, command, "--data", str(data), "--device", device, *map(str, args)]
        )
        runpy.run_module(module, run_name="__main__")
        return json.loads(capsys.readouterr().out.splitlines()[-1])

    before = torch.get_rng_state()
    summary = run("train", "--config", config(name, task), "--out", path)
    assert torch.equal(before, torch.get_rng_state())
    assert summary["step"] == 2
    for key in ("loss", "grad_norm", "update_norm"):
        assert math.isfinite(summary[key]) and summary[key] > 0
    _, state = restore(spec, path)
    assert state["optimizer"]["state"]
    steps = [item["step"] for item in state["optimizer"]["state"].values() if "step" in item]
    assert steps and all(step == 2 for step in steps)
    report = run("evaluate", "--checkpoint", path)
    assert report["train_media_overlap"] == report["count"] == len(rows)
    assert 0 <= report["accuracy"] <= 1
    if task == "asr":
        assert math.isfinite(report["cer"]) and report["cer"] >= 0
    manifest(root, [{k: v for k, v in r.items() if k != "label"} for r in rows])
    assert run("infer", "--checkpoint", path)["predictions"] == report["predictions"]
    manifest(root, rows)
    resumed = run("train", "--config", config(name, task), "--out", root / "resumed.pt", "--resume", path)
    assert resumed["step"] == 2 * summary["step"]
    if device == "cuda":
        summary["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
    print(
        json.dumps(
            dict(summary, device=device, task=task, predictions=report["predictions"]), ensure_ascii=False
        )
    )
