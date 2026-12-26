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
import pytest
import torch


def manifest(root, rows):
    path = root / "samples.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def config(name, task):
    return Path(__file__).resolve().parents[1] / "configs" / "multimodal" / name / (task + ".json")


def pictures(root):
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    rows = []
    for letter, color in zip("AB", ["red", "blue"], strict=True):
        canvas = image.new("RGB", (28, 32), color)
        draw.Draw(canvas).text((8, 8), letter, fill="white")
        canvas.save(root / f"{letter}.png")
        rows.append({"image": letter + ".png", "label": letter})
    return rows


def charts(root):
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    rows = []
    for i, (left, right) in enumerate(((22, 10), (10, 22))):
        canvas = image.new("RGB", (32, 32), "white")
        pen = draw.Draw(canvas)
        pen.line([(2, 2), (2, 28), (30, 28)], fill="black")
        pen.rectangle((6, 27 - left, 13, 27), fill="green")
        pen.rectangle((18, 27 - right, 25, 27), fill="blue")
        name = f"bars-{i}.png"
        canvas.save(root / name)
        rows.append({"image": name, "question": "哪侧柱子更高？", "label": "左" if left > right else "右"})
    return rows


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


def movies(root):
    av = pytest.importorskip("av")
    pytest.importorskip("PIL.Image")
    rows = []
    for label, start in [("变亮", 0), ("变暗", 210)]:
        name = f"{start}.mp4"
        with av.open(str(root / name), "w") as output:
            stream = output.add_stream("mpeg4", rate=10)
            stream.codec_context.width, stream.codec_context.height = 32, 24
            stream.codec_context.pix_fmt = "yuv420p"
            for i in range(4):
                pixels = np.full((24, 32, 3), abs(start - 70 * i), dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                output.mux(stream.encode(frame))
            output.mux(stream.encode())
        rows.append({"video": name, "label": label})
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
    assert all(item["step"] == 2 for item in state["optimizer"]["state"].values())
    report = run("evaluate", "--checkpoint", path)
    assert report["train_media_overlap"] == report["count"] == len(rows)
    assert 0 <= report["accuracy"] <= 1
    if task in ("ocr", "asr"):
        assert math.isfinite(report["cer"]) and report["cer"] >= 0
    manifest(root, [{k: v for k, v in r.items() if k != "label"} for r in rows])
    assert run("infer", "--checkpoint", path)["predictions"] == report["predictions"]
    if device == "cuda":
        summary["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
    print(
        json.dumps(
            dict(summary, device=device, task=task, predictions=report["predictions"]), ensure_ascii=False
        )
    )
