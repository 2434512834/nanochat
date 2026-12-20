"""CPU contract tests for Qwen paths, without importing HF packages."""
import json
from pathlib import Path

import pytest
import torch

from nanochat.checkpoint_manager import build_model, load_model_from_dir
from nanochat import qwen_runtime as runtime


def test_rank_windows_wrap_without_overlap():
    workers = runtime.Workers(torch.device("cpu"))
    workers.size = 3
    for step in range(9):
        windows = []
        for rank in range(3):
            workers.rank = rank
            windows.extend(workers.indices(step, 7, 2))
        assert windows == [(step*6+i)%7 for i in range(6)]


def test_qwen_selection(tmp_path, monkeypatch):
    for step in (2, 10):
        path = tmp_path/f"step-{step}"
        path.mkdir()
        (path/"config.json").write_text(json.dumps({"model_type":"qwen3"}))
        (path/"model.safetensors").write_bytes(b"fixture")
        (path/"tokenizer.json").write_text("{}")
    (tmp_path/"step-11").mkdir()
    monkeypatch.setattr(runtime, "load_qwen", lambda path, *args: path)
    assert load_model_from_dir(tmp_path, "cpu", "eval") == tmp_path/"step-10"
    assert build_model(tmp_path, 2, "cpu", "train") == tmp_path/"step-2"
    assert runtime.resolve_qwen(tmp_path, 11) is None
    (tmp_path/"meta_000002.json").write_text("{}")
    assert runtime.resolve_qwen(tmp_path, 2) is None


def test_qwen_ckpt_rng_and_reject_topology_change(tmp_path):
    class Fake:
        def save_pretrained(self, directory):
            (Path(directory)/"config.json").write_text("{}")

    workers = runtime.Workers(torch.device("cpu"))
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
    workers.save(tmp_path, Fake(), Fake(), opt, step=1, mode="bf16", model="tiny")
    state = runtime.training_state(tmp_path/"step-1")
    expected = torch.rand(3)
    workers.restore(state, opt)
    assert torch.equal(expected, torch.rand(3))
    with pytest.raises(FileExistsError):
        workers.save(tmp_path, Fake(), Fake(), opt, step=1)
    workers.size = 2
    with pytest.raises(ValueError, match="world size"):
        workers.restore(state, opt)


def test_incomplete_save_not_published(tmp_path):
    class Broken:
        def save_pretrained(self, directory):
            raise OSError("no space")
    with pytest.raises(OSError, match="no space"):
        runtime.Workers(torch.device("cpu")).save(tmp_path, Broken(), None, None, step=3)
    assert list(tmp_path.iterdir()) == []
