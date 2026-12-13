"""Small checkpoint precision matrix through update, generation, and resume.

WSL: NANOCHAT_RUN_PRECISION_MATRIX=1 .venv/bin/python -m pytest -q tests/test_precision_matrix.py
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch


pytestmark = pytest.mark.skipif(
    os.environ.get("NANOCHAT_RUN_PRECISION_MATRIX") != "1",
    reason="opt-in process precision matrix; set NANOCHAT_RUN_PRECISION_MATRIX=1",
)

# The subprocess checks the actual model and optimizer math without paying for
# a separate Dynamo compilation in each fresh process.
if __name__ == "__main__":
    torch.compile = lambda model=None, **kwargs: (lambda fn: fn) if model is None else model

from nanochat.checkpoint_manager import (build_model, load_optimizer_checkpoint,
                                         save_checkpoint)
from nanochat.common import resolve_precision_policy
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer


def _source(root: Path) -> str:
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["Hi A, 你好。\n"] * 4), vocab_size=265)
    config = GPTConfig(sequence_len=32, vocab_size=tokenizer.get_vocab_size(),
                       n_layer=1, n_head=1, n_kv_head=1, n_embd=32,
                       window_pattern="L", embedding_precision="C", compute_dtype="float32")
    torch.manual_seed(177)
    model = GPT(config)
    model.init_weights()
    source = root / "source"
    save_checkpoint(source, 0, model.state_dict(), None,
                    {"model_config": asdict(config)}, tokenizer=tokenizer)
    return json.loads((source / "meta_000000.json").read_text(encoding="utf-8"))["checkpoint_id"]


def _worker_prepare(root: Path, variant: str, device: str, dtype: str) -> None:
    target = root / variant
    policy = resolve_precision_policy(device, dtype, strict_fp32=dtype == "float32")
    model, tokenizer, source_meta = build_model(
        root / "source", 0, torch.device(device), "eval",
        attention_backend="sdpa", precision_policy=policy,
    )
    model.train()
    optimizer = model.setup_optimizer(embedding_lr=0.001, unembedding_lr=0.001,
                                      matrix_lr=0.001, scalar_lr=0.001)
    metadata = {
        "model_config": asdict(model.config), "precision_policy": policy.as_dict(),
        "dataloader": {"states": [{"rank": 0, "config": {"rank": 0, "world_size": 1}}]},
        "source_checkpoint_id": source_meta["checkpoint_id"],
        "matrix_rng": {"cpu": torch.get_rng_state().tolist(),
                       "cuda": torch.cuda.get_rng_state(device).tolist()
                       if device.startswith("cuda") else None},
    }
    save_checkpoint(target, 0, model.state_dict(), optimizer.state_dict(), metadata,
                    tokenizer=tokenizer)


def _restore_rng(metadata: dict, device: str) -> None:
    state = metadata["matrix_rng"]
    torch.set_rng_state(torch.tensor(state["cpu"], dtype=torch.uint8))
    if device.startswith("cuda"):
        torch.cuda.set_rng_state(torch.tensor(state["cuda"], dtype=torch.uint8), device)


def _worker_train(directory: Path, start: int, finish: int, device: str, output: Path) -> None:
    model, tokenizer, meta = build_model(directory, start, torch.device(device), "train",
                                         attention_backend="sdpa")
    optimizer = model.setup_optimizer(embedding_lr=0.001, unembedding_lr=0.001,
                                      matrix_lr=0.001, scalar_lr=0.001)
    optimizer.load_state_dict(load_optimizer_checkpoint(directory, start, device))
    scaler = torch.amp.GradScaler("cuda") if meta["precision_policy"]["compute_dtype"] == "float16" else None
    if scaler is not None and meta.get("matrix_scaler"):
        scaler.load_state_dict(meta["matrix_scaler"])
    _restore_rng(meta, device)
    records = []
    for step in range(start + 1, finish + 1):
        model.train()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device=device)
        targets = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(ids, targets)
        assert torch.isfinite(loss), f"nonfinite {device} loss at step {step}"
        if scaler is None:
            loss.backward()
            assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters())
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters())
            scaler.step(optimizer)
            scaler.update()
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
        model.eval()
        prompt = tokenizer.render_for_completion({
            "messages": [{"role": "user", "content": "Hi"},
                         {"role": "assistant", "content": "A"}],
        })
        generated, _ = Engine(model, tokenizer).generate_batch(
            prompt, num_samples=1, max_tokens=2, temperature=0.0,
        )
        records.append({"step": step, "loss": float(loss.detach().cpu()),
                        "generated": generated[0]})
        metadata = {
            "model_config": asdict(model.config),
            "precision_policy": meta["precision_policy"],
            "dataloader": {"states": [{"rank": 0, "config": {"rank": 0, "world_size": 1}}]},
            "source_checkpoint_id": meta["source_checkpoint_id"],
            "matrix_rng": {"cpu": torch.get_rng_state().tolist(),
                           "cuda": torch.cuda.get_rng_state(device).tolist()
                           if device.startswith("cuda") else None},
            "matrix_scaler": scaler.state_dict() if scaler is not None else None,
        }
        save_checkpoint(directory, step, model.state_dict(), optimizer.state_dict(), metadata,
                        tokenizer=tokenizer)
    output.write_text(json.dumps(records), encoding="utf-8")


def _worker_main() -> None:
    kind, root_arg, variant, device, dtype, start, finish, output = sys.argv[1:]
    root = Path(root_arg)
    if kind == "prepare":
        _worker_prepare(root, variant, device, dtype)
    else:
        _worker_train(root / variant, int(start), int(finish), device, Path(output))


def _run_worker(root: Path, kind: str, variant: str, device: str, dtype: str,
                start: int = 0, finish: int = 0, output: Path | None = None) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    environment["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), kind, str(root), variant,
         device, dtype, str(start), str(finish), str(output or root / "unused.json")],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, timeout=150, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _assert_tree_equal(left, right) -> None:
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_tree_equal(a, b)
    else:
        assert left == right


def _check_variant(root: Path, label: str, device: str, dtype: str, source_id: str) -> list[dict]:
    _run_worker(root, "prepare", label, device, dtype)
    prepared = root / label
    source_meta = json.loads((prepared / "meta_000000.json").read_text(encoding="utf-8"))
    assert source_meta["source_checkpoint_id"] == source_id
    continuous, interrupted = root / f"{label}_continuous", root / f"{label}_interrupted"
    shutil.copytree(prepared, continuous)
    shutil.copytree(prepared, interrupted)
    _run_worker(root, "train", continuous.name, device, dtype, 0, 2,
                root / f"{label}_continuous.json")
    _run_worker(root, "train", interrupted.name, device, dtype, 0, 1,
                root / f"{label}_first.json")
    _run_worker(root, "train", interrupted.name, device, dtype, 1, 2,
                root / f"{label}_resumed.json")
    records = json.loads((root / f"{label}_continuous.json").read_text(encoding="utf-8"))
    split_records = (json.loads((root / f"{label}_first.json").read_text(encoding="utf-8"))
                     + json.loads((root / f"{label}_resumed.json").read_text(encoding="utf-8")))
    assert records == split_records
    for step in (1, 2):
        suffix = f"{step:06d}"
        for prefix, key in (("model", "model_state_dict"),
                            ("optim", "optimizer_state_dict")):
            name = (f"model_{suffix}.pt" if prefix == "model"
                    else f"optim_{suffix}_rank0.pt")
            left = torch.load(continuous / name, map_location="cpu", weights_only=True)[key]
            right = torch.load(interrupted / name, map_location="cpu", weights_only=True)[key]
            _assert_tree_equal(left, right)
        left_meta = json.loads((continuous / f"meta_{suffix}.json").read_text(encoding="utf-8"))
        right_meta = json.loads((interrupted / f"meta_{suffix}.json").read_text(encoding="utf-8"))
        assert left_meta["source_checkpoint_id"] == right_meta["source_checkpoint_id"] == source_id
        assert left_meta["tokenizer"]["sha256"] == right_meta["tokenizer"]["sha256"]
        assert left_meta["precision_policy"] == right_meta["precision_policy"]
        assert left_meta["matrix_rng"] == right_meta["matrix_rng"]
    return records


def test_cpu_fp32_loss_update_generation_and_process_resume(tmp_path):
    source_id = _source(tmp_path)
    records = _check_variant(tmp_path, "cpu_fp32", "cpu", "float32", source_id)
    assert len(records) == 2 and all(record["loss"] > 0 for record in records)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp32_bf16_loss_update_generation_and_process_resume(tmp_path):
    source_id = _source(tmp_path)
    fp32 = _check_variant(tmp_path, "cuda_fp32", "cuda:0", "float32", source_id)
    bf16 = _check_variant(tmp_path, "cuda_bf16", "cuda:0", "bfloat16", source_id)
    assert all(abs(a["loss"] - b["loss"]) < 0.2 for a, b in zip(fp32, bf16, strict=True))
    fp32_meta = json.loads((tmp_path / "cuda_fp32" / "meta_000000.json").read_text(encoding="utf-8"))
    bf16_meta = json.loads((tmp_path / "cuda_bf16" / "meta_000000.json").read_text(encoding="utf-8"))
    assert fp32_meta["tokenizer"]["sha256"] == bf16_meta["tokenizer"]["sha256"]


if __name__ == "__main__":
    _worker_main()
