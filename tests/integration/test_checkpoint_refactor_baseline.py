"""Fixed-input checkpoint baselines for storage and metadata refactors."""

import copy
import errno
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist

from nanochat.data_loaders.dataloader import (
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime import checkpoint_metadata
from nanochat.runtime import checkpoint_manager as checkpoints
from nanochat.runtime.parallelism import apply_fsdp2
from nanochat.runtime.schedules import apply_lr_multiplier, warmup_decay_multiplier
from nanochat.runtime.training_contract import build_training_contract


class IntegerTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend, *map(int, doc.split())] for doc in documents]


def _tiny_model():
    torch.manual_seed(42)
    model = GPT(
        GPTConfig(sequence_len=8, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=16)
    )
    model.init_weights()
    return model


def _metadata(model, step, **fields):
    return {
        "model_config": checkpoint_metadata.serialize_gpt_config(model.config),
        "parent_checkpoint": None,
        "conversion_method": "fresh_init",
        "tokenizer_fingerprint": "sha256:" + "a" * 64,
        "step": step,
        **fields,
    }


def _assert_identical(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("failing_artifact", ["optimizer", "metadata"])
def test_numeric_checkpoint_retries_after_handled_write_failure(tmp_path, monkeypatch, failing_artifact):
    model = _tiny_model()
    state = model.state_dict()
    checkpoints.save_checkpoint(tmp_path, 1, state, {}, _metadata(model, 1))

    with monkeypatch.context() as failure:
        write_weights = checkpoints.atomic_torch_save

        def disk_full(*args, **kwargs):
            raise OSError(errno.ENOSPC, "injected disk-full error")

        def fail_optimizer(payload, path, **kwargs):
            if Path(path).name.startswith("optim_"):
                disk_full()
            return write_weights(payload, path, **kwargs)

        if failing_artifact == "optimizer":
            failure.setattr(checkpoints, "atomic_torch_save", fail_optimizer)
        else:
            failure.setattr(checkpoints, "atomic_json_dump", disk_full)
        with pytest.raises(RuntimeError, match="disk-full"):
            checkpoints.save_checkpoint(tmp_path, 2, state, {}, _metadata(model, 2))

    assert checkpoints.find_last_step(tmp_path) == 1
    assert not list(tmp_path.glob("*000002*"))
    checkpoints.save_checkpoint(tmp_path, 2, state, {}, _metadata(model, 2))
    restored, _, _ = checkpoints.load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)
    _assert_identical(restored, state)


def test_numeric_checkpoint_resume_matches_fixed_input_training(tmp_path):
    shard = tmp_path / "shard_00000.parquet"
    pq.write_table(
        pa.table({"text": ["1 2 3", "4 5 6 7", "8 9", "10 11 12", "13 14 15 16"]}),
        shard,
        row_group_size=2,
    )
    checkpoint_dir = tmp_path / "numeric"
    total_steps, save_at = 4, 2
    configuration = {"seed": 42, "total_steps": total_steps, "sequence_len": 8}
    contract = build_training_contract("base_train", configuration)

    def make_optimizer(model):
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def train(model, optimizer, start, stop, resume=None):
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            IntegerTokenizer(),
            B=1,
            T=8,
            split="train",
            device="cpu",
            tokenizer_batch_size=2,
            buffer_size=2,
            parquet_paths=[str(shard)],
            parquet_path_weights=[1],
            data_order_seed=42,
            resume_state_dict=resume,
        )
        trace = []
        try:
            for step in range(start, stop):
                x, y, cursor = next(loader)
                rates = apply_lr_multiplier(
                    optimizer.param_groups,
                    warmup_decay_multiplier(step, total_steps, 0.5, 0.25, 0.1),
                )
                loss = model(x, y)
                loss.backward()
                gradients = {
                    name: param.grad.clone()
                    for name, param in model.named_parameters()
                    if param.grad is not None
                }
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                trace.append(
                    {
                        "inputs": x.clone(),
                        "targets": y.clone(),
                        "loss": loss.detach(),
                        "lr": rates,
                        "gradients": gradients,
                        "cursor": copy.deepcopy(cursor),
                    }
                )
        finally:
            loader.close()
        return trace

    continuous = _tiny_model()
    continuous_optimizer = make_optimizer(continuous)
    expected = train(continuous, continuous_optimizer, 0, total_steps)

    interrupted = _tiny_model()
    interrupted_optimizer = make_optimizer(interrupted)
    before = train(interrupted, interrupted_optimizer, 0, save_at)
    checkpoints.save_checkpoint(
        checkpoint_dir,
        save_at,
        interrupted.state_dict(),
        interrupted_optimizer.state_dict(),
        _metadata(
            interrupted,
            save_at,
            phase="base_train",
            training_contract=contract,
            dataloader_state_dict=before[-1]["cursor"],
        ),
    )
    weights, optimizer_state, meta = checkpoints.load_checkpoint(
        checkpoint_dir, save_at, "cpu", load_optimizer=True
    )
    assert meta["training_contract"] == contract
    assert meta["tokenizer_fingerprint"] == "sha256:" + "a" * 64
    assert meta["step"] == save_at
    assert meta["dataloader_state_dict"] == json.loads(json.dumps(before[-1]["cursor"]))

    restored = _tiny_model()
    restored.load_state_dict(weights, strict=True)
    restored_optimizer = make_optimizer(restored)
    checkpoints.restore_optimizer_state(restored_optimizer, optimizer_state)
    after = train(restored, restored_optimizer, save_at, total_steps, meta["dataloader_state_dict"])

    for actual_step, expected_step in zip(before + after, expected, strict=True):
        assert actual_step["cursor"] == expected_step["cursor"]
        assert actual_step["lr"] == expected_step["lr"]
        for name in ("inputs", "targets", "loss", "gradients"):
            _assert_identical(actual_step[name], expected_step[name])
    _assert_identical(restored.state_dict(), continuous.state_dict())
    actual_optimizer = restored_optimizer.state_dict()
    expected_optimizer = continuous_optimizer.state_dict()
    assert actual_optimizer["param_groups"] == expected_optimizer["param_groups"]
    _assert_identical(actual_optimizer["state"], expected_optimizer["state"])


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_fsdp2_dcp_materializes_the_same_named_tensors(tmp_path):
    if dist.is_initialized():
        pytest.skip("test needs its own isolated single-rank process group")
    checkpoint_dir = tmp_path / "dcp"
    model = _tiny_model()
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    metadata = _metadata(model, 1)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    try:
        apply_fsdp2(
            model,
            device_type="cpu",
            world_size=1,
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            embedding_dtype=torch.float32,
        )
        checkpoints.save_distributed_checkpoint(checkpoint_dir, 1, model, None, metadata)
    finally:
        dist.destroy_process_group()

    result = checkpoints.materialize_distributed_model_checkpoint(checkpoint_dir, 1)
    assert not result["reused"]
    materialized, optimizer, meta = checkpoints.load_checkpoint(checkpoint_dir, 1, "cpu")
    assert optimizer is None
    assert meta["model_config"] == metadata["model_config"]
    assert (
        meta["materialized_from_distributed_checkpoint"]
        == Path(checkpoints.distributed_checkpoint_path(checkpoint_dir, 1)).name
    )
    _assert_identical(materialized, expected)
    assert checkpoints.materialize_distributed_model_checkpoint(checkpoint_dir, 1)["reused"]


@pytest.mark.parametrize("phase", ["chat_dpo", "chat_rl"])
def test_metadata_rejects_inconsistent_optimizer_cursors(phase):
    metadata = {
        "parent_checkpoint": None,
        "conversion_method": phase,
        "phase": phase,
        "step": 3,
        "completed_updates": 3,
        "loop_state": {"completed_updates": 2},
    }
    with pytest.raises(ValueError, match="optimizer update cursors disagree"):
        checkpoint_metadata.normalize_checkpoint_metadata(metadata)


def test_numeric_checkpoint_requires_authenticated_artifacts(tmp_path):
    model = _tiny_model()
    checkpoints.save_checkpoint(tmp_path, 1, model.state_dict(), None, _metadata(model, 1))
    meta_path = tmp_path / "meta_000001.json"
    saved = json.loads(meta_path.read_text())
    del saved["checkpoint_artifacts"]
    meta_path.write_text(json.dumps(saved))

    with pytest.raises(ValueError, match="artifact contract must be an object"):
        checkpoints.load_checkpoint(tmp_path, 1, "cpu")
    with pytest.raises(FileNotFoundError):
        checkpoints.find_last_step(tmp_path)
