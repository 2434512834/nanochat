"""Fault injection against isolated checkpoint directories only."""

import errno
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pytest
import tiktoken
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat import checkpoint_manager
from nanochat.gpt import GPTConfig
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN


def _tokenizer():
    ranks = {bytes([byte]): byte for byte in range(256)}
    specials = {name: 256 + index for index, name in enumerate(SPECIAL_TOKENS)}
    encoding = tiktoken.Encoding(
        "checkpoint-fault-test", pat_str=SPLIT_PATTERN,
        mergeable_ranks=ranks, special_tokens=specials,
    )
    return RustBPETokenizer(encoding, "<|bos|>")


def _metadata(tokenizer, world_size):
    config = GPTConfig(sequence_len=8, vocab_size=tokenizer.get_vocab_size(),
                       n_layer=1, n_head=1, n_kv_head=1, n_embd=32,
                       window_pattern="L")
    return {
        "model_config": asdict(config),
        "dataloader": {"states": [
            {"config": {"rank": rank, "world_size": world_size}, "cursor": rank}
            for rank in range(world_size)
        ]},
    }


def _save(directory, step, tokenizer, *, rank=0, world_size=1):
    checkpoint_manager.save_checkpoint(
        directory, step, {"weight": torch.tensor(step)}, {"rank": rank, "step": step},
        _metadata(tokenizer, world_size), rank=rank, tokenizer=tokenizer,
    )


@pytest.mark.parametrize("failure_point", ["optimizer", "metadata"])
def test_enospc_after_preflight_preserves_previous_step_and_allows_retry(
    tmp_path, monkeypatch, failure_point,
):
    tokenizer = _tokenizer()
    _save(tmp_path, 1, tokenizer)
    before = checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    if failure_point == "optimizer":
        original = checkpoint_manager._save_torch

        def fail_mid_write(path, payload):
            if path.name == "optim_000002_rank0.pt":
                path.write_bytes(b"partial optimizer")
                raise OSError(errno.ENOSPC, "simulated full filesystem", str(path))
            return original(path, payload)

        patch_name = "_save_torch"
        replacement = fail_mid_write
    else:
        original = checkpoint_manager._save_bytes

        def fail_mid_write(path, payload):
            if path.name == "meta_000002.json":
                path.write_bytes(b"{partial metadata")
                raise OSError(errno.ENOSPC, "simulated full filesystem", str(path))
            return original(path, payload)

        patch_name = "_save_bytes"
        replacement = fail_mid_write

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_manager, patch_name, replacement)
        with pytest.raises(checkpoint_manager.CheckpointError, match="simulated full filesystem"):
            _save(tmp_path, 2, tokenizer)

    assert not (tmp_path / "meta_000002.json").exists()
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    after = checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    assert after[0]["weight"].item() == before[0]["weight"].item() == 1
    assert after[1] == before[1] == {"rank": 0, "step": 1}
    with pytest.raises(checkpoint_manager.CheckpointError, match="cannot read checkpoint metadata"):
        checkpoint_manager.load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)
    _save(tmp_path, 2, tokenizer)
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 2


def test_concurrent_saves_publish_only_one_verified_step(tmp_path):
    tokenizer = _tokenizer()

    def save():
        try:
            _save(tmp_path, 1, tokenizer)
        except checkpoint_manager.CheckpointError as error:
            assert "already published" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: save(), range(2))) == [False, True]
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    model, optimizer, _ = checkpoint_manager.load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    assert model["weight"].item() == 1 and optimizer == {"rank": 0, "step": 1}


def test_missing_rank_shard_falls_back_only_for_automatic_resume(tmp_path):
    tokenizer = _tokenizer()
    _save(tmp_path, 1, tokenizer)
    _save(tmp_path, 2, tokenizer)
    (tmp_path / "optim_000002_rank0.pt").unlink()

    step, rejected = checkpoint_manager.find_last_step(
        tmp_path, purpose="resume", return_details=True,
    )
    assert step == 1
    assert [item["step"] for item in rejected] == [2]
    assert checkpoint_manager.find_last_step(tmp_path, purpose="model") == 2
    with pytest.raises(checkpoint_manager.CheckpointError, match="cannot verify optim"):
        checkpoint_manager.load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)


def _failing_rank_worker(rank, directory, store_uri):
    dist.init_process_group(
        "gloo", init_method=store_uri, rank=rank, world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        tokenizer = _tokenizer()
        original = checkpoint_manager._save_torch

        def fail_one_shard(path, payload):
            if rank == 1 and path.name == "optim_000001_rank1.pt":
                raise OSError(errno.ENOSPC, "rank one disk failure", str(path))
            return original(path, payload)

        checkpoint_manager._save_torch = fail_one_shard
        try:
            _save(Path(directory), 1, tokenizer, rank=rank, world_size=2)
            result = {"error": None}
        except checkpoint_manager.CheckpointError as error:
            result = {"error": str(error)}
        (Path(directory) / f"rank_{rank}_result.json").write_text(
            json.dumps(result), encoding="utf-8",
        )
    finally:
        dist.destroy_process_group()


def test_one_rank_write_failure_is_reported_to_all_ranks_without_publication(tmp_path):
    store = (tmp_path / "gloo_store").as_uri()
    mp.spawn(_failing_rank_worker, args=(str(tmp_path), store), nprocs=2, join=True)
    for rank in range(2):
        result = json.loads((tmp_path / f"rank_{rank}_result.json").read_text(encoding="utf-8"))
        assert "rank 1 could not save" in result["error"]
        assert "rank one disk failure" in result["error"]
    assert not (tmp_path / "meta_000001.json").exists()
