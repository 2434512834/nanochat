"""One complete hash pass per acceptance read, including nonzero optimizer ranks."""
from collections import Counter
from datetime import timedelta
import json
import shutil

import pytest
import torch
import torch.distributed as dist

from nanochat import campaign, checkpoint_manager as cm
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from test_checkpoint_manager import (
    base_resume_metadata, checkpoint_weights_fixture, make_tokenizer, optimizer_fixture, sft_resume_metadata, small_config,
)


def _save_worker(rank, store, directory):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store, timeout=timedelta(seconds=45))
    try:
        tok = make_tokenizer()
        meta = {**bind_model_config(small_config(tok)), **base_resume_metadata(2)}
        cm.save_checkpoint(directory, 1, checkpoint_weights_fixture(tok), optimizer_fixture(owner=rank),
                           meta, rank=rank, tokenizer=tok)
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def two_rank(tmp_path_factory):
    root = tmp_path_factory.mktemp("two-rank")
    directory = root / "base"
    torch.multiprocessing.spawn(_save_worker, args=((root / "store").as_uri(), directory), nprocs=2)
    return directory


def _meta(directory):
    return cm._read_metadata(directory, 1)


def _inspect(directory, expected, rank=0):
    return cm.load_checkpoint_with_tokenizer(directory, 1, "cpu", load_optimizer=True, rank=rank,
                                             mmap=True, expected_resume=expected)


def test_campaign_accept_reads_and_hashes_every_base_archive_once(two_rank, tmp_path, monkeypatch):
    tok = make_tokenizer()
    cfg = small_config(tok)
    model = GPT(cfg)
    model.init_weights()
    sft = tmp_path / "sft"
    meta = {**bind_model_config(cfg), **sft_resume_metadata(tok, 1, _meta(two_rank)["checkpoint_id"])}
    cm.save_checkpoint(sft, 1, model.state_dict(), optimizer_fixture(), meta, tokenizer=tok)
    # Selection still does an independent integrity check before the final read.
    selected = []
    for directory in (two_rank, sft):
        assert cm.find_last_step(directory, purpose="resume") == 1
        metadata = _meta(directory)
        selected.append(dict(metadata=metadata, step=1, checkpoint_id=metadata["checkpoint_id"],
                             directory=directory))
    run = campaign.Campaign(tmp_path)
    run.manifest = dict(stages={k: dict(status="completed", report={}) for k in campaign.STAGES},
                        run_id="local", settings_sha256="a" * 64, dataset_sha256="b" * 64)
    monkeypatch.setattr(run, "reconcile", lambda: selected)
    monkeypatch.setattr(run, "_all_gpu_attempts", lambda: [])
    monkeypatch.setattr(run, "_campaign_budget_summary", lambda *args: {})
    hashes, reads = Counter(), Counter()
    record, read = cm._file_record, cm._read_torch

    def count_hash(path):
        if path.parent == two_rank:
            hashes[path.name] += 1
        return record(path)

    def count_read(path, *args, **kwargs):
        if path.parent == two_rank:
            assert kwargs["mmap"] is True
            reads[path.name] += 1
        return read(path, *args, **kwargs)

    monkeypatch.setattr(cm, "_file_record", count_hash)
    monkeypatch.setattr(cm, "_read_torch", count_read)
    with run.locked():
        result = run.accept()
    assert result["resumable"], result["restore_errors"]
    assert result["inferable"], result["inference_errors"]
    assert hashes == reads == Counter(["model_000001.pt", "optim_000001_rank0.pt", "optim_000001_rank1.pt"])

    # An unchanged file digest cannot certify a later failed restore or inference.
    with monkeypatch.context() as fail:
        fail.setattr(campaign, "_has_exact_resume_state", lambda *args: False)
        with run.locked():
            failed = run.accept()
        assert not failed["resumable"] and failed["restore_errors"]
    with run.locked():
        assert run.accept()["resumable"]

    def inference_error(*args, **kwargs):
        raise RuntimeError("cannot materialize the model")

    monkeypatch.setattr(campaign, "build_model", inference_error)
    with run.locked():
        failed = run.accept()
    assert not failed["inferable"] and failed["inference_errors"]
    assert not json.loads((tmp_path / "acceptance.json").read_text(encoding="utf-8"))["inferable"]


@pytest.mark.parametrize("corruption", ["missing", "sha", "rank", "checkpoint_id", "optimizer"])
def test_peer_archive_corruption_blocks_acceptance(two_rank, tmp_path, corruption):
    directory = shutil.copytree(two_rank, tmp_path / "copy")
    meta = _meta(directory)
    peer = directory / "optim_000001_rank1.pt"
    if corruption == "missing":
        peer.unlink()
    elif corruption == "sha":
        with peer.open("ab") as file:
            file.write(b"extra")
    else:
        payload = torch.load(peer, map_location="cpu", weights_only=True)
        if corruption == "optimizer":
            payload["optimizer_state_dict"]["param_groups"] = []
        else:
            payload[corruption] = 0 if corruption == "rank" else "0" * 32
        torch.save(payload, peer)
        # Even a matching file digest must not bypass inner state checks.
        entry = next(item for item in meta["checkpoint_manifest"]["files"] if item["path"] == peer.name)
        entry.update(cm._file_record(peer))
        (directory / "meta_000001.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(cm.CheckpointError, match="rank1|rank 1"):
        _inspect(directory, meta)


def test_selection_drift_and_replacement_during_read(two_rank, tmp_path, monkeypatch):
    directory = shutil.copytree(two_rank, tmp_path / "copy")
    expected = _meta(directory)
    with pytest.raises(cm.CheckpointError, match="selected resume metadata"):
        _inspect(directory, {**expected, "checkpoint_id": "0" * 32})
    _, local, _, _ = _inspect(directory, expected, rank=1)
    assert local["owner"] == 1
    original = cm._load_optimizer_checkpoint

    def swap_after_read(*args, **kwargs):
        shard = original(*args, **kwargs)
        if shard["owner"] == 1:
            path = directory / "optim_000001_rank0.pt"
            replacement = directory / "replacement"
            shutil.copyfile(path, replacement)
            replacement.replace(path)
        return shard

    monkeypatch.setattr(cm, "_load_optimizer_checkpoint", swap_after_read)
    with pytest.raises(cm.CheckpointError, match="changed during resume inspection"):
        _inspect(directory, expected)
