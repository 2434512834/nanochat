"""Fault injection against isolated checkpoint directories only."""

import errno
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pytest
from nanochat.checkpoint_retention import plan_checkpoint_retention
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat import checkpoint_manager
from nanochat.gpt import GPTConfig
from tokenizer_test_helpers import make_tokenizer
from test_checkpoint_manager import base_resume_metadata, checkpoint_weights_fixture, optimizer_fixture


def _tokenizer():
    return make_tokenizer(merges=False)


def _metadata(tokenizer, world_size):
    config = GPTConfig(sequence_len=8, vocab_size=tokenizer.get_vocab_size(),
                       n_layer=1, n_head=1, n_kv_head=1, n_embd=32,
                       window_pattern="L")
    return {
        "model_config": asdict(config),
        **base_resume_metadata(world_size),
    }


def _save(directory, step, tokenizer, *, rank=0, world_size=1):
    checkpoint_manager.save_checkpoint(
        directory, step, checkpoint_weights_fixture(tokenizer, step), optimizer_fixture(rank=rank, step=step),
        _metadata(tokenizer, world_size), rank=rank, tokenizer=tokenizer,
    )


def test_optimizer_restore_rejects_republished_checkpoint(tmp_path):
    tokenizer = _tokenizer()
    directory = tmp_path / "active"
    replacement = tmp_path / "replacement"
    _save(directory, 1, tokenizer)
    _, _, original = checkpoint_manager.load_checkpoint(directory, 1, "cpu")
    _save(replacement, 1, tokenizer)
    for name in ("model_000001.pt", "optim_000001_rank0.pt", "meta_000001.json"):
        os.replace(replacement / name, directory / name)

    _, _, current = checkpoint_manager.load_checkpoint(directory, 1, "cpu")
    assert original["checkpoint_id"] != current["checkpoint_id"]
    assert checkpoint_manager.load_optimizer_checkpoint(
        directory, 1, "cpu", expected_checkpoint_id=current["checkpoint_id"],
    ) == optimizer_fixture(rank=0, step=1)
    with pytest.raises(checkpoint_manager.CheckpointError, match="replaced after loading model weights"):
        checkpoint_manager.load_optimizer_checkpoint(
            directory, 1, "cpu", expected_checkpoint_id=original["checkpoint_id"],
        )


def _restore_rank_identity(rank, store_uri):
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        with checkpoint_manager.optimizer_restore_guard("Base", checkpoint_id="a" * 32):
            pass
        with pytest.raises(ValueError, match="ranks loaded different checkpoints"):
            with checkpoint_manager.optimizer_restore_guard("Base", checkpoint_id=str(rank) * 32):
                pass
        with pytest.raises(ValueError, match="rank 1.*checkpoint was replaced"):
            with checkpoint_manager.optimizer_restore_guard("Base", checkpoint_id="a" * 32):
                if rank == 1:
                    raise checkpoint_manager.CheckpointError("checkpoint was replaced")
    finally:
        dist.destroy_process_group()


def test_optimizer_restore_guard_requires_same_checkpoint_on_each_rank(tmp_path):
    mp.spawn(_restore_rank_identity, args=((tmp_path / "restore_store").as_uri(),), nprocs=2)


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
    assert after[0]["smear_lambda"].item() == before[0]["smear_lambda"].item() == 1
    assert after[1] == before[1] == optimizer_fixture(rank=0, step=1)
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
    assert model["smear_lambda"].item() == 1 and optimizer == optimizer_fixture(rank=0, step=1)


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


def test_quarantine_preserves_rejected_boundary_and_allows_republication(tmp_path, monkeypatch):
    tokenizer = _tokenizer()
    _save(tmp_path, 1, tokenizer)
    checkpoint_manager.publish_checkpoint_labels(tmp_path, 1, best_metric={
        "name": "val_bpb", "value": 2.0, "direction": "min", "protocol": {},
    })
    _save(tmp_path, 2, tokenizer)
    old_labels = checkpoint_manager.publish_checkpoint_labels(tmp_path, 2, final=True)
    optimizer = tmp_path / "optim_000002_rank0.pt"
    optimizer.write_bytes(b"corrupt optimizer")
    (tmp_path / "sft_eval_000002.json").write_text('{"old":true}', encoding="utf-8")
    step, rejected = checkpoint_manager.find_last_step(tmp_path, purpose="resume", return_details=True)
    assert step == 1
    fallback = old_labels["best"]
    plan = dict(reason=rejected[0]["reason"], fallback_step=step,
                fallback_id=fallback["checkpoint_id"], run_id="a" * 32)

    rename = Path.rename
    def interrupt_archive(self, target):
        if self == optimizer:
            raise OSError("interrupted move")
        return rename(self, target)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt_archive)
        with pytest.raises(OSError, match="interrupted move"):
            checkpoint_manager.quarantine_rejected_checkpoint(tmp_path, 2, **plan)
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1

    archive = checkpoint_manager.quarantine_rejected_checkpoint(
        tmp_path, 2, **(plan | {"reason": "partially moved after an interruption"}),
    )
    assert (archive / optimizer.name).read_bytes() == b"corrupt optimizer"
    assert json.loads((archive / "reason.json").read_text())["reason"] == plan["reason"]
    assert json.loads((archive / "labels.json").read_text()) == old_labels
    assert (archive / "sft_eval_000002.json").is_file()
    labels = json.loads((tmp_path / "labels.json").read_text())
    assert labels["latest"]["step"] == labels["best"]["step"] == 1
    assert "final" not in labels

    _save(tmp_path, 2, tokenizer)
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 2
    assert checkpoint_manager.publish_checkpoint_labels(tmp_path, 2, final=True)["final"]["step"] == 2
    with pytest.raises(checkpoint_manager.CheckpointError, match="now resumable"):
        checkpoint_manager.quarantine_rejected_checkpoint(tmp_path, 2, **plan)


def test_retention_ignores_invalid_metadata_in_campaign_quarantine(tmp_path):
    tokenizer = _tokenizer()
    directory = tmp_path / "base_checkpoints" / "base"
    _save(directory, 1, tokenizer)
    _save(directory, 2, tokenizer)
    fallback = checkpoint_manager.publish_checkpoint_labels(directory, 1)["latest"]
    (directory / "meta_000002.json").write_text("{incomplete JSON")
    archive = checkpoint_manager.quarantine_rejected_checkpoint(
        directory, 2, reason="broken metadata", fallback_step=1,
        fallback_id=fallback["checkpoint_id"], run_id="a" * 32,
    )
    assert (archive / "meta_000002.json").read_text() == "{incomplete JSON"
    report = plan_checkpoint_retention(directory, run_root=tmp_path)
    assert [row["step"] for row in report["entries"]] == [1]
    assert report["entries"][0]["valid_resume"]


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


@pytest.mark.parametrize("step,model,optimizer", [
    (-1, {}, {}), (True, {}, {}), (2, [], {}), (2, {}, [1]),
])
def test_invalid_state_cannot_publish_an_unloadable_step(tmp_path, step, model, optimizer):
    tok = _tokenizer()
    with pytest.raises(checkpoint_manager.CheckpointError):
        checkpoint_manager.save_checkpoint(tmp_path, step, model, optimizer,
                                           _metadata(tok, 1), tokenizer=tok)
    assert not list(tmp_path.glob("meta_*.json"))
    assert not list(tmp_path.glob("*.pt"))
    _save(tmp_path, 1, tok)
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1


def test_process_exit_between_payload_and_commit_preserves_previous_step(tmp_path):
    tok = _tokenizer()
    _save(tmp_path, 1, tok)
    previous = {p:p.read_bytes() for p in tmp_path.glob("*000001*") if p.is_file()}
    worker = """
import os, sys
from pathlib import Path
from test_checkpoint_faults import _save, _tokenizer
root = Path(sys.argv[1])
replace = os.replace
def stop_before_commit(src, dst):
    if Path(dst) == root / 'meta_000002.json':
        os._exit(75)
    replace(src, dst)
os.replace = stop_before_commit
_save(root, 2, _tokenizer())
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run([sys.executable, "-c", worker, str(tmp_path)], env=env, timeout=90)
    assert result.returncode == 75
    assert (tmp_path / "model_000002.pt").is_file()
    assert (tmp_path / "optim_000002_rank0.pt").is_file()
    assert not (tmp_path / "meta_000002.json").exists()
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    with pytest.raises(checkpoint_manager.CheckpointError, match="metadata"):
        checkpoint_manager.load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)
    _save(tmp_path, 2, tok)
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 2
    assert all(path.read_bytes() == data for path, data in previous.items())


def test_base_target_weighting_contract_is_required_for_exact_resume(tmp_path):
    tok = _tokenizer()
    _save(tmp_path, 1, tok)  # Older records did not declare target weighting.
    _save(tmp_path, 2, tok)
    path = tmp_path / "meta_000002.json"
    metadata = json.loads(path.read_bytes())
    metadata["training_policy"] = {"target_weighting": "sequence_mean"}
    path.write_text(json.dumps(metadata))
    with pytest.raises(checkpoint_manager.CheckpointError, match="target weighting"):
        checkpoint_manager.load_optimizer_checkpoint(tmp_path, 2, "cpu")
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    assert checkpoint_manager.find_last_step(tmp_path, purpose="model") == 2


@pytest.mark.parametrize("damage", ["cpu", "numpy", "python", "rank", "missing"])
def test_base_rng_corruption_is_rejected_before_optimizer_restore(tmp_path, damage):
    from nanochat.base_rng import capture_base_rng
    tok = _tokenizer()
    _save(tmp_path, 1, tok)
    metadata = _metadata(tok, 1)
    metadata["loop_state"].update(rng_version=2, torch_rng_states=[capture_base_rng("cpu", 0)])
    checkpoint_manager.save_checkpoint(tmp_path, 2, checkpoint_weights_fixture(tok), optimizer_fixture(), metadata, tokenizer=tok)
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 2
    path = tmp_path / "meta_000002.json"
    data = json.loads(path.read_bytes())
    row = data["loop_state"]["torch_rng_states"][0]
    if damage == "cpu":
        row["cpu"][0] ^= 1
    elif damage == "numpy":
        row["numpy"]["keys"][0] ^= 1
    elif damage == "python":
        del row["python"]
    elif damage == "rank":
        row["rank"] = 1
    else:
        del data["loop_state"]["torch_rng_states"]
    path.write_text(json.dumps(data))
    with pytest.raises(checkpoint_manager.CheckpointError, match="BASE RNG"):
        checkpoint_manager.load_optimizer_checkpoint(tmp_path, 2, "cpu")
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    assert checkpoint_manager.find_last_step(tmp_path, purpose="model") == 2


def _rank_faults(rank, directory, store_uri):
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    root = Path(directory)
    tok = _tokenizer()
    try:
        for fault, message in (("rank", "unexpected saving rank"), ("step", "step differs"),
                               ("tokenizer", "unverified tokenizer"), ("shard", "optimizer state")):
            with pytest.raises(checkpoint_manager.CheckpointError, match=message):
                checkpoint_manager.save_checkpoint(
                    root, 2 if rank and fault == "step" else 1, checkpoint_weights_fixture(tok),
                    [] if rank and fault == "shard" else {}, _metadata(tok, 2),
                    rank=0 if fault == "rank" else rank, tokenizer=tok,
                    tokenizer_verified=not (rank and fault == "tokenizer"))
        (root / f"checked-{rank}").touch()
        if rank == 1:
            # Lose the peer after rank 0 creates staging but before any shard is ready.
            checkpoint_manager._estimate_checkpoint_write_bytes = lambda *_: os._exit(0)
        with pytest.raises(RuntimeError):
            _save(root, 1, tok, rank=rank, world_size=2)
        (root / "peer-exit-detected").touch()
    finally:
        dist.destroy_process_group()


def test_rank_preflight_and_abrupt_exit_do_not_publish(tmp_path):
    mp.spawn(_rank_faults, args=(str(tmp_path), (tmp_path / "gloo_store").as_uri()), nprocs=2)
    assert all((tmp_path / f"checked-{rank}").exists() for rank in (0, 1))
    assert (tmp_path / "peer-exit-detected").exists()
    assert not list(tmp_path.glob("meta_*.json"))
    assert not list(tmp_path.glob("*.pt"))


@pytest.mark.parametrize("bad", ["model", "optimizer"])
def test_default_publication_rejects_nonfinite_state(tmp_path, bad):
    tokenizer = _tokenizer()
    _save(tmp_path, 1, tokenizer)
    weights = checkpoint_weights_fixture(tokenizer)
    optimizer = optimizer_fixture()
    (weights["smear_lambda"] if bad == "model" else optimizer["state"][0]["exp_avg"]).fill_(torch.inf)
    with pytest.raises(checkpoint_manager.CheckpointError, match="Nonfinite"):
        checkpoint_manager.save_checkpoint(tmp_path, 2, weights, optimizer,
                                           _metadata(tokenizer, 1), tokenizer=tokenizer)
    assert not list(tmp_path.glob("*_000002*.pt"))
    assert not (tmp_path / "meta_000002.json").exists()
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
    _save(tmp_path, 2, tokenizer)
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 2


@pytest.mark.parametrize("damage", ["model", "variance", "overflow", "missing", "duplicate"])
def test_invalid_numeric_candidate_falls_back(tmp_path, monkeypatch, damage):
    tokenizer = _tokenizer()
    _save(tmp_path, 1, tokenizer)
    optimizer = optimizer_fixture()
    weights = checkpoint_weights_fixture(tokenizer)
    if damage == "model":
        weights["smear_lambda"].fill_(torch.nan)
    elif damage == "variance":
        optimizer["state"][0]["exp_avg_sq"].fill_(-1)
    elif damage == "overflow":
        optimizer["state"][0]["exp_avg"] = torch.tensor([1e39], dtype=torch.float64)
    elif damage == "missing":
        optimizer["param_groups"][0]["params"].append(1)
    else:
        optimizer["param_groups"][0]["params"].append(0)
    # Emulate an older writer with a valid manifest but malformed contents.
    with monkeypatch.context() as legacy:
        legacy.setattr("nanochat.training_ops.health.require_finite_state", lambda *args: None)
        checkpoint_manager.save_checkpoint(tmp_path, 2, weights, optimizer,
                                           _metadata(tokenizer, 1), tokenizer=tokenizer)
    selected, rejected = checkpoint_manager.find_last_step(tmp_path, purpose="resume", return_details=True)
    assert selected == 1 and [row["step"] for row in rejected] == [2]
    assert checkpoint_manager.find_last_step(tmp_path, purpose="model") == (1 if damage == "model" else 2)


def test_unrepresentable_moment_never_publishes_metadata(tmp_path):
    tokenizer = _tokenizer()
    _save(tmp_path, 1, tokenizer)
    optimizer = optimizer_fixture()
    optimizer["state"][0]["exp_avg"] = torch.tensor([1e39], dtype=torch.float64)
    with pytest.raises(checkpoint_manager.CheckpointError, match="exp_avg"):
        checkpoint_manager.save_checkpoint(tmp_path, 2, checkpoint_weights_fixture(tokenizer), optimizer,
                                           _metadata(tokenizer, 1), tokenizer=tokenizer)
    assert not (tmp_path / "meta_000002.json").exists()
    assert checkpoint_manager.find_last_step(tmp_path, purpose="resume") == 1
