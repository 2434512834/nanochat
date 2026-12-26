import json
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat import run_manager
from nanochat.checkpoint_manager import optimizer_restore_guard
from nanochat.model_config import GPTConfig, model_config_document


def _run(root, tag, *, status="signal_stopped", phase="base"):
    directory = root / tag
    owner, attempt, checkpoint = (uuid4().hex for _ in range(3))
    records = directory / "run_records" / owner / attempt
    records.mkdir(parents=True)
    model = model_config_document(GPTConfig(sequence_len=8))["model_config"]
    manifest = dict(schema_version=1, run_id=owner, attempt_id=attempt, phase=phase,
                    effective_config={"model_tag": tag, "model_config": model},
                    tokenizer_sha256="tokenizer", data_fingerprints={"validation": "validation"})
    (records / "manifest.json").write_text(json.dumps(manifest))
    metadata = dict(run_identity={"run_id": owner, "attempt_id": attempt},
                    model_config=model, tokenizer={"sha256": "tokenizer"},
                    checkpoint_id=checkpoint, optimization_run={"status": status},
                    dataloader={}, training_data_identity={"train": "train"},
                    validation_data_fingerprint="validation")
    (directory / "meta_000001.json").write_text(json.dumps(metadata))
    return owner


def _verify_fixture(directory, step, *, purpose):
    assert purpose == "resume"
    if (directory / "damaged").exists():
        raise ValueError("optimizer shard is damaged")
    return json.loads((directory / f"meta_{step:06d}.json").read_text())


@pytest.fixture
def candidate_verifier(monkeypatch):
    monkeypatch.setattr(run_manager, "_verify_candidate_checkpoint", _verify_fixture)


def test_selection_rejects_ambiguity_and_unknown_id(tmp_path, candidate_verifier):
    with pytest.raises(ValueError, match="Found 0"):
        run_manager.select_resume(tmp_path, phase="base")
    first = _run(tmp_path, "first")
    assert run_manager.select_resume(tmp_path, phase="base")["run_id"] == first
    second = _run(tmp_path, "second")
    with pytest.raises(ValueError, match="Found 2.*Specify --run-id") as error:
        run_manager.select_resume(tmp_path, phase="base")
    assert first in str(error.value) and second in str(error.value)
    assert run_manager.select_resume(tmp_path, phase="base", run_id=first, step=1)["run_id"] == first
    with pytest.raises(ValueError, match="Found 0"):
        run_manager.select_resume(tmp_path, phase="base", run_id=uuid4().hex)
    (tmp_path / "first" / "damaged").touch()
    with pytest.raises(ValueError, match="optimizer shard is damaged"):
        run_manager.select_resume(tmp_path, phase="base", run_id=first)


def test_selection_rejects_completed_cross_stage_and_legacy(tmp_path, candidate_verifier):
    completed = _run(tmp_path, "complete", status="complete")
    _run(tmp_path, "sft", phase="sft")
    _run(tmp_path, "mismatch")
    manifest_path, = (tmp_path / "mismatch").glob("run_records/*/*/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "run_id": uuid4().hex}))
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "meta_000001.json").write_text("{}")
    with pytest.raises(ValueError, match="Found 0") as error:
        run_manager.select_resume(tmp_path, phase="base")
    for reason in (completed, "sft: run manifest identity or phase",
                   "mismatch: run manifest identity or phase", "explicit legacy recovery"):
        assert reason in str(error.value)


def test_training_lock_releases_after_process_death(tmp_path):
    code = (
        "import sys, time; from nanochat.run_manager import acquire_training_lock; "
        "lock = acquire_training_lock(sys.argv[1]); print('locked', flush=True); time.sleep(30)"
    )
    process = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)],
                               stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(ValueError, match="is locked"):
            run_manager.acquire_training_lock(tmp_path)
    finally:
        process.kill()
        process.wait(timeout=10)
    lock = run_manager.acquire_training_lock(tmp_path)
    lock.release()


def test_run_id_lock_blocks_recovery_from_another_directory(tmp_path, candidate_verifier):
    root = tmp_path / "base_checkpoints"
    owner = _run(root, "first")
    shutil.copytree(root / "first", root / "copy")
    manifest_path, = (root / "copy").glob("run_records/*/*/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["effective_config"]["model_tag"] = "copy"
    manifest_path.write_text(json.dumps(manifest))
    options = dict(rank=0, distributed=False, resume=True, run_id=owner, step=None)
    _, error, first = run_manager.prepare_training_run(root, "base", model_tag="first", **options)
    assert error is None
    try:
        selected, error, second = run_manager.prepare_training_run(root, "base", model_tag="copy", **options)
        assert selected is None and second is None
        assert ".run-locks" in error
    finally:
        first.close()
    selected, error, second = run_manager.prepare_training_run(root, "base", model_tag="copy", **options)
    assert error is None and selected["run_id"] == owner
    second.close()


def test_standalone_recovery_cannot_reopen_frozen_cycle(tmp_path, candidate_verifier):
    root = tmp_path / "base_checkpoints"
    owner = _run(root, "run")
    (tmp_path / "plan.json").write_text("{}")
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match="frozen its selection"):
        run_manager.select_resume(root, phase="base", run_id=owner)


def _distributed_selection(rank, root, owner, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    lock = None
    try:
        run_manager._verify_candidate_checkpoint = _verify_fixture
        selected, error, lock = run_manager.prepare_training_run(
            root, "base", rank=rank, distributed=True, resume=True, run_id=owner, step=None, model_tag=None,
        )
        assert error is None and selected["run_id"] == owner
        assert (lock is not None) == (rank == 0)
        metadata = _verify_fixture(Path(root) / "run", 1, purpose="resume") | {"step": 1}
        if rank == 1:
            metadata["checkpoint_id"] = uuid4().hex
        with pytest.raises(ValueError, match="rank 1.*Checkpoint identity changed"):
            with optimizer_restore_guard("BASE selection"):
                run_manager.validate_selected_checkpoint(selected, metadata)
    finally:
        if lock is not None:
            lock.close()
        dist.destroy_process_group()


def test_rank_zero_selects_once_and_peer_rejects_checkpoint_drift(tmp_path):
    owner = _run(tmp_path, "run")
    mp.spawn(_distributed_selection, args=(str(tmp_path), owner, (tmp_path / "gloo").as_uri()), nprocs=2)
