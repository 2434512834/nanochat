import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch

from nanochat.runtime import checkpoint_manager as checkpoints
from nanochat.runtime.checkpoint_metadata import normalize_checkpoint_metadata


WRITER = """
import os
import sys
import torch
from nanochat.runtime import checkpoint_manager as manager
from nanochat.runtime import checkpoint_storage as storage

mode = sys.argv[2]
write_tensor, write_meta = manager.atomic_torch_save, manager.atomic_json_dump
publish = storage._publish_temporary_file

def write(*args, **kwargs):
    if mode == 'before-weights':
        os._exit(23)
    write_tensor(*args, **kwargs)
    if mode == 'after-weights':
        os._exit(23)

def commit(payload, path, **kwargs):
    write_meta(payload, path, **kwargs)
    if mode == 'after-marker':
        os._exit(23)

def publish_file(staged, path, **kwargs):
    if mode == 'before-marker' and os.path.basename(path).startswith('meta_'):
        with open(staged, 'rb') as complete_metadata:
            assert complete_metadata.read().startswith(b'{')
        os._exit(23)
    publish(staged, path, **kwargs)

manager.atomic_torch_save, manager.atomic_json_dump = write, commit
storage._publish_temporary_file = publish_file
manager.save_checkpoint(sys.argv[1], 2, {'weight': torch.tensor([1.])},
                        {'state': {'value': torch.tensor(2.)}},
                        {'step': 2, 'parent_checkpoint': None, 'conversion_method': 'fresh_init'})
"""

DCP_WRITER = """
import os
import sys
from pathlib import Path

import torch

from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime import checkpoint_manager as checkpoints
from nanochat.runtime.checkpoint_metadata import serialize_gpt_config

root, step, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
final_path = Path(checkpoints.distributed_checkpoint_path(root, step))
rename = os.rename

def interrupt(source, destination):
    if Path(destination) == final_path:
        stage = Path(source)
        assert (stage / 'meta.json').is_file()
        assert (stage / '.metadata').is_file()
        assert list(stage.glob('*.distcp'))
        os._exit(38)
    return rename(source, destination)

if mode == 'crash':
    os.rename = interrupt
torch.manual_seed(11)
config = GPTConfig(sequence_len=8, vocab_size=32, n_layer=1, n_head=2, n_kv_head=1, n_embd=16)
model = GPT(config)
model.init_weights()
metadata = {'step': step, 'parent_checkpoint': None, 'conversion_method': 'fresh_init',
            'model_config': serialize_gpt_config(config)}
checkpoints.save_distributed_checkpoint(root, step, model, None, metadata,
                                        distributed_backend='single_process')
"""


def metadata(step):
    return {"step": step, "parent_checkpoint": None, "conversion_method": "fresh_init"}


@pytest.mark.parametrize("mode", ["before-weights", "after-weights", "before-marker", "after-marker"])
def test_numeric_checkpoint_process_exit_and_idempotent_retry(tmp_path, mode):
    state = {"weight": torch.tensor([1.])}
    optimizer = {"state": {"value": torch.tensor(2.)}}
    checkpoints.save_checkpoint(tmp_path, 1, state, optimizer, metadata(1))
    status = subprocess.run([sys.executable, "-c", WRITER, str(tmp_path), mode],
                            capture_output=True, text=True, timeout=90)
    assert status.returncode == 23, status.stderr
    assert checkpoints.find_last_step(tmp_path) == (2 if mode == "after-marker" else 1)
    if mode == "after-weights":
        (tmp_path / "model_000002.pt").write_bytes(b"damaged orphan")
    checkpoints.save_checkpoint(tmp_path, 2, state, optimizer, metadata(2))
    if mode == "after-weights":
        orphan, = (tmp_path / ".numeric-orphans").glob("*/model_000002.pt")
        assert orphan.read_bytes() == b"damaged orphan"
    marker = tmp_path / "meta_000002.json"
    original = marker.read_bytes()
    identity = marker.stat().st_ino
    result = checkpoints.save_checkpoint(tmp_path, 2, state, optimizer, metadata(2))
    assert result == json.loads(original) and marker.stat().st_ino == identity
    for _ in range(2):
        restored, loaded_opt, _ = checkpoints.load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)
        torch.testing.assert_close(restored, state)
        torch.testing.assert_close(loaded_opt, optimizer)
    with pytest.raises(FileExistsError, match="contents differ"):
        checkpoints.save_checkpoint(tmp_path, 2, {"weight": torch.tensor([2.])}, optimizer, metadata(2))
    assert marker.read_bytes() == original and checkpoints.find_last_step(tmp_path) == 2


def test_tampered_committed_checkpoint_is_preserved(tmp_path):
    state = {"weight": torch.tensor([1.])}
    checkpoints.save_checkpoint(tmp_path, 1, state, None, metadata(1))
    path = tmp_path / "model_000001.pt"
    path.write_bytes(b"damaged commit")
    with pytest.raises(FileExistsError, match="digest mismatch"):
        checkpoints.save_checkpoint(tmp_path, 1, state, None, metadata(1))
    assert path.read_bytes() == b"damaged commit"


def test_concurrent_identical_checkpoint_commits(tmp_path):
    command = [sys.executable, "-c", WRITER, str(tmp_path), "normal"]
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as first:
        second = subprocess.run(command, capture_output=True, text=True, timeout=90)
        _, stderr = first.communicate(timeout=90)
    assert first.returncode == second.returncode == 0, (stderr, second.stderr)
    restored, _, _ = checkpoints.load_checkpoint(tmp_path, 2, "cpu")
    torch.testing.assert_close(restored["weight"], torch.ones(1))


def test_dcp_retries_after_process_exit_before_publication(tmp_path):
    def run(step, mode):
        return subprocess.run([sys.executable, "-c", DCP_WRITER, str(tmp_path), str(step), mode],
                              capture_output=True, text=True, timeout=90)

    first = run(1, "normal")
    assert first.returncode == 0, first.stderr
    interrupted = run(2, "crash")
    assert interrupted.returncode == 38, interrupted.stderr
    orphan, = tmp_path.glob(".dcp_000002.tmp-*")
    legacy = tmp_path / "dcp_000002.tmp"
    legacy.mkdir()
    (legacy / "sentinel").write_bytes(b"abandoned legacy attempt")
    assert not (tmp_path / "dcp_000002").exists()
    assert checkpoints.find_last_distributed_step(tmp_path) == 1

    retry = run(2, "normal")
    assert retry.returncode == 0, retry.stderr
    assert checkpoints.find_last_distributed_step(tmp_path) == 2
    assert checkpoints.load_distributed_checkpoint_metadata(tmp_path, 2)["step"] == 2
    assert (orphan / "meta.json").is_file()
    assert (legacy / "sentinel").read_bytes() == b"abandoned legacy attempt"


def _numeric_preflight_worker(rank, scratch):
    root = Path(scratch)
    path = root / "checkpoints"
    torch.distributed.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        state = {"weight": torch.ones(1)}
        cases = [(1, 1 + rank), ("best" if rank else 1, 1), ("invalid/part" if rank else 1, 1)]
        messages = []
        for selector, metadata_step in cases:
            with pytest.raises(ValueError) as result:
                checkpoints.save_checkpoint(path, selector, state, None, metadata(metadata_step), rank=rank)
            messages.append(str(result.value))
            assert not path.exists()
        (root / f"rank-{rank}.json").write_text(json.dumps(messages), encoding="utf-8")
        checkpoints.save_checkpoint(path, 2, state, None, metadata(2), rank=rank)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_numeric_checkpoint_rank_preflight_rejects_invalid_input_collectively(tmp_path):
    torch.multiprocessing.spawn(_numeric_preflight_worker, args=(str(tmp_path),), nprocs=2)
    left, right = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert left == right
    assert "rank 1" in left[0] and "metadata step must exactly match" in left[0]
    assert "descriptor mismatch across ranks" in left[1]
    assert "rank 1" in left[2] and "Invalid checkpoint step/name" in left[2]
    state, _, _ = checkpoints.load_checkpoint(tmp_path / "checkpoints", 2, "cpu")
    torch.testing.assert_close(state["weight"], torch.ones(1))


def test_legacy_sft_parent_pointer_normalizes_only_correlated_identity():
    digest = "sha256:" + "a" * 64
    parent = {"source": "base", "model_tag": "example", "step": 400, "checkpoint_sha256": digest}
    old = {**parent, "legacy_best_pointer": {"schema": "nanochat.best_legacy_checkpoint.v1",
           "step": 400, "model": {"path": "best_versions/example/model.pt", "sha256": digest}}}
    meta = {**metadata(100), "parent_checkpoint": old}
    assert normalize_checkpoint_metadata(meta)["parent_checkpoint"] == parent
    assert "legacy_best_pointer" in meta["parent_checkpoint"]
    old["legacy_best_pointer"]["step"] = 399
    with pytest.raises(ValueError, match="inconsistent legacy best parent pointer"):
        normalize_checkpoint_metadata(meta)
