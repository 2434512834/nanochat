"""Faults in BASE replay must not change the next target or block older checkpoints."""
from contextlib import closing
from dataclasses import asdict
import json
import os
import signal
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat import checkpoint_manager as cm, dataloader
from nanochat.checkpoint_retention import plan_checkpoint_retention
from test_checkpoint_manager import base_resume_metadata, checkpoint_weights_fixture, optimizer_fixture, small_config
from tokenizer_test_helpers import make_tokenizer


def _feed(root, tokenizer, state=None, *, finite=False):
    return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 1, 4, "train", device="cpu", data_dir=root, tokenizer_batch_size=4,
        buffer_size=4, finite=finite, resume_state_dict=state, independent_documents=True,
    )


@pytest.fixture
def corpus(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({"text": ["12345678", "abcdefgh", "ABCDEFGH", "87654321"]}),
                   train / "a.parquet")
    return tmp_path


def _save(root, step, tokenizer, row=None):
    meta: dict[str, Any] = dict(base_resume_metadata(), model_config=asdict(small_config(tokenizer)),
                checkpoint_policy={"persistent": False})
    if row is not None:
        meta["dataloader"]["states"] = [row]
    cm.save_checkpoint(root, step, checkpoint_weights_fixture(tokenizer, step), optimizer_fixture(), meta,
                       tokenizer=tokenizer)


def test_replay_binding_rejects_in_range_offset_change_without_losing_model(corpus):
    tok = make_tokenizer()
    with closing(_feed(corpus, tok)) as loader:
        next(loader)
        _, targets, row, _ = next(loader)
        expected = targets.clone()
    _save(corpus, 1, tok)
    _save(corpus, 2, tok, row)
    _, _, meta = cm.load_checkpoint(corpus, 2, "cpu", load_optimizer=True)
    with closing(_feed(corpus, tok, meta["dataloader"]["states"][0])) as replay:
        assert torch.equal(next(replay)[1], expected)
    path = corpus / "meta_000002.json"
    meta = json.loads(path.read_bytes())
    damaged = meta["dataloader"]["states"][0]
    assert damaged["buffer_offsets"][0] == 5
    damaged["buffer_offsets"][0] = 4
    with closing(_feed(corpus, tok, damaged)) as replay:
        assert not torch.equal(next(replay)[1], expected)
    path.write_text(json.dumps(meta))
    assert cm.find_last_step(corpus, purpose="model") == 2
    assert cm.find_last_step(corpus, purpose="resume") == 1
    with pytest.raises(cm.CheckpointError, match="dataloader"):
        cm.load_checkpoint(corpus, 2, "cpu", load_optimizer=True)
    with pytest.raises(cm.CheckpointError, match="dataloader"):
        cm.load_optimizer_checkpoint(corpus, 2, "cpu")


def test_negative_parquet_row_cannot_alias_last_document(corpus):
    tok = make_tokenizer()
    with closing(_feed(corpus, tok, finite=True)) as loader:
        next(loader)
        state = json.loads(json.dumps(next(loader)[2]))
    assert state["buffer"][0][-1] == 0
    state["buffer"][0][-1] = -1
    with closing(_feed(corpus, tok, state, finite=True)) as replay:
        with pytest.raises(ValueError, match="buffer reference"):
            next(replay)


def test_legacy_checkpoint_with_invalid_reference_cannot_hide_valid_step(tmp_path):
    tok = make_tokenizer()
    for step in (1, 2):
        _save(tmp_path, step, tok)
        model = tmp_path / f"model_{step:06d}.pt"
        saved = torch.load(model, weights_only=True)
        saved.pop("dataloader_sha256", None)
        torch.save(saved, model)
        path = tmp_path / f"meta_{step:06d}.json"
        meta = json.loads(path.read_bytes())
        meta["checkpoint_manifest"]["files"][0] = cm._file_record(model)
        if step == 2:
            meta["dataloader"]["states"][0].update(buffer=[[1, 0, 0, -1]], buffer_offsets=[1])
        path.write_text(json.dumps(meta))
    assert cm.find_last_step(tmp_path, purpose="model") == 2
    assert cm.find_last_step(tmp_path, purpose="resume") == 1


@pytest.mark.parametrize("field", ["pq_idx", "rg_idx"])
def test_out_of_range_sequential_cursor_must_not_end_split(corpus, field):
    cursor = {"pq_idx": 0, "rg_idx": 0, "epoch": 1, "row_offset": 1}
    cursor[field] = 1
    with pytest.raises(ValueError, match="cursor"):
        list(dataloader._document_batches("train", cursor, 1, data_dir=corpus, finite=True))


def test_replay_uses_the_same_batch_failure_isolation_as_first_pass(corpus):
    class SingleRowOnly:
        def get_bos_token_id(self):
            return 0

        def encode(self, texts, *, prepend, num_threads):
            if len(texts) > 1:
                raise ValueError("synthetic batch failure")
            return [[prepend, *map(ord, texts[0])]]

    tok = SingleRowOnly()
    with closing(_feed(corpus, tok)) as loader:
        next(loader)
        x, y, state, docs = next(loader)
        expected = x.clone(), y.clone(), docs.clone()
    assert len(state["buffer"]) > 1
    with closing(_feed(corpus, tok, json.loads(json.dumps(state)))) as replay:
        x, y, _, docs = next(replay)
        assert all(torch.equal(a, b) for a, b in zip((x, y, docs), expected))


def test_buffered_invalid_tokens_are_never_emitted_or_skipped(corpus):
    class BrokenOnRestore:
        def get_bos_token_id(self):
            return 0

        def encode(self, texts, *, prepend, num_threads):
            return [[prepend] + [-7] * len(text) for text in texts]

    with closing(_feed(corpus, BrokenOnRestore(), finite=True)) as loader:
        with pytest.raises(ValueError, match="invalid_token_sequence"):
            next(loader)
    tok = BrokenOnRestore()
    tok.encode = lambda texts, **kwargs: [[0] + list(map(ord, text)) for text in texts]
    with closing(_feed(corpus, tok)) as loader:
        next(loader)
        state = next(loader)[2]
    with closing(_feed(corpus, BrokenOnRestore(), state)) as replay:
        with pytest.raises(ValueError, match="invalid_token_sequence"):
            next(replay)


def test_invalid_tokenizer_binding_is_a_rejected_candidate(tmp_path):
    tok = make_tokenizer()
    for step in (1, 2):
        _save(tmp_path, step, tok)
    path = tmp_path / "meta_000002.json"
    meta = json.loads(path.read_bytes())
    meta["tokenizer"] = []
    path.write_text(json.dumps(meta))
    assert cm.find_last_step(tmp_path, purpose="resume") == 1
    with pytest.raises(cm.CheckpointError, match="tokenizer"):
        cm.load_checkpoint(tmp_path, 2, "cpu")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes")
@pytest.mark.parametrize("file", [
    "model_000002.pt", "meta_000002.json", "optim_000002_rank0.pt", "labels.json", "other.json",
])
def test_nonregular_checkpoint_never_waits_for_a_writer(tmp_path, file):
    tok = make_tokenizer()
    for step in (1, 2):
        _save(tmp_path, step, tok)
    path = tmp_path / file
    path.unlink(missing_ok=True)
    os.mkfifo(path)

    def blocked(*args):
        pytest.fail(f"checkpoint reader blocked opening {file}")

    previous = signal.signal(signal.SIGALRM, blocked)
    try:
        signal.alarm(3)
        if file == "labels.json":
            with pytest.raises(cm.CheckpointError, match="regular file"):
                cm.publish_checkpoint_labels(tmp_path, 2, final=True)
        elif file == "other.json":
            with pytest.raises(cm.CheckpointError, match="regular file"):
                plan_checkpoint_retention(tmp_path, run_root=tmp_path)
        else:
            assert cm.find_last_step(tmp_path, purpose="resume") == 1
            if file == "meta_000002.json":
                with pytest.raises(cm.CheckpointError, match="unexpected checkpoint member"):
                    cm.quarantine_rejected_checkpoint(
                        tmp_path, 2, reason="invalid metadata", fallback_step=1,
                        fallback_id=json.loads((tmp_path / "meta_000001.json").read_bytes())["checkpoint_id"],
                        run_id="a" * 32,
                    )
        assert path.is_fifo() and (tmp_path / "meta_000001.json").is_file()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("missing", ["accepted", "epoch"])
def test_legacy_epoch_progress_rejected_before_resume_selection(corpus, missing):
    tok = make_tokenizer()
    with closing(_feed(corpus, tok)) as loader:
        for step in (1, 2):
            _save(corpus, step, tok, next(loader)[2])
            # Recreate v2 archives written before the optional replay digest.
            model = corpus / f"model_{step:06d}.pt"
            saved = torch.load(model, weights_only=True)
            saved.pop("dataloader_sha256", None)
            torch.save(saved, model)
            path = corpus / f"meta_{step:06d}.json"
            meta = json.loads(path.read_bytes())
            meta["checkpoint_manifest"]["files"][0] = cm._file_record(model)
            path.write_text(json.dumps(meta))
    assert cm.find_last_step(corpus, purpose="resume") == 2
    damaged = meta["dataloader"]["states"][0]
    del damaged["read_epoch_progress"][missing]
    path.write_text(json.dumps(meta))
    with closing(_feed(corpus, tok, damaged)) as replay:
        with pytest.raises(ValueError, match="read epoch progress"):
            next(replay)
    assert cm.find_last_step(corpus, purpose="model") == 2
    assert cm.find_last_step(corpus, purpose="resume") == 1
