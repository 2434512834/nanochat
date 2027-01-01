"""Bounded prefetch, replay from consumer state, and worker error propagation."""
from contextlib import ExitStack
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat import prefetch
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as online
from tokenizer_test_helpers import make_tokenizer


def test_ring_wraparound_and_rank_budget():
    assert prefetch.ring_capacity(1000, 4) == 200
    buf = bytearray(11)
    writer, reader = prefetch.Ring(buf), prefetch.Ring(buf)
    for size in (5, 8, 9, 11, 3):
        data = bytes(range(size))
        writer.write(data)
        assert reader.read(size) == data


@pytest.mark.skipif(not prefetch.SUPPORTED, reason="requires Linux memfd and eventfd")
def test_kernel_descriptors_without_python_bindings(monkeypatch):
    monkeypatch.delattr(os, "memfd_create", raising=False)
    monkeypatch.delattr(os, "eventfd", raising=False)
    with ExitStack() as stack:
        data = prefetch.create_memfd("nanochat-test")
        stack.callback(os.close, data)
        ready = prefetch._eventfd(semaphore=True)
        stack.callback(os.close, ready)
        ack = prefetch._eventfd()
        stack.callback(os.close, ack)
        assert not any(os.get_inheritable(fd) for fd in (data, ready, ack))
        os.ftruncate(data, 4096)
        assert os.fstat(data).st_size == 4096
        for _ in range(2):
            prefetch._notify_event(ready)
            prefetch._notify_event(ack)
        assert [prefetch._read_events(ready) for _ in range(2)] == [1, 1]
        assert prefetch._read_events(ack) == 2


@pytest.fixture
def inputs(tmp_path):
    if not prefetch.SUPPORTED:
        pytest.skip("requires Linux memfd and eventfd")
    tokenizer = make_tokenizer(merges=False)
    (tmp_path / "train").mkdir()
    texts = [f"第{i}条" * (1 + i % 5) for i in range(35)]
    pq.write_table(pa.table({"text": texts}), tmp_path / "train" / "part.parquet", row_group_size=5)
    return (tokenizer, 2, 13), dict(
        split="train", device="cpu", data_dir=tmp_path, independent_documents=True,
        shuffle_buffer_size=11, tokenizer_batch_size=4, buffer_size=8,
    )


def test_replay_with_unconsumed_ring_and_partial_documents(inputs):
    args, kwargs = inputs
    ref = online(*args, **kwargs)
    worker = prefetch.prefetch(*args, **kwargs, batches=100, capacity=16384)
    for i in range(40):
        expected = next(ref)
        batch = next(worker)
        if i == 7:
            worker.close()
            worker = prefetch.prefetch(*args, **kwargs, batches=33, capacity=8192,
                                       resume_state_dict=batch[2])
            batch = next(worker)
        for idx in (0, 1, 3):
            assert torch.equal(batch[idx], expected[idx])
        assert batch[2] == expected[2]
    worker.close()
    ref.close()


def test_finite_prefetch_drains_shuffled_long_documents_before_eof(inputs):
    args, kwargs = inputs
    kwargs = dict(kwargs, max_train_epochs=2, track_packed_refs=True, packing_policy="obfd")
    reference = online(*args, **kwargs)
    actual = prefetch.prefetch(*args, **kwargs, batches=None, capacity=2 * 1024**2, slots=2)
    counts = {1: 0, 2: 0}
    for expected, batch in zip(reference, actual, strict=True):
        assert all(torch.equal(expected[i], batch[i]) for i in (0, 1, 3))
        assert expected[2] == batch[2]
        for record in batch[2]["packed_refs"]:
            counts[record["ref"][0]] += record["supervised_tokens"]
    assert batch[2]["finite_eof"]
    source = pq.read_table(kwargs["data_dir"] / "train" / "part.parquet")["text"].to_pylist()
    expected_targets = sum(len(tokens) for tokens in args[0].encode(source))
    assert counts == {1: expected_targets, 2: expected_targets}


def test_oversize_batch_fails_instead_of_skipping(inputs):
    args, kwargs = inputs
    with pytest.raises(RuntimeError, match="Batch requires"):
        next(prefetch.prefetch(*args, **kwargs, batches=2, capacity=100))


def _worker_memory(monkeypatch, available):
    """Control the worker's physical memory reading, keeping real IPC and budgets."""
    import subprocess

    original = subprocess.Popen

    def start(cmd, **kwargs):
        if cmd[1:3] == ["-m", "nanochat.prefetch"]:
            worker = (
                "import contextlib, sys, nanochat.prefetch as p\n"
                f"p.memory_limits = lambda: (10000000000, {available})\n"
                "with contextlib.redirect_stdout(sys.stderr): p._produce(*map(int, sys.argv[1:]))"
            )
            cmd = [cmd[0], "-c", worker, *cmd[3:]]
        return original(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", start)


@pytest.mark.parametrize("available", [1_000_000_000, 1_999_999_999, 2_000_000_000, 2_000_000_001, 8_000_000_000])
def test_pressure_handoff_preserves_batches(inputs, monkeypatch, available):
    _worker_memory(monkeypatch, available)
    popped = 0
    pop = prefetch.Ring.pop

    def observe(ring):
        nonlocal popped
        popped += 1
        return pop(ring)

    monkeypatch.setattr(prefetch.Ring, "pop", observe)
    args, kwargs = inputs
    worker = prefetch.prefetch(*args, **kwargs, batches=36, capacity=16*1024**2)
    gold = online(*args, **kwargs)
    try:
        for _ in range(36):
            actual, expected = next(worker), next(gold)
            for index in (0, 1, 3):
                assert torch.equal(actual[index], expected[index])
            assert actual[2] == expected[2]
        assert popped == (36 if available >= 2_000_000_000 else 0)
    finally:
        worker.close()
        gold.close()


def test_base_stops_before_consuming_ram_budget(inputs, monkeypatch):
    import os
    import time
    from pathlib import Path

    _worker_memory(monkeypatch, 8_000_000_000)
    original = os.eventfd
    ready = []

    def capture(value, flags=0):
        fd = original(value, flags)
        if flags & os.EFD_SEMAPHORE:
            ready.append(fd)
        return fd

    def buffered():
        info = Path(f"/proc/self/fdinfo/{ready[0]}").read_text()
        return int(info.split("eventfd-count:")[1].split()[0], 16)

    def wait_for(minimum):
        deadline = time.monotonic()+5
        while buffered() < minimum and time.monotonic() < deadline:
            time.sleep(.01)
        time.sleep(.05)
        return buffered()

    monkeypatch.setattr(os, "eventfd", capture)
    args, kwargs = inputs
    loader = prefetch.prefetch(*args, **kwargs, batches=100, capacity=16*1024**2)
    try:
        next(loader)
        # The first ACK can arrive before or after the initial fill.
        full = wait_for(15)
        assert full in (15, 16)
        for _ in range(full-5):
            next(loader)
        time.sleep(.1)
        assert buffered() == 5
        next(loader)
        assert wait_for(16) == 16
    finally:
        loader.close()
