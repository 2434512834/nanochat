"""Byte accounting, interruption and nested iteration independent of CUDA availability."""
import os
import subprocess
import sys

import pytest
import torch

from nanochat import prefetch, prefetch_budget, stage_ring
from nanochat.stage_prefetch import Matrix, batches

pytestmark = pytest.mark.skipif(not prefetch.SUPPORTED, reason="Linux shared memory required")
MiB = 1024**2


def test_effective_capacity(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(prefetch_budget, "memory_limits", lambda: (16*1024**3, 9*1024**3))
    total, local = prefetch_budget.limits()
    assert total == int(12.8*1024**3)
    assert local == int(3.2*1024**3)


def test_process_and_nested_leases(monkeypatch, tmp_path):
    # Use a test namespace so a running training job cannot affect the assertions.
    monkeypatch.setattr(prefetch_budget, "limits", lambda: (8*MiB, 4*MiB))
    monkeypatch.setattr(prefetch_budget.Budget, "directory", tmp_path, raising=False)
    with prefetch_budget.Budget() as a, prefetch_budget.Budget() as b:
        assert a.resize(3*MiB)
        assert not b.resize(2*MiB)
        assert b.resize(MiB)
        code = """
from nanochat import prefetch_budget as p
import os, sys
from pathlib import Path
p.Budget.directory = Path(sys.argv[1])
p.limits = lambda: (8*1024**2, 8*1024**2)
c = p.Budget()
assert not c.resize(5*1024**2)
assert c.resize(4*1024**2)
os._exit(0)
"""
        subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=10)
        with prefetch_budget.Budget(owner=os.getpid()+1) as d:
            assert d.resize(4*MiB)  # crash recovery
        a.resize(0)
        assert b.resize(4*MiB)


@pytest.mark.parametrize("pressure", [True, False])
def test_ring_reuse_and_direct_handoff(monkeypatch, pressure):
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "12")
    monkeypatch.setattr(prefetch_budget, "limits", lambda: (16384, 16384))
    monkeypatch.setattr(stage_ring, "memory_limits", lambda: (16384, 0 if pressure else 16384))
    def rows():
        for i in range(50):
            yield i, Matrix([[i] * (4096 if i % 7 == 0 else 100)])
    outer = batches(rows(), "cpu")
    assert next(outer)[0] == 0
    for i, (key, tensor) in enumerate(batches(rows(), "cpu")):
        assert key == i and tensor.dtype == torch.long and (tensor == i).all()
    assert i == 49
    assert next(outer)[0] == 1
    outer.close()


def test_worker_error_then_new_session(monkeypatch):
    monkeypatch.setenv("NANOCHAT_PREFETCH_BATCHES", "2")
    it = batches(iter([(1, Matrix([[1]])), (2, Matrix([["bad"]]))]), "cpu")
    assert next(it)[1].item() == 1
    with pytest.raises(RuntimeError, match="CPU prefetch worker failed"):
        next(it)
    assert list(batches(iter([(1, Matrix([[7]]))]), "cpu"))[0][1].item() == 7


def test_base_under_full_shared_budget(tmp_path, monkeypatch):
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as online
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tiktoken
    from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN

    monkeypatch.setattr(prefetch_budget.Budget, "directory", tmp_path/"leases")
    monkeypatch.setattr(prefetch_budget, "limits", lambda: (MiB, MiB))
    tok = RustBPETokenizer(tiktoken.Encoding(
        "prefetch-direct", pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={name: 256 + i for i, name in enumerate(SPECIAL_TOKENS)},
    ), "<|bos|>")
    (tmp_path/"train").mkdir()
    pq.write_table(pa.table({"text": ["text " * (i+1) for i in range(32)]}), tmp_path/"train"/"data.parquet")
    args = (tok, 2, 64)
    kwargs = dict(device="cpu", data_dir=tmp_path, split="train", buffer_size=16)
    with prefetch_budget.Budget() as outer:
        assert outer.resize(MiB)
        reference = online(*args, **kwargs)
        loader = prefetch.prefetch(*args, **kwargs, capacity=MiB, batches=12)
        try:
            for i in range(10):
                if i == 4:
                    outer.resize(0)
                a, b, state = next(loader)
                x, y, expected = next(reference)
                assert torch.equal(a, x) and torch.equal(b, y) and state == expected
        finally:
            loader.close()
            reference.close()
    assert not list((tmp_path/"leases").iterdir())
