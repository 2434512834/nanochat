"""Bounded prefetch, replay from consumer state, and worker error propagation."""
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tiktoken
import torch

from nanochat import prefetch
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as online
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN


def test_ring_wraparound_and_rank_budget():
    assert prefetch.ring_capacity(1000, 4) == 200
    buf = bytearray(11)
    writer, reader = prefetch.Ring(buf), prefetch.Ring(buf)
    for size in (5, 8, 9, 11, 3):
        data = bytes(range(size))
        writer.write(data)
        assert reader.read(size) == data


@pytest.fixture
def inputs(tmp_path):
    if not prefetch.SUPPORTED:
        pytest.skip("Linux Python with memfd_create and eventfd required")
    tokenizer = RustBPETokenizer(tiktoken.Encoding(
        "prefetch-bytes", pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={name: 256 + i for i, name in enumerate(SPECIAL_TOKENS)},
    ), "<|bos|>")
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


def test_oversize_batch_fails_instead_of_skipping(inputs):
    args, kwargs = inputs
    with pytest.raises(RuntimeError, match="Batch requires"):
        next(prefetch.prefetch(*args, **kwargs, batches=2, capacity=100))
