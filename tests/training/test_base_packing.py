from contextlib import closing
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.data_loaders import dataloader
from nanochat.data_loaders.dataloader import (
    AsyncPrefetchIterator,
    maybe_async_prefetch,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.runtime.training_runtime import synchronize_training_step


class Tokenizer:
    def get_bos_token_id(self):
        return 99

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in documents]


def test_training_timing_sync_only_fences_the_selected_scope(monkeypatch):
    calls = []
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("device", device)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(
        synchronize=lambda: calls.append(("consumer", device)),
    ))

    synchronize_training_step(torch.device("cpu"), scope="consumer")
    synchronize_training_step(device)
    synchronize_training_step(device, scope="consumer")

    assert calls == [("device", device), ("consumer", device)]


class LinearPackingBuffer:
    """Reference policy used before the length index."""

    def __init__(self, documents=()):
        self.documents = list(documents)

    def __len__(self):
        return len(self.documents)

    def append(self, document):
        self.documents.append(document)

    def prepend(self, document):
        self.documents.insert(0, document)

    def pop_best_fit(self, capacity):
        best_index = -1
        best_length = 0
        for index, document in enumerate(self.documents):
            if best_length < len(document) <= capacity:
                best_index, best_length = index, len(document)
        if best_index == -1:
            best_index = min(range(len(self.documents)), key=lambda index: len(self.documents[index]))
        return best_index, self.documents.pop(best_index)


@pytest.mark.parametrize("crop_policy", ["carry_remainder", "shortest"])
def test_indexed_packing_replays_reference_batches_and_snapshot(tmp_path, monkeypatch, crop_policy):
    paths = [tmp_path / f"shard_{index:05d}.parquet" for index in range(2)]
    for index, path in enumerate(paths):
        rows = [" ".join(str(1000 * index + 25 * row + token) for token in range(length))
                for row, length in enumerate([4, 7, 4, 19, 7, 9, 19, 2, 9, 19] * 2)]
        pq.write_table(pa.table({"text": rows}), path, row_group_size=5)
    options = dict(
        B=3, T=12, split="train", device="cpu", tokenizer_batch_size=5, buffer_size=13,
        data_order_seed=42, crop_policy=crop_policy, parquet_paths=list(map(str, paths)),
        parquet_path_weights=[1, 2], parquet_components={str(path): path.stem for path in paths},
    )

    def take_batches(count, state=None):
        with closing(tokenizing_distributed_data_loader_with_state_bos_bestfit(
            Tokenizer(), resume_state_dict=state, **options,
        )) as loader:
            return [(x.tolist(), y.tolist(), snapshot) for x, y, snapshot in (next(loader) for _ in range(count))]

    with monkeypatch.context() as reference:
        reference.setattr(dataloader, "_PackingBuffer", LinearPackingBuffer)
        expected = take_batches(12)
    assert take_batches(12) == expected
    assert take_batches(8, state=expected[3][2]) == expected[4:]


def test_dedicated_copy_stream_requires_async_cuda_prefetch():
    with pytest.raises(ValueError, match="requires a CUDA device"):
        maybe_async_prefetch(iter(()), enabled=True, cuda_prefetch_device="cpu")
    with pytest.raises(ValueError, match="requires async prefetch"):
        maybe_async_prefetch(iter(()), cuda_prefetch_device="cuda")


@pytest.mark.parametrize("crop_policy", ["carry_remainder", "shortest"])
def test_packing_preserves_real_transitions_on_exact_resume(tmp_path, crop_policy):
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["1 2 3 4 5 6 7"], "unused": [42]}), path)
    options = dict(
        B=1, T=3, split="train", device="cpu", tokenizer_batch_size=1, buffer_size=1,
        parquet_paths=[str(path)], parquet_path_weights=[1], data_order_seed=42,
        crop_policy=crop_policy,
    )
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(Tokenizer(), **options)
    x, y, state = next(loader)
    assert (x.tolist(), y.tolist()) == ([[99, 1, 2]], [[1, 2, 3]])
    restored = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        Tokenizer(), resume_state_dict=state, **options
    )
    expected = (
        ([[99, 3, 4]], [[-1, 4, 5]]) if crop_policy == "carry_remainder"
        else ([[99, 1, 2]], [[1, 2, 3]])
    )
    for current in (loader, restored):
        x, y, next_state = next(current)
        assert (x.tolist(), y.tolist()) == expected
        assert next_state["trained_tokens"] == 6
        if crop_policy == "carry_remainder":
            x, y, _ = next(current)
            assert (x.tolist(), y.tolist()) == ([[99, 5, 6]], [[-1, 6, 7]])
        current.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_packing_keeps_pinned_batch_until_dma_finishes(tmp_path):
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["1 2 3 4 5 6 7"]}), path)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        Tokenizer(), B=1, T=3, split="train", device="cuda",
        tokenizer_batch_size=1, buffer_size=1, parquet_paths=[str(path)],
        parquet_path_weights=[1], data_order_seed=42, crop_policy="carry_remainder",
    )
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            torch.cuda._sleep(300_000_000)
            x, y, _ = next(loader)
            first_x, first_y = x.clone(), y.clone()
            second_x, second_y, _ = next(loader)
            assert (first_x.tolist(), first_y.tolist()) == ([[99, 1, 2]], [[1, 2, 3]])
            assert (second_x.tolist(), second_y.tolist()) == ([[99, 3, 4]], [[-1, 4, 5]])
    finally:
        loader.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_prefetch_records_consuming_stream():
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        source = torch.full((1 << 19,), 3, device="cuda")
    with torch.cuda.stream(consumer):
        observed = torch.empty_like(source)

    def items():
        with torch.cuda.stream(producer):
            yield source

    with AsyncPrefetchIterator(items()) as loader:
        with torch.cuda.stream(consumer):
            batch = next(loader)
            torch.cuda._sleep(300_000_000)
            observed.copy_(batch)
            done = consumer.record_event()
        loader.thread.join(timeout=5)
        assert not loader.thread.is_alive()
        pointer = batch.data_ptr()
        del batch
        pending = not done.query()
        with torch.cuda.stream(producer):
            replacement = torch.full_like(source, 17)
        if pending and not done.query():
            assert replacement.data_ptr() != pointer
        consumer.synchronize()
        assert observed.eq(3).all().item()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dedicated_copy_stream_preserves_packed_batch_and_resume_state(tmp_path):
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["1 2 3 4 5 6 7"]}), path)
    options = dict(
        B=1, T=3, split="train", device="cuda", tokenizer_batch_size=1,
        buffer_size=1, parquet_paths=[str(path)], parquet_path_weights=[1], data_order_seed=42,
    )
    producer_streams = []
    source = tokenizing_distributed_data_loader_with_state_bos_bestfit(Tokenizer(), **options)

    def batches():
        try:
            for batch in source:
                producer_streams.append(torch.cuda.current_stream())
                yield batch
        finally:
            source.close()

    with maybe_async_prefetch(batches(), enabled=True, cuda_prefetch_device="cuda") as loader:
        first_x, first_y, resume_state = next(loader)
        second_x, second_y, second_state = next(loader)
        synchronize_training_step(torch.device("cuda"), scope="consumer")
        assert producer_streams[0] != torch.cuda.default_stream()
        assert (first_x.tolist(), first_y.tolist()) == ([[99, 1, 2]], [[1, 2, 3]])
        assert second_state["trained_tokens"] == 6
        fresh = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            Tokenizer(), resume_state_dict=resume_state, **options,
        )
        try:
            resumed_x, resumed_y, resumed_state = next(fresh)
            torch.testing.assert_close(resumed_x, second_x, atol=0, rtol=0)
            torch.testing.assert_close(resumed_y, second_y, atol=0, rtol=0)
            assert resumed_state["trained_tokens"] == second_state["trained_tokens"]
        finally:
            fresh.close()
