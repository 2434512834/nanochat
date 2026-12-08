import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.data_loaders.dataloader import (
    AsyncPrefetchIterator,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)


class Tokenizer:
    def get_bos_token_id(self):
        return 99

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in documents]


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
