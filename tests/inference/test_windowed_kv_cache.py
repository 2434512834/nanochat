from types import SimpleNamespace

import pytest
import torch

from chat.continuous_batching import ContinuousBatchingEngine
from chat.kv_cache import PagePoolExhausted, PrefixKVCache
from chat.windowed_kv_cache import WindowedKVPagePool, WindowedPagedKVBatchView
from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig


def make_model(local_layers=1):
    torch.manual_seed(814)
    model = GPT(GPTConfig(
        sequence_len=32, vocab_size=32, n_layer=local_layers + 1,
        n_head=4, n_kv_head=2, n_embd=32,
    )).eval()
    model.init_weights(embedding_dtype=torch.float32)
    model.compute_dtype = torch.float32
    model.prepare_context(model.config.sequence_len)
    for block in model.transformer.h[:local_layers]:
        block.attn.window_size = (3, 0)
    return model


def make_pool(model, *, local_pages=6):
    return WindowedKVPagePool(
        model, num_pages=12, local_num_pages=local_pages, page_size=4,
        device="cpu", dtype=torch.float32,
    )


def append_and_compare(model, view, histories, chunks):
    lengths = tuple(map(len, chunks))
    tokens = torch.tensor([chunk + [0] * (max(lengths) - len(chunk)) for chunk in chunks])
    view.prepare_append(lengths)
    actual = model(tokens, kv_cache=view)
    for row, (history, chunk) in enumerate(zip(histories, chunks, strict=True)):
        history.extend(chunk)
        expected = model(torch.tensor([history]))[0, -len(chunk):]
        torch.testing.assert_close(actual[row, :len(chunk)], expected, atol=5e-6, rtol=4e-5)


@pytest.mark.parametrize("local_layers", [1, 5])
@torch.inference_mode()
def test_rolling_pages_preserve_ragged_positions_and_prefix_forks(local_layers):
    model = make_model(local_layers)
    pool = make_pool(model)
    first_history, second_history = [], []
    with (
        pool.new_request() as first, pool.new_request() as second,
        PrefixKVCache(pool, max_entries=1) as prefix, attention_backend("sdpa"),
    ):
        view = WindowedPagedKVBatchView([first, second])
        append_and_compare(model, view, [first_history, second_history], [
            [1, 2, 3, 4, 5, 6, 7], [8, 9],
        ])
        append_and_compare(model, view, [first_history, second_history], [
            [10, 11, 12, 13], [14, 15, 16],
        ])
        assert (first.length, second.length) == (11, 5)
        assert (first.local.length, second.local.length) == (3, 5)
        assert pool.allocated_pages == 5
        assert pool.local_pool.allocated_pages == 3
        assert pool.storage_nbytes < pool.full_pool.storage_nbytes * (local_layers + 1)

        old_global_page = first.full.page_ids[-1]
        old_local_page = first.local.page_ids[-1]
        prefix.store(first_history, first)
        with prefix.lookup_exact(first_history) as fork:
            fork_history = first_history.copy()
            append_and_compare(
                model, WindowedPagedKVBatchView([fork]), [fork_history], [[17]],
            )
            assert fork.length == 12 and first.length == 11
            assert first.full.page_ids[-1] == old_global_page != fork.full.page_ids[-1]
            assert first.local.page_ids[-1] == old_local_page != fork.local.page_ids[-1]
            assert len(prefix.evict_lru()) == 1
            assert pool.local_pool.page_refcount(old_local_page) == 1
    assert pool.allocated_pages == pool.local_pool.allocated_pages == 0


@torch.inference_mode()
def test_local_allocation_exhaustion_rolls_back_full_reservation():
    model = make_model()
    pool = make_pool(model, local_pages=1)
    with pool.new_request() as handle, attention_backend("sdpa"):
        view = WindowedPagedKVBatchView([handle])
        history = []
        append_and_compare(model, view, [history], [[1]])
        full_ids, local_ids = handle.full.page_ids, handle.local.page_ids
        with pytest.raises(PagePoolExhausted):
            view.prepare_append(4)
        assert handle.pending is None
        assert handle.length == handle.local.length == 1
        assert handle.full.page_ids == full_ids and handle.local.page_ids == local_ids
        assert pool.allocated_pages == pool.local_pool.allocated_pages == 1
        append_and_compare(model, view, [history], [[2, 3, 4]])


@torch.inference_mode()
def test_global_token_layer_keeps_its_full_history():
    model = make_model(local_layers=2)
    model.transformer.h[0].attn.global_attention_tokens = 2
    pool = make_pool(model)
    assert set(pool.full_layers) == {0, 2}
    assert set(pool.local_layers) == {1}
    with pool.new_request() as handle, attention_backend("sdpa"):
        view = WindowedPagedKVBatchView([handle])
        history = []
        for chunk in ([1, 2, 3, 4], [5, 6, 7, 8], [9, 10]):
            append_and_compare(model, view, [history], [chunk])
        assert handle.length == 10
        assert handle.local.length == 6


@torch.inference_mode()
def test_local_commit_failure_leaves_both_groups_at_previous_position(monkeypatch):
    model = make_model()
    pool = make_pool(model)
    with pool.new_request() as handle, attention_backend("sdpa"):
        view = WindowedPagedKVBatchView([handle])
        history = []
        append_and_compare(model, view, [history], [[1, 2, 3, 4]])
        before = handle.full.page_ids, handle.local.page_ids
        view.prepare_append(1)

        def fail_to_stage(_lengths):
            raise RuntimeError("failed to publish local positions")

        monkeypatch.setattr(view.local_view, "_stage_cache_seqlens", fail_to_stage)
        with pytest.raises(RuntimeError, match="failed to publish local positions"):
            model(torch.tensor([[5]]), kv_cache=view)
        assert handle.pending is None
        assert handle.length == handle.local.length == 4
        assert (handle.full.page_ids, handle.local.page_ids) == before
        assert pool.allocated_pages == pool.local_pool.allocated_pages == 1
        append_and_compare(model, view, [history], [[6]])


def test_continuous_engine_reuses_a_trimmed_local_prefix():
    model = make_model()
    tokenizer = SimpleNamespace(get_stop_token_ids=set)
    prompt = list(range(1, 12))
    with attention_backend("sdpa"), ContinuousBatchingEngine(
        model, tokenizer, num_pages=8, page_size=4, prefill_chunk_size=4,
        prefix_cache_entries=1, local_kv_pages=3,
    ) as engine:
        rows, _ = engine.generate_batch(prompt, max_tokens=3, temperature=0)
        repeated, _ = engine.generate_batch(prompt, max_tokens=3, temperature=0)
        assert rows == repeated
        assert engine.stats()["prefix_exact_hits"] == 1
        assert engine.stats()["local_kv_allocated_pages"] < engine.stats()["pool_allocated_pages"]
    assert engine.pool.allocated_pages == engine.pool.local_pool.allocated_pages == 0
