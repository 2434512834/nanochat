from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from chat.continuous_batching import ContinuousBatchingEngine
from chat.kv_cache import PagePoolExhausted, PrefixKVCache
from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from tasks.runtime_bench import benchmark_variant


def request(phase, token=None):
    return SimpleNamespace(phase=phase, decode_token=token, output=Queue(), cancelled=Event())


def test_decode_precedes_prefill_and_leaves_only_remaining_token_budget():
    engine = ContinuousBatchingEngine.__new__(ContinuousBatchingEngine)
    engine.batch_token_budget = 4
    engine._prefill_cursor = 0
    engine.hybrid_batching = False
    engine._stop = Event()
    calls = []
    engine._decode_with_page_backpressure = lambda requests: calls.append(("decode", requests))
    engine._prefill_one_chunk = lambda item, limit: calls.append(("prefill", item, limit))

    decoding = request("decode", 5)
    slow_reader = request("decode", 6)
    for _ in range(2):
        slow_reader.output.put(object())
    prefilling = request("prefill")
    next_prefill = request("prefill")
    snapshot = [prefilling, decoding, slow_reader, next_prefill]

    engine._run_scheduled_batches(snapshot)
    engine._run_scheduled_batches(snapshot)

    assert calls == [
        ("decode", [decoding]),
        ("prefill", prefilling, 3),
        ("decode", [decoding]),
        ("prefill", next_prefill, 3),
    ]


def test_cancelled_or_done_requests_do_not_use_generation_budget():
    engine = ContinuousBatchingEngine.__new__(ContinuousBatchingEngine)
    engine.batch_token_budget = 3
    engine._prefill_cursor = 0
    engine.hybrid_batching = False
    engine._stop = Event()
    calls = []
    engine._decode_with_page_backpressure = lambda requests: calls.append(("decode", requests))
    engine._prefill_one_chunk = lambda item, limit: calls.append(("prefill", item, limit))

    cancelled = request("decode", 7)
    cancelled.cancelled.set()
    waiting = request("prefill")
    engine._run_scheduled_batches([request("done"), cancelled, waiting])
    assert calls == [("decode", []), ("prefill", waiting, 3)]


class TestTokenizer:
    def get_stop_token_ids(self):
        return set()


def test_staggered_benchmark_reports_prefix_queue_and_page_metrics():
    args = SimpleNamespace(
        warmup=1, iterations=2, max_new_tokens=5, seed=42,
        requests_per_iteration=5, request_interval_ms=0.25, short_prompt_tokens=4,
        prefix_cache="partial", prefix_prime_tokens=2, temperature=0.7, top_k=4, top_p=0.9,
        raw_samples=True,
    )
    with ContinuousBatchingEngine(
        make_tiny_model(), TestTokenizer(), max_batch_size=2, page_size=4, num_pages=16,
        prefill_chunk_size=2, hybrid_batching=True, prefix_cache_entries=4, record_kv_usage=True,
    ) as engine:
        routes = set()
        row = benchmark_variant(engine, [1, 2, 3, 4, 5, 6], batch_size=2, args=args, device="cpu", routes=routes)
    assert row["requests"] == row["ttft_samples"] == row["queue_time_samples"] == row["stream_request_latency_samples"] == 10
    assert row["itl_samples"] == 40
    assert row["generated_tokens"] == 50
    assert row["prefix_longest_hits"] >= 2
    assert row["requests_per_sec"] > 0
    assert 0 <= row["queue_time_p50_sec"] <= row["queue_time_p99_sec"]
    assert all(latency >= queue for latency, queue in zip(
        row["raw_seconds"]["stream_request_latency"], row["raw_seconds"]["queue_time"], strict=True
    ))
    assert row["runtime_stats"]["kv_peak_allocated_pages"] > 0
    assert row["runtime_stats"]["kv_peak_active_fragmentation_tokens"] > 0
    assert "paged_sdpa" in routes


def test_partial_prefix_only_copies_the_new_prompt_logits(monkeypatch):
    model = make_tiny_model()
    tokenizer = TestTokenizer()
    prompt = [1, 2, 3]
    extended = prompt + [4, 5]
    clone_sizes = []
    clone_payload = PrefixKVCache._clone_payload

    def count_clone(payload):
        if isinstance(payload, torch.Tensor):
            clone_sizes.append(payload.numel())
        return clone_payload(payload)

    monkeypatch.setattr(PrefixKVCache, "_clone_payload", staticmethod(count_clone))
    options = dict(max_tokens=3, temperature=0)
    with ContinuousBatchingEngine(model, tokenizer, prefix_cache_entries=2) as engine:
        original, _ = engine.generate_batch(prompt, **options)
        clone_sizes.clear()
        repeated, _ = engine.generate_batch(prompt, **options)
        assert repeated == original
        assert clone_sizes == [model.config.vocab_size]

        clone_sizes.clear()
        partial, _ = engine.generate_batch(extended, **options)
        assert clone_sizes == [model.config.vocab_size]
        assert engine.stats()["prefix_exact_hits"] == 1
        assert engine.stats()["prefix_longest_hits"] == 1

        with engine.prefix_cache.lookup_exact(extended, cache_namespace=engine.prefix_cache_namespace) as handle:
            engine.prefix_cache.store(extended, handle, cache_namespace=engine.prefix_cache_namespace)
        clone_sizes.clear()
        fallback, _ = engine.generate_batch(extended, **options)
        assert fallback == partial
        assert clone_sizes == [model.config.vocab_size]
        assert engine.stats()["prefix_longest_hits"] == 2

    with ContinuousBatchingEngine(model, tokenizer, prefix_cache_entries=0) as engine:
        uncached, _ = engine.generate_batch(extended, **options)
    assert partial == uncached


def test_batched_greedy_preserves_order_ties_and_rng(monkeypatch):
    monkeypatch.setenv("NANOCHAT_ENABLE_BATCHED_GREEDY", "1")
    logits = torch.tensor([[0.0, 4.0, 4.0, -1.0], [0.0, 0.0, 2.0, -1.0]])
    requests = [
        SimpleNamespace(
            phase="decode", cancelled=Event(), temperature=0.0, logits_softcap=0.0,
            repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
            top_k=1, top_p=0.8, current_tokens=[], rng=torch.Generator().manual_seed(seed),
        )
        for seed in (42, 43)
    ]
    with ContinuousBatchingEngine(make_tiny_model(), TestTokenizer()) as engine:
        before = [request.rng.get_state() for request in requests]
        assert engine._sample_decode_rows(requests, logits) == [1, 2]
        assert all(torch.equal(state, request.rng.get_state()) for state, request in zip(before, requests, strict=True))
        requests[0].cancelled.set()
        requests[1].temperature = 0.8
        expected = engine._sample_tensor(requests[1], logits[1]).item()
        requests[1].rng.set_state(before[1])
        assert engine._sample_decode_rows(requests, logits) == [None, expected]


def make_tiny_model():
    model = GPT(
        GPTConfig(
            sequence_len=24,
            vocab_size=32,
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            n_embd=16,
            attention_pattern="full",
            local_attention_window=0,
            global_attention_tokens=0,
        )
    ).eval()
    model.init_weights()
    return model


def test_budget_cannot_be_smaller_than_decode_capacity():
    with pytest.raises(ValueError, match="batch_token_budget"):
        ContinuousBatchingEngine(None, None, max_batch_size=3, batch_token_budget=2)


def test_slow_stream_blocks_scheduler_until_reader_drains(monkeypatch):
    with ContinuousBatchingEngine(make_tiny_model(), TestTokenizer(), prefix_cache_entries=0) as engine:
        waiting = Event()
        wait = engine._wake_worker.wait

        def observe_wait():
            waiting.set()
            return wait()

        monkeypatch.setattr(engine._wake_worker, "wait", observe_wait)
        handle = engine.submit([1, 2, 3], max_tokens=6, temperature=0)
        assert waiting.wait(timeout=5)
        assert handle._request.output.qsize() == 2
        assert len(list(handle)) == 6
        assert handle.wait(timeout=5)


def test_budget_limits_real_prefill_forwards_and_benchmark_reports_stream_timings(monkeypatch):
    model = make_tiny_model()
    forward = model.forward
    prefill_widths = []

    def record_prefill(ids, **kwargs):
        # A prompt of length 7 always starts with a non-final prefill chunk under this budget.
        if kwargs.get("skip_logits"):
            prefill_widths.append(ids.size(1))
        return forward(ids, **kwargs)

    monkeypatch.setattr(model, "forward", record_prefill)
    with ContinuousBatchingEngine(
        model,
        TestTokenizer(),
        max_batch_size=2,
        page_size=4,
        num_pages=32,
        prefill_chunk_size=6,
        batch_token_budget=3,
        prefix_cache_entries=0,
    ) as engine:
        row = benchmark_variant(
            engine,
            [1, 2, 3, 4, 5, 6, 7],
            batch_size=2,
            args=SimpleNamespace(warmup=0, iterations=1, max_new_tokens=4, seed=42),
            device=torch.device("cpu"),
        )
        assert prefill_widths and max(prefill_widths) == 3
        assert row["generated_tokens"] == 8
        assert row["tok_per_sec"] > 0
        assert row["ttft_p95_sec"] > 0
        assert row["itl_p95_sec"] > 0
        assert row["stream_request_latency_p95_sec"] >= row["ttft_p95_sec"]
        assert row["batch_latency_p95_sec"] >= 0
        assert "request_latency_p95_sec" not in row
        assert row["runtime_stats"]["prefill_tokens"] == 14
        assert row["runtime_stats"]["batch_token_budget"] == 3

def test_default_budget_preserves_prefill_chunk_size_when_decode_is_active():
    model = make_tiny_model()
    with ContinuousBatchingEngine(
        model, TestTokenizer(), max_batch_size=4, prefill_chunk_size=6, prefix_cache_entries=0
    ) as engine:
        assert engine.batch_token_budget == 10
        assert engine.batch_token_budget - (engine.max_batch_size - 1) >= engine.prefill_chunk_size

def collect_hybrid_results(model, *, hybrid_batching):
    rows = [[1], [2, 3, 4, 5, 6, 7, 8, 9, 10]]
    with ContinuousBatchingEngine(
        model,
        TestTokenizer(),
        max_batch_size=2,
        num_pages=16,
        page_size=4,
        prefill_chunk_size=4,
        batch_token_budget=6,
        prefix_cache_entries=0,
        hybrid_batching=hybrid_batching,
        record_decode_events=True,
    ) as engine:
        handles = engine.submit_batch(rows, max_tokens=7, temperature=0)
        outputs = [[tokens[0] for tokens, _ in handle] for handle in handles]
        return outputs, engine.stats()


def test_hybrid_reuses_real_paged_forward_for_ragged_queries(monkeypatch):
    model = make_tiny_model()
    forward = model.forward
    mixed_shapes = []

    def capture_forward(ids, **kwargs):
        lengths = kwargs["kv_cache"].query_lengths
        if len(lengths) > 1 and lengths[-1] > lengths[0]:
            mixed_shapes.append((lengths, ids.numel(), kwargs.get("logits_row_indices")))
        return forward(ids, **kwargs)

    monkeypatch.setattr(model, "forward", capture_forward)
    expected, _ = collect_hybrid_results(model, hybrid_batching=False)
    actual, stats = collect_hybrid_results(model, hybrid_batching=True)
    assert actual == expected
    assert mixed_shapes
    assert all(lengths[0] == 1 and padded <= 6 for lengths, padded, _ in mixed_shapes)
    assert any(selected == (0,) for _, _, selected in mixed_shapes)
    assert stats["mixed_padded_tokens"] > 0
    assert stats["mixed_calls"] == sum(event["mixed"] for event in stats["decode_events"])
    assert stats["prefill_tokens"] == 10
    assert stats["decode_rows"] == 12


def test_hybrid_page_failure_retries_as_separate_forwards(monkeypatch):
    model = make_tiny_model()
    original = ContinuousBatchingEngine._run_model

    def fail_mixed(self, ids, requests, **kwargs):
        if kwargs.get("append_lengths") is not None:
            raise PagePoolExhausted("test page pressure")
        return original(self, ids, requests, **kwargs)

    monkeypatch.setattr(ContinuousBatchingEngine, "_run_model", fail_mixed)
    expected, _ = collect_hybrid_results(model, hybrid_batching=False)
    results, stats = collect_hybrid_results(model, hybrid_batching=True)
    assert results == expected
    assert stats["mixed_page_fallbacks"] > 0
    assert stats["mixed_calls"] == 0
    assert stats["failed"] == 0


def test_forced_fa3_policy_skips_hybrid_ragged_forward(monkeypatch):
    engine = ContinuousBatchingEngine.__new__(ContinuousBatchingEngine)
    engine.batch_token_budget = 4
    engine.hybrid_batching = True
    engine._prefill_cursor = 0
    engine._stop = Event()
    calls = []
    monkeypatch.setattr(engine, "_decode_with_page_backpressure", lambda reqs: calls.append("decode"))
    monkeypatch.setattr(engine, "_prefill_one_chunk", lambda req, budget: calls.append(budget))
    # This test checks scheduler selection, not availability of Hopper kernels.
    import nanochat.model.flash_attention as attention

    monkeypatch.setattr(attention, "HAS_FA3", True)
    with attention_backend("fa3"):
        engine._run_scheduled_batches([request("decode", 2), request("prefill")])
    assert calls == ["decode", 3]

def test_hybrid_rolls_back_real_reservations_before_retry():
    model = make_tiny_model()
    with ContinuousBatchingEngine(
        model,
        TestTokenizer(),
        max_batch_size=2,
        page_size=4,
        num_pages=2,
        prefill_chunk_size=4,
        batch_token_budget=8,
        hybrid_batching=True,
        prefix_cache_entries=0,
    ) as engine:
        output, _ = engine.generate_batch_rows(
            [[1, 2, 3, 4], [5, 6, 7, 8, 9]], max_tokens=2, temperature=0
        )
        assert [len(row) for row in output] == [6, 7]
        assert engine.stats()["mixed_page_fallbacks"] == 1
        assert engine.stats()["pool_allocated_pages"] == 0


def test_mixed_length_benchmark_counts_output_after_each_prompt():
    model = make_tiny_model()
    with ContinuousBatchingEngine(
        model,
        TestTokenizer(),
        max_batch_size=2,
        page_size=4,
        num_pages=16,
        prefill_chunk_size=4,
        hybrid_batching=True,
        prefix_cache_entries=0,
    ) as engine:
        row = benchmark_variant(
            engine,
            [1, 2, 3, 4, 5, 6, 7],
            batch_size=2,
            args=SimpleNamespace(warmup=0, iterations=1, max_new_tokens=4, seed=42, short_prompt_tokens=1),
            device=torch.device("cpu"),
        )
        assert row["short_prompt_tokens"] == 1
        assert row["generated_tokens"] == 8
        assert row["runtime_stats"]["prefill_tokens"] == 8
        assert row["runtime_stats"]["mixed_calls"] > 0
