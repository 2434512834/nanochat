from collections import defaultdict
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from queue import Empty
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from scripts.chat_serve import _Worker, _handler
from test_checkpoint_manager import make_tokenizer, small_config


def _engine(route, device="cpu"):
    tokenizer = make_tokenizer()
    torch.manual_seed(59)
    config = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=32, sequence_len=32,
                       vocab_size=tokenizer.get_vocab_size(), compute_dtype="float32", **route)
    model = GPT(config).eval()
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.04)
    return Engine(model.to(device), tokenizer)


@pytest.mark.parametrize("route", [{}, {"text_profile": "plain"},
                                  {"qsa_budget": 8, "text_profile": "qwen4", "ngram_buckets": 37},
                                  {"attention_variant": "kda+dsa", "sparse_budget": 4}])
def test_continuous_batch_matches_separate_requests_and_releases_slots(route):
    engine = _engine(route)
    queue = ContinuousBatch(engine, 2)
    inputs = [(list(range(10, 17)), 1), ([30, 23, 12, 16, 8, 11, 12], 7),
              ([30, 8, 11, 12, 6, 13, 7, 8], 4)]
    first, long = [queue.submit(*row) for row in inputs[:2]]
    starting = queue.tick()
    assert {event.request_id for event in starting} == {first, long}
    assert first not in queue.active and long in queue.active
    late = queue.submit(*inputs[-1])
    ready = defaultdict(list)
    for event in starting:
        ready[event.request_id].append(event)
    while queue.active or queue.pending:
        for event in queue.tick():
            ready[event.request_id].append(event)
    for request_id, (tokens, limit) in zip((first, long, late), inputs, strict=True):
        expected = list(engine.generate_steps(tokens, max_tokens=limit, temperature=0, enable_tools=False))
        actual = ready[request_id]
        assert [event.token_id for event in actual] == [step.token_ids[0] for step in expected]
        assert [event.finish_reason for event in actual] == [step.finish_reason[0] for step in expected]
        assert actual[-1].elapsed_seconds >= actual[0].time_to_first_token > 0

    cancelled = queue.submit(*inputs[1])
    queue.tick()
    assert queue.cancel(cancelled)
    assert not queue.active and not queue.pending


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("route", [{}, {"attention_variant": "gdn"}, {"use_mla": True},
                                   {"attention_variant": "csa2", "sparse_budget": 4},
                                   {"attention_variant": "gdp+sparse-mqa", "sparse_budget": 4},
                                   {"qsa_budget": 8, "text_profile": "qwen4", "ngram_buckets": 37}])
def test_chunked_prefill_matches_individual_generation(route, device):
    engine = _engine(route, device)
    queue = ContinuousBatch(engine, 3, prefill_chunk_size=2)
    inputs = [list(range(10, 17)), [30, 23, 12, 16, 8, 11, 12], [7, 15, 30, 19]]
    ids = [queue.submit(tokens, 4) for tokens in inputs]
    calls = []
    hook = engine.model.register_forward_pre_hook(
        lambda _, args, kwargs: calls.append((tuple(args[0].shape), kwargs["logits_mode"])), with_kwargs=True)
    try:
        assert queue.tick() == []
        assert calls == [((3, 2), "none")]
        for request in queue.active.values():
            assert request.cache.get_pos() == 2
            assert request.generated == 0 and request.time_to_first_token == 0
            if route.get("attention_variant") == "gdn":
                assert request.cache.kv_layers == ()
                assert len(request.cache.hybrid) == engine.model.config.n_layer
            if route.get("use_mla"):
                assert request.cache.latent
            if route.get("attention_variant") in ("csa2", "gdp+sparse-mqa"):
                assert request.cache.single_kv_head and request.cache.k_cache.size(-2) == 1
        ready = defaultdict(list)
        # On tick two, two partial chunks and a final chunk share the same span.
        for tick in range(2, 8):
            events = queue.tick()
            if tick == 2:
                assert [event.request_id for event in events] == ids[2:]
            for event in events:
                if not ready[event.request_id]:
                    assert tick == (2 if event.request_id == ids[2] else 4)
                ready[event.request_id].append((event.token_id, event.finish_reason))
        assert not queue.active and not queue.pending
        assert all(shape[1] <= 2 for shape, _ in calls)
    finally:
        hook.remove()
    for request_id, tokens in zip(ids, inputs, strict=True):
        expected = engine.generate_steps(tokens, max_tokens=4, temperature=0, enable_tools=False)
        assert ready[request_id] == [(step.token_ids[0], step.finish_reason[0]) for step in expected]


def test_cancel_during_prefill_releases_slot_for_pending_request():
    engine = _engine({"attention_variant": "gdn"})
    for size in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="prefill_chunk_size"):
            ContinuousBatch(engine, 1, prefill_chunk_size=size)
    queue = ContinuousBatch(engine, 1, prefill_chunk_size=1)
    cancelled = queue.submit([10, 11, 12], 3)
    pending = queue.submit([30, 31], 1)
    replacement = queue.submit([40, 41], 1)
    assert queue.tick() == []
    assert queue.cancel(cancelled) and not queue.cancel(cancelled)
    assert queue.cancel(pending)
    assert queue.tick() == []
    assert queue.active[replacement].cache.get_pos() == 1
    event, = queue.tick()
    assert event.request_id == replacement and event.finish_reason
    assert not queue.active and not queue.pending


def test_active_timeout_releases_prefill_cache_for_pending_request(monkeypatch):
    now = 10.
    monkeypatch.setattr("nanochat.continuous_batch.time", SimpleNamespace(monotonic=lambda: now))
    queue = ContinuousBatch(_engine({}), 1, prefill_chunk_size=1, pool_bytes=1 << 20)
    prompt = [10, 11, 12]
    expired = queue.submit(prompt, 2, timeout=1)
    replacement = queue.submit(prompt, 2)
    assert queue.tick() == []
    assert queue.active[expired].cache.get_pos() == 1
    now += 2

    assert queue.tick() == []
    assert queue.take_errors() == {expired: "Request timeout"}
    assert queue.active[replacement].cache.get_pos() == 1
    assert queue.stats["hits"] == 1
    events = []
    while queue.active:
        events.extend(queue.tick())
    assert events and all(event.request_id == replacement for event in events)
    assert events[-1].finish_reason


def test_idle_worker_blocks_on_queue_without_ticking_scheduler(monkeypatch):
    scheduler = SimpleNamespace(max_pending=2, tick=Mock())
    worker = _Worker(scheduler, batch_wait=0)

    def wait_for_request(block=True, timeout=None):
        assert block and timeout > 0
        worker.stop.set()
        raise Empty

    wait = Mock(side_effect=wait_for_request)
    monkeypatch.setattr(worker.incoming, "get", wait)
    worker.run()

    wait.assert_called_once()
    scheduler.tick.assert_not_called()


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_streaming_http_entry_point(chunk_size):
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype, config.sequence_len = "float32", 32
    model = GPT(config).eval()
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    worker = _Worker(ContinuousBatch(Engine(model, tokenizer), 2, prefill_chunk_size=chunk_size), batch_wait=0)
    inference = Thread(target=worker.run, daemon=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(worker, tokenizer, 8, "test-model")) as server:
        serving = Thread(target=server.serve_forever, daemon=True)
        serving.start()
        inference.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("GET", "/")
            page = connection.getresponse()
            assert page.status == 200
            assert b"/v1/chat/completions" in page.read()
            for endpoint in ("/health", "/v1/models"):
                connection.request("GET", endpoint)
                reply = connection.getresponse()
                assert reply.status == 200
                assert json.loads(reply.read())
            connection.request("GET", "/metrics")
            reply = connection.getresponse()
            metrics = json.loads(reply.read())
            assert reply.status == 200 and metrics["cuda_memory"] is None
            assert metrics["active_requests"] == metrics["queued_requests"] == 0

            endpoint = "/v1/chat/completions"
            headers = {"Content-Type": "application/json"}
            chat = {
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"},
                    {"role": "user", "content": "again"},
                ],
                "max_completion_tokens": 4,
            }
            for invalid in (
                '{"model":"test-model","model":"other"}',
                json.dumps({**chat, "max_completion_tokens": float("nan")}),
                json.dumps({**chat, "messages": chat["messages"][:-1]}),
                json.dumps({**chat, "temperature": -1}),
            ):
                connection.request("POST", endpoint, invalid, headers)
                reply = connection.getresponse()
                assert reply.status == 400
                assert json.loads(reply.read())["error"]["message"]

            for endpoint, fields in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": [float("inf")]}]}),
                ("/v1/completions", {"prompt": "hello", "temperature": float("-inf")}),
            ):
                invalid = json.dumps({"model": "test-model", **fields})
                for body in (invalid, invalid.replace("Infinity", "1e999")):
                    connection.request("POST", endpoint, body, headers)
                    reply = connection.getresponse()
                    assert reply.status == 400
                    assert json.loads(reply.read())["error"]["message"] == "JSON numbers must be finite"

            endpoint = "/v1/chat/completions"
            connection.request("POST", endpoint, json.dumps(chat), headers)
            reply = connection.getresponse()
            assert reply.status == 200
            result = json.loads(reply.read())
            assert result["object"] == "chat.completion"
            assert 0 <= result["nanochat_metrics"]["ttft_seconds"] <= result["nanochat_metrics"]["elapsed_seconds"]
            assert "cuda_memory" not in result["nanochat_metrics"]
            choice, = result["choices"]
            assert choice["finish_reason"] in ("length", "stop")
            assert result["usage"]["prompt_tokens"] == len(tokenizer.render_for_completion({
                "messages": [*chat["messages"], {"role": "assistant", "content": ""}],
            }))

            connection.request("POST", endpoint, json.dumps({**chat, "stream": True}), headers)
            reply = connection.getresponse()
            assert reply.status == 200
            assert reply.headers["Content-Type"] == "text/event-stream"
            events = [line.removeprefix("data: ") for line in reply.read().decode().splitlines() if line]
            assert events[-1] == "[DONE]"
            chunks = [json.loads(event)["choices"][0] for event in events[:-1]]
            assert chunks[0]["delta"] == {"role": "assistant"}
            assert chunks[-1]["finish_reason"] == choice["finish_reason"]
            assert "".join(chunk["delta"].get("content", "") for chunk in chunks) == choice["message"]["content"]

            connection.request("POST", "/v1/completions", json.dumps({
                "model": "test-model", "prompt": "hello", "max_tokens": 1,
            }), headers)
            reply = connection.getresponse()
            assert reply.status == 200
            assert isinstance(json.loads(reply.read())["choices"][0]["text"], str)
        finally:
            connection.close()
            worker.stop.set()
            server.shutdown()
            serving.join(timeout=5)
            inference.join(timeout=5)
