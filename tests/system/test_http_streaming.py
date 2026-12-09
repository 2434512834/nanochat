import http.client
import json
import socket
import struct
import time
from threading import Event, Thread

import pytest
import tiktoken
import torch

from chat import continuous_batching
from chat.serve_http import NanoChatHandler, NanoChatHTTPServer
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.tokenizer.tokenizer import SPLIT_PATTERN, TOKENIZER_ADDED_TOKENS, RustBPETokenizer

pytestmark = pytest.mark.system


@pytest.fixture
def running_server():
    ranks = {bytes([i]): i for i in range(256)}
    ranks[b"th"] = 256
    tokenizer = RustBPETokenizer(
        tiktoken.Encoding(
            name="http_fixture",
            pat_str=SPLIT_PATTERN,
            mergeable_ranks=ranks,
            special_tokens={token: 257 + i for i, token in enumerate(TOKENIZER_ADDED_TOKENS)},
        )
    )
    model = GPT(
        GPTConfig(
            sequence_len=128,
            vocab_size=tokenizer.get_vocab_size(),
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            n_embd=16,
        )
    ).eval()
    model.init_weights()
    with continuous_batching.ContinuousBatchingEngine(
        model, tokenizer, max_batch_size=2, page_size=8, num_pages=40, prefix_cache_entries=0
    ) as engine:
        with NanoChatHTTPServer(("127.0.0.1", 0), NanoChatHandler) as server:
            for name, value in {
                "engine": engine,
                "tokenizer": tokenizer,
                "source": "test",
                "model_tag": "fixture",
                "step": 0,
                "checkpoint_sha256": None,
                "tokenizer_fingerprint": None,
                "max_tokens": 12,
                "max_client_max_tokens": 20,
                "max_body_bytes": 8192,
                "max_prompt_chars": 1000,
                "max_context_tokens": 128,
                "max_sessions": 4,
                "max_session_messages": 10,
                "max_session_chars": 1000,
                "summary_compression_tokens": 0,
                "temperature": 0.0,
                "top_k": 0,
                "top_p": 1.0,
                "logits_softcap": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "seed": 42,
                "openai_model": "fixture",
                "stateless": False,
                "continuous_batching": True,
                "cors_origin": "",
                "api_key": None,
                "quiet": True,
            }.items():
                setattr(server, name, value)
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                yield server, engine
            finally:
                server.shutdown()
                worker.join(timeout=5)
                assert not worker.is_alive()


def _request(server, max_tokens):
    connection = http.client.HTTPConnection(*server.server_address, timeout=10)
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
            "max_tokens": max_tokens,
            "session_id": "new-session",
        }
    )
    connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        error = response.read()
        connection.close()
        pytest.fail(f"unexpected HTTP {response.status}: {error!r}")
    assert response.getheader("Content-Type").startswith("text/event-stream")
    return connection, response


def _events(response):
    while line := response.readline():
        if line.startswith(b"data: "):
            value = line[6:].strip()
            if value == b"[DONE]":
                yield "[DONE]"
                return
            yield json.loads(value)


def _post_json(server, path, payload):
    connection = http.client.HTTPConnection(*server.server_address, timeout=10)
    try:
        connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


@pytest.mark.parametrize("path", ["/chat", "/v1/chat/completions"])
def test_http_self_consistency_returns_one_winner_and_counts_all_tokens(running_server, monkeypatch, path):
    server, engine = running_server
    calls = []

    def complete(tokens, *, num_samples, include_terminal_tokens=False, **kwargs):
        calls.append((num_samples, include_terminal_tokens, kwargs))
        tails = [[], [49], [50, 51], [52] * kwargs["max_tokens"], [49]]
        assert num_samples == len(tails)
        if include_terminal_tokens:
            for index, tail in enumerate(tails):
                if index != 3:
                    tail.append(server.tokenizer.get_eos_token_id())
        return [tokens + tail for tail in tails], None

    monkeypatch.setattr(engine, "generate_batch", complete)
    prompt = {"prompt": "Solve"} if path == "/chat" else {"messages": [{"role": "user", "content": "Solve"}]}
    status, payload = _post_json(server, path, {**prompt, "self_consistency": True})
    assert status == 200 and payload["answer"] == "1"
    assert payload["self_consistency"] == {
        "enabled": True, "sample_count": 5, "valid_sample_count": 3, "invalid_sample_count": 2,
        "truncated_sample_count": 1,
        "winning_count": 2, "agreement_rate": 0.4, "min_agreement": 0.6, "consensus": False,
        "selected_index": 1, "answer_extraction_mode": "full_response",
    }
    assert calls[0][:2] == (5, True) and calls[0][2]["temperature"] == 0.7
    total = server.max_tokens + 8
    if path == "/chat":
        assert payload["response"] == "1" and payload["completion_tokens"] == total
        assert server.sessions[payload["session_id"]].conversation_messages[-1]["content"] == "1"
    else:
        assert len(payload["choices"]) == 1 and payload["choices"][0]["finish_reason"] == "stop"
        assert payload["choices"][0]["message"]["content"] == "1"
        assert payload["usage"]["completion_tokens"] == total
        assert payload["usage"]["total_tokens"] == payload["usage"]["prompt_tokens"] + total
        assert payload["nanochat"]["sampling_identity"]["sampling"]["num_samples"] == 5


@pytest.mark.parametrize("path", ["/chat", "/v1/chat/completions"])
def test_http_no_winner_returns_null_answer_and_no_turn(running_server, monkeypatch, path):
    server, engine = running_server
    monkeypatch.setattr(engine, "generate_batch", lambda tokens, **kw: ([tokens] * kw["num_samples"], None))
    prompt = {"prompt": "Solve"} if path == "/chat" else {"messages": [{"role": "user", "content": "Solve"}]}
    status, payload = _post_json(server, path, {**prompt, "self_consistency": True, "session_id": "empty-vote"})
    assert status == 200 and payload["answer"] is None
    assert payload["self_consistency"]["selected_index"] is None
    assert not server.sessions["empty-vote"].conversation_messages
    if path == "/chat":
        assert payload["response"] is None
    else:
        assert payload["choices"] == []


def test_openai_keeps_independent_n_with_voting_disabled(running_server, monkeypatch):
    server, engine = running_server

    def complete(tokens, *, num_samples, **kwargs):
        assert num_samples == 2 and "include_terminal_tokens" not in kwargs
        return [tokens + [49], tokens + [50]], None

    monkeypatch.setattr(engine, "generate_batch", complete)
    status, payload = _post_json(server, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Solve"}], "n": 2, "self_consistency": False,
    })
    assert status == 200 and "self_consistency" not in payload
    assert [choice["message"]["content"] for choice in payload["choices"]] == ["1", "2"]
    assert payload["usage"]["completion_tokens"] == 4


@pytest.mark.parametrize("extra", [
    {"n": 2}, {"stream": True}, {"response_format": {"type": "json_object"}}, {"temperature": 0},
    {"self_consistency_samples": 1}, {"self_consistency_min_agreement": -1},
])
def test_openai_rejects_self_consistency_conflicts(running_server, extra):
    server, _engine = running_server
    status, _payload = _post_json(server, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Solve"}], "self_consistency": True, **extra,
    })
    assert status == 400


def test_package_digest_is_exposed_in_health(running_server):
    server, _ = running_server
    server.deployment_artifact_sha256 = "sha256:" + "a" * 64
    connection = http.client.HTTPConnection(*server.server_address, timeout=10)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["deployment_artifact_sha256"] == server.deployment_artifact_sha256
    finally:
        connection.close()


@pytest.mark.parametrize(("generated", "expected_status"), [("{}", 200), ("xx", 422)])
def test_structured_completion_validates_before_writing(running_server, monkeypatch, generated, expected_status):
    server, engine = running_server
    values = iter(generated.encode())

    def sample(logits, *args, **kwargs):
        return torch.tensor([[next(values)]], device=logits.device)

    monkeypatch.setattr(continuous_batching, "sample_next_token", sample)
    connection = http.client.HTTPConnection(*server.server_address, timeout=10)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps({
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 2, "response_format": {"type": "json_object"},
        }), {"Content-Type": "application/json"})
        response = connection.getresponse()
        result = json.loads(response.read())
        assert response.status == expected_status
        if expected_status == 200:
            assert result["choices"][0]["message"]["content"] == generated
        else:
            assert result == {"error": "model output failed structured response validation"}
        assert engine.pool.allocated_pages == 0
    finally:
        connection.close()


def test_sse_merges_utf8_tokens_and_emits_finish_before_done(running_server, monkeypatch):
    server, engine = running_server
    values = iter("你".encode())

    def sample(logits, *args, **kwargs):
        return torch.tensor([[next(values)]], device=logits.device)

    monkeypatch.setattr(continuous_batching, "sample_next_token", sample)
    connection, response = _request(server, 3)
    try:
        events = list(_events(response))
    finally:
        connection.close()
    assert events.pop() == "[DONE]"
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert "".join(event["choices"][0]["delta"].get("content", "") for event in events) == "你"
    assert events[-1]["choices"][0]["finish_reason"] == "length"
    assert all("usage" not in event for event in events)
    assert "new-session" in server.sessions
    assert engine.pool.allocated_pages == 0


def test_client_disconnect_cancels_paged_request_and_server_stays_live(running_server, monkeypatch):
    server, engine = running_server
    ready = Event()
    release = Event()
    sampled = 0

    def sample(logits, *args, **kwargs):
        nonlocal sampled
        sampled += 1
        if sampled == 2:
            ready.set()
            if not release.wait(10):
                raise RuntimeError("test client did not release the in-flight decode")
        return torch.tensor([[ord("x")]], device=logits.device)

    monkeypatch.setattr(continuous_batching, "sample_next_token", sample)
    connection, response = _request(server, 12)
    try:
        for event in _events(response):
            if event["choices"][0]["delta"].get("content") == "x":
                break
        assert ready.wait(5)
        # http.client transfers the socket to the response on HTTP/1.0.
        raw_socket = response.fp.raw._sock
        raw_socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        response.close()
        connection.close()
    finally:
        release.set()
        connection.close()

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if engine.stats()["cancelled"] == 1 and engine.pool.allocated_pages == 0:
            break
        time.sleep(0.01)
    assert engine.stats()["cancelled"] == 1
    assert engine.pool.allocated_pages == 0
    probe = http.client.HTTPConnection(*server.server_address, timeout=5)
    try:
        probe.request("GET", "/health")
        health = probe.getresponse()
        assert health.status == 200
        assert json.loads(health.read())["ok"]
    finally:
        probe.close()
