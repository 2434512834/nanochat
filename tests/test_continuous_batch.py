from collections import defaultdict
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from threading import Thread

import pytest
import torch

from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from scripts.chat_serve import _Worker, _handler
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("route", [{}, {"qsa_budget": 8, "text_profile": "qwen4", "ngram_buckets": 37},
                                  {"attention_variant": "kda+dsa", "sparse_budget": 4}])
def test_continuous_batch_matches_separate_requests_and_releases_slots(route):
    tokenizer = make_tokenizer()
    torch.manual_seed(59)
    config = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=32, sequence_len=32,
                       vocab_size=tokenizer.get_vocab_size(), compute_dtype="float32", **route)
    model = GPT(config).eval()
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.04)
    engine = Engine(model, tokenizer)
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


def test_streaming_http_entry_point():
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.compute_dtype, config.sequence_len = "float32", 32
    model = GPT(config).eval()
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    worker = _Worker(ContinuousBatch(Engine(model, tokenizer), 2), batch_wait=0)
    inference = Thread(target=worker.run, daemon=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(worker, tokenizer, 8)) as server:
        serving = Thread(target=server.serve_forever, daemon=True)
        serving.start()
        inference.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("POST", "/generate", '{"prompt":"hello","prompt":"override"}')
            rejected = connection.getresponse()
            assert rejected.status == 400
            rejected.read()
            connection.request("POST", "/generate", json.dumps({"prompt": "hello", "max_new_tokens": 1}))
            reply = connection.getresponse()
            assert reply.status == 200
            output, = [json.loads(line) for line in reply.read().splitlines()]
            assert output["finish_reason"] in ("length", "eos", "bos")
            assert output["time_to_first_token"] > 0 and isinstance(output["text"], str)
        finally:
            connection.close()
            worker.stop.set()
            server.shutdown()
            serving.join(timeout=5)
            inference.join(timeout=5)
