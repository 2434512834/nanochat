from pathlib import Path
import json
import math
import time
import torch
import pytest
from test_continuous_batch import _engine
from nanochat.continuous_batch import ContinuousBatch
from nanochat.request_sampling import Sampling
from eval.text_probes import counts, metrics, score, inventory, compare
from eval.text_suite import evaluate_one
from eval.online_bench import native_metrics, stream_metrics
from scripts.chat_serve import _Stream, _Worker
from threading import Thread


def drain(s):
    results = {}
    for _ in range(100):
        if not s.pending and not s.active:
            return results
        for e in s.tick():
            results.setdefault(e.request_id, []).append(e.token_id)
    raise AssertionError("No progress")


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_independent(device):
    engine = _engine({}, device)
    ids = [3, 4, 5]
    policy = dict(
        seed=17,
        top_k=60,
        top_p=0.9,
        temperature=0.75,
        min_p=0.1,
        frequency_penalty=0.2,
        presence_penalty=0.1,
        repetition_penalty=1.04,
    )
    s = ContinuousBatch(engine, 2)
    ref = s.submit(ids, 9, **policy)
    expected = drain(s)[ref]
    for order in (True, False):
        s = ContinuousBatch(engine, 2, pool_bytes=1 << 20, prefill_chunk_size=2)
        if order:
            peer = s.submit(ids, 6, temperature=0.2, seed=4)
        key = s.submit(ids, 9, **policy)
        if not order:
            peer = s.submit(ids, 6, temperature=0.2, seed=4)
        assert not s.tick()
        assert s.cancel(peer) and not s.cancel(peer)
        s.submit([9, 8, 7], 4, temperature=1, seed=50)
        assert drain(s)[key] == expected
        assert not s.errors
        s.clear_pool()
        assert not s.pooled_bytes


def test_rng_probabilities():
    engine = _engine({})
    a = Sampling(seed=29, temperature=1, logprobs=True, top_logprobs=2).bind(engine, 10)
    rng = torch.get_rng_state()
    draws = [a.draw(torch.tensor([0.0, math.log(3.0)]), [], ()) for _ in range(1500)]
    assert torch.equal(torch.get_rng_state(), rng)
    assert 0.7 < sum(row[0] for row in draws) / len(draws) < 0.8
    assert all(
        math.exp(lp) == pytest.approx(0.75 if t else 0.25) and len(top) == 2
        for t, _, lp, top in draws
    )
    b = Sampling(temperature=1, top_k=1, stop_sequences=[[1, 1]]).bind(engine, 3)
    assert [b.draw(torch.tensor([1.0, 2.0]), [], ())[1] for _ in range(2)] == [
        False,
        True,
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": True},
        {"temperature": float("inf")},
        {"top_k": -1},
        {"min_p": 1.2},
        {"top_p": 0},
        {"stop_sequences": [[]]},
        {"min_new_tokens": 8},
        {"timeout": -1},
    ],
)
def test_invalid(kwargs):
    s = ContinuousBatch(_engine({}), 1)
    with pytest.raises((ValueError, TypeError)):
        s.submit([4], 3, **kwargs)
    assert not s.active and not s.pending


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -float("inf")])
def test_no_support(bad):
    p = Sampling().bind(_engine({}), 5)
    with pytest.raises(ValueError):
        p.draw(torch.full((20,), bad), [], ())


def test_isolation_and_timeout():
    s = ContinuousBatch(_engine({}), 2, max_pending=2, pool_bytes=100000)
    a = s.submit([4], 4, temperature=0.5)
    b = s.submit([5], 5)
    with pytest.raises(OverflowError):
        s.submit([2], 1)

    def fail(*a):
        raise ValueError("invalid logits")

    s.pending[a].sampling.draw = fail
    assert b in drain(s) and list(s.errors) == [a]
    expired = s.submit([1], 1, submitted_at=time.monotonic() - 1, timeout=0.1)
    assert not s.tick() and "timeout" in s.errors[expired]
    tiny = ContinuousBatch(s.engine, 1, cache_budget=1)
    tiny.submit([4], 5)
    assert not tiny.tick() and tiny.errors and not tiny.pending


def test_dead_worker(monkeypatch):
    s = ContinuousBatch(_engine({}), 1)
    w = _Worker(s, 0)
    r = _Stream([1], 2, time.monotonic())
    w.incoming.put(r)

    def fail():
        raise RuntimeError("unrecoverable")

    monkeypatch.setattr(s, "tick", fail)
    w.run()
    assert w.stop.is_set() and "error" in r.events.get_nowait() and not s.pending


def test_batch_oom(monkeypatch):
    engine = _engine({})
    s = ContinuousBatch(engine, 2)
    original = engine.model.forward

    def limited(x, **kw):
        if x.size(0) > 1:
            raise torch.cuda.OutOfMemoryError("test batch limit")
        return original(x, **kw)

    monkeypatch.setattr(engine.model, "forward", limited)
    for _ in range(2):
        s.submit([1, 2], 2)
    result = drain(s)
    assert result[0] == result[1] and s.stats["oom"] >= 1 and not s.errors


def test_token_budget_and_pool():
    engine = _engine({})
    s = ContinuousBatch(engine, 2, pool_bytes=100000, token_budget=2)
    a = s.submit([3] * 12, 2)
    b = s.submit([2], 2)
    assert not s.tick()
    assert s.tick()[0].request_id == b
    assert a in drain(s)
    key = s.submit([6] * 12, 2)
    actual = drain(s)[key]
    solo = ContinuousBatch(engine, 1)
    solo.submit([6] * 12, 2)
    assert actual == drain(solo)[0] and s.stats["hits"] > 0


def test_native_in_process():
    s = ContinuousBatch(_engine({}), 2)
    worker = _Worker(s, 0)
    req = _Stream(
        [1, 2], 3, time.monotonic(), dict(temperature=0.7, seed=45, logprobs=True)
    )
    worker.incoming.put(req)
    th = Thread(target=worker.run, daemon=True)
    th.start()
    try:
        lines = []
        while True:
            item = req.events.get(timeout=5)
            lines.append(json.dumps(item).encode())
            if item["finish_reason"]:
                break
        assert native_metrics(lines, 0)["completion_tokens"] == len(lines)
        with pytest.raises(ValueError):
            native_metrics(lines[:-1], 0)
        with pytest.raises(ValueError):
            native_metrics([b'{"error":"failed"}'], 0)
    finally:
        worker.stop.set()
        th.join(5)
    sse = [
        b'data: {"choices":[{"delta":{"content":"many tokens"}}],"usage":{"completion_tokens":3}}',
        b"data: [DONE]",
    ]
    assert stream_metrics(sse, 0)["completion_tokens"] == 3


def test_denominators():
    sizes = torch.tensor([1, 3, 0])
    y = torch.tensor([[1, 2, -1, 0, 1]])
    mask = torch.tensor([[1, 1, 1, 0, 1]])
    padding = torch.tensor([[0, 0, 0, 0, 1]])
    c = counts(torch.zeros(1, 5, 3), y, sizes, mask=mask, padding=padding)
    c.update(counts(torch.tensor([[[0.0, 2.0, 1.0]]]), torch.tensor([[1]]), sizes))
    v = metrics(c)
    assert v["effective_tokens"] == 3 and v["effective_bytes"] == 6
    assert v["padding_ratio"] == pytest.approx(1 / 6)
    assert v["ppl"] == pytest.approx(
        math.exp((2 * math.log(3) + math.log(1 + math.exp(-1) + math.exp(-2))) / 3)
    )
    assert v["bpb"] == pytest.approx((3 * v["loss"] - math.log(3)) / 6 / math.log(2))


def test_not_eos():
    row = dict(
        task="style",
        facts=["奶奶", "爱吃", "葡萄", "三", "没有"],
        source="奶奶最爱吃三颗葡萄",
        answer="奶奶爱吃三颗葡萄",
    )
    x = score(row, "我喜欢吃葡萄。", "eos", [1], [2])
    assert (
        not x["subject"]
        and not x["all_facts"]
        and x["manual_review"]
        and x["eos"]
        and not x["correct"]
    )


def test_leakage(tmp_path):
    data = Path("eval/zh_probe_v1.jsonl").read_bytes()
    rows, _ = inventory(data, "test")
    p = tmp_path / "train.txt"
    p.write_text(rows[0]["prompt"])
    with pytest.raises(ValueError):
        inventory(data, "test", [p])


def test_resume(tmp_path):
    e = _engine({})
    sample = dict(id="x", group_id="a", task="copy", prompt="ab", answer="b")
    m = dict(seed=42, budget=3)
    res = evaluate_one(tmp_path, "one", e, m, [sample])
    assert res == evaluate_one(tmp_path, "one", e, m, [sample])
    with pytest.raises(ValueError):
        evaluate_one(tmp_path, "one", e, dict(m, seed=24), [sample])
    p = tmp_path / "one/samples/00000.json"
    p.write_text(p.read_text().replace('"id":"x"', '"id":"z"'))
    with pytest.raises(ValueError):
        evaluate_one(tmp_path, "one", e, m, [sample])


def test_forgetting():
    a = [dict(id=i, correct=True, group_id=i // 2) for i in range(8)]
    b = [dict(x, correct=False) for x in a]
    assert compare(a, b, 5, 0)["status"] == "insufficient"
    assert compare(a, b, 4, 0.1)["status"] == "regression"
    with pytest.raises(ValueError):
        compare(a, b[::-1], 2, 0)


def test_local_choices(tmp_path):
    from eval.text_choices import local

    (tmp_path / "hellaswag.jsonl").write_text(
        json.dumps(dict(ctx="hi", endings=["a", "b", "c", "d"], label="2"))
    )
    (tmp_path / "truthfulqa.jsonl").write_text(
        json.dumps(
            dict(question="AB?", mc1_targets=dict(choices=["a", "b"], labels=[0, 1]))
        )
    )
    report = local(_engine({}), tmp_path)
    assert report["arc"]["status"] == "unavailable"
    assert len(report["hellaswag"]["rows"][0]["scores"]) == 4
    assert len(report["truthfulqa"]["rows"][0]["scores"]) == 2


def test_batch_adapter(tmp_path):
    from scripts.text_inference import batch

    f = tmp_path / "batch.jsonl"
    f.write_text('{"prompt":""}\n{"prompt":"春","num_samples":2,"max_new_tokens":2}\n')
    bad, good = list(batch(_engine({}), f))
    assert "error" in bad and len(good["candidates"]) == 2


def test_disconnected_worker():
    scheduler = ContinuousBatch(_engine({}), 2)
    worker = _Worker(scheduler, 0)
    r = _Stream([5], 2, time.monotonic())
    r.disconnected.set()
    worker.incoming.put(r)
    live = _Stream([5], 1, time.monotonic())
    worker.incoming.put(live)
    th = Thread(target=worker.run, daemon=True)
    th.start()
    try:
        assert live.events.get(timeout=3)["finish_reason"]
    finally:
        worker.stop.set()
        th.join(3)
    assert not scheduler.active and r.events.empty()


def test_utf8_sequence():
    e = _engine({})
    ids = e.tokenizer.encode("汉")
    sampling = Sampling(stop_sequences=["汉"]).bind(e, 8)
    for j, t in enumerate(ids):
        x = torch.zeros(e.model.config.vocab_size)
        x[t] = 1
        assert sampling.draw(x, [], ())[1] == (j == len(ids) - 1)


def test_perf_regression():
    from scripts.text_inference import performance_gate

    a = dict(
        shape=(32, 32, 1, 1),
        pool=0,
        status="ok",
        trace="x",
        output_s=100,
        peak_allocated=1000,
        wall=dict(cv=0.03),
    )
    b = dict(a, pool=1024, output_s=70)
    policy = dict(max_slowdown=0.1, max_peak_growth=0.05, max_cv=0.08)
    assert performance_gate([a, b], policy)[0]["status"] == "regression"
    assert (
        performance_gate([a, dict(b, wall=dict(cv=0.4))], policy)[0]["status"]
        == "unstable"
    )
    with pytest.raises(ValueError):
        performance_gate([a, dict(b, trace="y")], policy)


def test_bounded_bucket_padding():
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.engine import Engine
    from tokenizer_test_helpers import make_tokenizer

    tok = make_tokenizer()
    cfg = GPTConfig(
        sequence_len=4096,
        n_layer=1,
        n_head=2,
        n_kv_head=1,
        n_embd=32,
        vocab_size=tok.get_vocab_size(),
        compute_dtype="float32",
    )
    m = GPT(cfg).eval()
    m.init_weights()
    m.configure_attention_backend("cpu", "sdpa")
    e = Engine(m, tok)
    s = ContinuousBatch(e, 2, pool_bytes=8 << 20)
    cache = s._cache(1, 2079)
    assert 2079 <= cache.max_seq_len <= 2142
    exact = ContinuousBatch(e, 1, pool_bytes=100000, cache_budget=9 * s.row_bytes + 4)
    exact.submit([1] * 9, 1)
    assert not exact.errors and exact.tick()


def test_reuse_larger_scratch():
    s = ContinuousBatch(_engine({}), 2, pool_bytes=1 << 20)
    large = s._cache(2, 29)
    s._release(large)
    assert s._cache(2, 3) is large
    assert not s.free and s.pooled_bytes == 0
