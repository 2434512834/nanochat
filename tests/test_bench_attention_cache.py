"""Exercise the benchmark loop on CPU with a simulated CUDA clock and peak counter."""
from types import SimpleNamespace

import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from scripts import bench_attention as bench


@pytest.mark.parametrize("name,options,layers,kv_width", [
    ("gqa-2", dict(n_kv_head=2), (0, 1, 2), 2 * 2 * 8),
    ("mla", dict(use_mla=True), (0, 1, 2), 8 + 4),
    ("gdn", dict(attention_variant="gdn"), (), 0),
    ("gdn+qsa", dict(qsa_budget=8), (3,), 2 * 4 * 8),
    ("csa2", dict(attention_variant="csa2", sparse_budget=2), (0,), 2 * 8),
    ("gdp+sparse-mqa", dict(attention_variant="gdp+sparse-mqa", sparse_budget=2), (3,), 2 * 8),
])
def test_benchmark_single_cache_and_decode_interval(monkeypatch, name, options, layers, kv_width):
    length = 3
    torch.manual_seed(29)
    cfg = GPTConfig(sequence_len=length + 16, vocab_size=32, n_embd=32, n_head=4,
                    n_layer=4 if name in ("gdn+qsa", "gdp+sparse-mqa") else 3, compute_dtype="float32",
                    **({"n_kv_head": 4} | options))
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
    tokens = torch.randint(32, (2, cfg.sequence_len))
    caches, positions = [], []
    clock = SimpleNamespace(seconds=0, peak=0)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            self.seconds = clock.seconds

        def elapsed_time(self, end):
            return 1000 * (end.seconds - self.seconds)

    forward = model.forward
    with torch.inference_mode():
        expected = model.eval()(tokens[:1], logits_mode="last")
    model.train()

    def allocate(*args, **kwargs):
        caches.append(KVCache(*args, **kwargs))
        return caches[-1]

    def train():
        clock.seconds += 1
        model.zero_grad(set_to_none=True)
        loss = forward(tokens[:, :length], targets=tokens[:, 1:length + 1])
        loss.backward()
        return loss.detach()

    def record(ids, **kwargs):
        if "kv_cache" not in kwargs:
            return forward(ids, **kwargs)
        cache = kwargs["kv_cache"]
        positions.append(cache.get_pos())
        if ids.size(1) == length:
            clock.seconds += 100
            clock.peak = 100
        else:
            clock.seconds += 1
            # Descending peaks distinguish warmup, max measured, and final sample.
            clock.peak = max(clock.peak, 10 - positions.count(0))
        logits = forward(ids, **kwargs)
        if cache.get_pos() == cfg.sequence_len:
            torch.testing.assert_close(logits, expected)
        return logits

    monkeypatch.setattr(bench, "KVCache", allocate)
    monkeypatch.setattr(model, "forward", record)
    logical = model.compute_estimate_report(length, formula=bench.LOGICAL_FLOPS_ESTIMATE, batch_size=tokens.size(0))
    monkeypatch.setattr(bench, "build_case", lambda *_: (model, tokens, train, {"logical_compute_estimate": logical}))
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: clock.seconds))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: setattr(clock, "peak", 0))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: clock.peak * 2**20)
    result = bench.run(name, length, repeats=2)

    assert result["training_execution"]["resolved"] == "sdpa"
    assert "reset_positions" not in result["training_execution"]
    cache, = caches
    assert cache.kv_layers == layers
    assert cache.latent == (name == "mla")
    assert cache.k_cache.dtype == cache.v_cache.dtype == torch.float32
    assert result["kv_buffer_bytes"] == len(layers) * cfg.sequence_len * kv_width * 4
    assert positions == [0] * 4 + [0, *range(length, length + 16)] * 4
    assert cache.get_pos() == cfg.sequence_len
    assert result["decode"] == dict(ms=1000, gpu_ms=1000, samples_ms=[1000, 1000], peak_MiB=3)
    assert result["prefill_tps"] == length / 100
    assert result["decode_tps"] == 1


@pytest.mark.parametrize("batch,chunk,widths", [(2, 2, [2, 2, 1]), (3, 9, [5]), (1, 1, [1] * 5)])
def test_chunked_inference_benchmark(monkeypatch, batch, chunk, widths):
    length = 5
    cfg = GPTConfig(sequence_len=length + 16, vocab_size=32, n_embd=32, n_head=4,
                    n_layer=3, n_kv_head=4, compute_dtype="float32", attention_variant="csa2",
                    sparse_budget=2)
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    tokens = torch.randint(32, (2, cfg.sequence_len))
    calls = []

    def build(name, size, dtype):
        assert (name, size, dtype) == ("csa2", length, "float32")
        return model, tokens, lambda: pytest.fail("ran training"), {}

    def measure(fn, repeats, *, prepare=None, units=1):
        assert repeats == 2
        if prepare is not None:
            assert units == 16
            prepare()
        assert torch.isfinite(fn()).all()
        return {"ms": 1000}

    def observe(module, args, kwargs):
        assert args[0].shape[0] == batch
        calls.append((kwargs["kv_cache"].get_pos(), args[0].shape[1], kwargs["logits_mode"]))

    monkeypatch.setattr(bench, "build_case", build)
    monkeypatch.setattr(bench, "measure", measure)
    with model.register_forward_pre_hook(observe, with_kwargs=True):
        result = bench.run("csa2", length, 2, inference_only=True, dtype="float32",
                           prefill_chunk_size=chunk, inference_batch_size=batch)
    prefill = [(sum(widths[:i]), w, "last" if i == len(widths) - 1 else "none") for i, w in enumerate(widths)]
    assert calls == prefill * 2 + [(i, 1, "last") for i in range(length, length + 16)]
    assert result["kv_buffer_bytes"] == batch * (length + 16) * 2 * 8 * 4
    assert result["prefill_tps"] == batch * length and result["decode_tps"] == batch
    assert "train" not in result


@pytest.mark.parametrize("kwargs", [{"prefill_chunk_size": 0}, {"inference_batch_size": -1},
                                    {"prefill_chunk_size": True}])
def test_invalid_chunked_benchmark_args(kwargs):
    with pytest.raises(ValueError, match="positive"):
        bench.run("gdn", 16, 1, **kwargs)


def test_pinned_flash_profile_rejects_math_observation(monkeypatch):
    monkeypatch.setattr(bench, "profile_attention_call", lambda *args, **kwargs: {
        "resolved": "sdpa-flash", "observed_backends": ["sdpa-math"],
    })
    with pytest.raises(RuntimeError, match="Requested sdpa-flash, observed.*sdpa-math"):
        bench._profile(None, None, "sdpa-flash")
