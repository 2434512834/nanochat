"""Opt-in hybrid cache tests against the unchanged eager cache."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from nanochat.attention.qsa import QwenSparseAttention
from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from test_engine import ByteTokenizer


def _model(paged=True, device="cpu", dtype="float32", profile="native", **options):
    torch.manual_seed(215)
    cfg = GPTConfig(sequence_len=320, n_layer=4, n_head=4, n_kv_head=2, n_embd=32,
                    vocab_size=262, compute_dtype=dtype, qsa_budget=8,
                    text_profile=profile, **options)
    model = GPT(cfg)
    model.inference_qsa_paged_cache = paged
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.08)
    return model.to(device).eval()


def _cache(model, batch=1, length=320):
    from nanochat.quantization.cache import make_cache
    return make_cache(model, batch, length, "none")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("dtype,profile", [("float32", "native"), ("bfloat16", "qwen4")])
@torch.no_grad()
def test_page_growth_partial_groups_and_state_buffers(device, dtype, profile):
    eager, paged = (_model(flag, device, dtype, profile) for flag in (False, True))
    a, b = _cache(eager, 2), _cache(paged, 2)
    assert b.qsa_memory_bytes()["token_kv"] == 0
    widths = [3, 1, 1, 1, 1, 1, 119, 1, 1, 3, 4]
    data = torch.randint(256, (2, sum(widths)), device=device)
    pos = 0
    pointers = []
    for chunk in data.split(widths, 1):
        expected = eager(chunk, kv_cache=a)
        actual = paged(chunk, kv_cache=b)
        pos += chunk.size(1)
        assert b.get_pos() == pos and actual.isfinite().all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert b.hybrid[3][0].size(1) == pos // 4
        torch.testing.assert_close(b.hybrid, a.hybrid, rtol=0, atol=0)
        if pos == 3:
            assert b.k_cache.size(2) == 128
            assert b.qsa_memory_bytes()["token_kv"] == 128 * 2 * paged.kv_bytes_per_token()
            b.k_cache[:, :, pos:].fill_(float("nan"))
            b.v_cache[:, :, pos:].fill_(float("inf"))
        if 4 <= pos <= 8:
            pointers.append(b.hybrid[0][0].data_ptr())
            if pos == 4:
                index_ptr = b.hybrid[3][0].data_ptr()
                b.qsa_pages.index[3][:, 1:].fill_(float("nan"))
            assert b.hybrid[3][0].data_ptr() == index_ptr
    assert len(set(pointers)) == 2 and pointers[:-2] == pointers[2:]
    assert b.k_cache.size(2) == 256 and b.hybrid[3][0].data_ptr() != index_ptr
    sizes = b.qsa_memory_bytes()
    assert sizes["index"] == b.qsa_pages.index[3].nbytes
    assert sizes["gdn_state"] == a.qsa_memory_bytes()["gdn_state"] > 0
    b.reset()
    assert b.get_pos() == 0 and not b.hybrid and not b.pending_hybrid
    assert b.qsa_memory_bytes()["index"] == b.qsa_memory_bytes()["gdn_state"] == 0
    again = data[:, -6:]
    torch.testing.assert_close(paged(again, kv_cache=b), paged(again, kv_cache=_cache(paged, 2)),
                               rtol=0, atol=0)


@pytest.mark.parametrize("options", [
    {"qsa_attention_backend": "reference"},
    {"qsa_attention_backend": "compact", "qsa_compact_indices": True, "qsa_index_reuse": True,
     "qsa_index_backend": "tiled", "qsa_streaming_topk": True, "qsa_index_tile": 3},
])
@torch.inference_mode()
def test_full_vs_single_token_and_chunked_decode(options):
    model = _model(**options)
    ids = torch.randint(256, (2, 19))
    expected = model(ids)
    for widths in ([1] * 19, [2, 3, 1, 4, 7, 2]):
        cache = _cache(model, batch=2, length=19)
        pieces = [model(chunk, kv_cache=cache) for chunk in ids.split(widths, 1)]
        torch.testing.assert_close(torch.cat(pieces, 1), expected, atol=1e-6, rtol=1e-4)
        assert cache.get_pos() == 19


@torch.no_grad()
def test_growth_oom_does_not_replace_either_buffer(monkeypatch):
    model = _model()
    cache = _cache(model)
    model(torch.tensor([[4, 5, 6, 7]]), kv_cache=cache)
    old = cache.k_cache, cache.v_cache
    original = torch.Tensor.new_empty

    def fail_value(tensor, *args, **kwargs):
        if tensor is old[1]:
            raise torch.cuda.OutOfMemoryError("injected V allocation failure")
        return original(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "new_empty", fail_value)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="injected"):
            cache.reserve_qsa(4, 129)
    assert cache.k_cache is old[0] and cache.v_cache is old[1]
    assert cache.get_pos() == 4
    cache.reserve_qsa(4, 129)
    for result, prior in zip((cache.k_cache, cache.v_cache), old):
        torch.testing.assert_close(result[:, :, :4], prior[:, :, :4], rtol=0, atol=0)


@torch.no_grad()
def test_failed_forward_preserves_committed_prefix_and_multirow_fork():
    model = _model()
    cache = _cache(model, length=11)
    data = torch.randint(256, (1, 11))
    model(data[:, :6], kv_cache=cache, logits_mode="none")
    model(data[:, 6:7], kv_cache=cache)
    committed = {i: tuple(t.clone() for t in state) for i, state in cache.hybrid.items()}
    fork = _cache(model, batch=2, length=11)
    fork.prefill(cache)

    def fail(*_):
        raise RuntimeError("fail after attention")

    handle = model.transformer.h[-1].attn.register_forward_hook(fail)
    try:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="fail after attention"):
                model(data[:, 7:8], kv_cache=cache)
            assert cache.get_pos() == 7
            torch.testing.assert_close(cache.hybrid, committed, rtol=0, atol=0)
    finally:
        handle.remove()
    next_tokens = data[:, 7:].expand(2, -1).clone()
    next_tokens[1, 0] = (next_tokens[0, 0] + 1) % 256
    actual = model(next_tokens, kv_cache=fork)
    expected = model(torch.cat((data[:, :7].expand(2, -1), next_tokens), 1))
    torch.testing.assert_close(actual, expected[:, 7:], atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(cache.hybrid, committed, rtol=0, atol=0)
    torch.testing.assert_close(model(data[:, 7:], kv_cache=cache), actual[:1], atol=1e-6, rtol=1e-4)
    with pytest.raises(ValueError, match="capacity"):
        model(data[:, :1], kv_cache=cache)
    assert cache.get_pos() == 11


def test_paged_cache_inference_only_and_capacities():
    model = _model()
    cache = _cache(model)
    with pytest.raises(ValueError, match="without gradients"):
        model(torch.tensor([[7]]), kv_cache=cache)
    with pytest.raises(ValueError, match="allocated"):
        cache.advance(1)
    assert cache.get_pos() == 0
    model.train()
    with torch.no_grad(), pytest.raises(ValueError, match="evaluation"):
        model(torch.tensor([[7]]), kv_cache=cache)
    assert cache.get_pos() == 0 and cache.qsa_pages.capacity == 0
    model.eval()
    with torch.no_grad():
        plain = _cache(_model(False))
        token = torch.tensor([[7]])
        torch.testing.assert_close(model(token, kv_cache=plain), model(token, kv_cache=cache), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_cross_stream_cache_access_is_rejected_before_writes():
    model = _model(device="cuda")
    cache = _cache(model)
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
        cache.reserve_qsa(0, 1)
    assert cache.get_pos() == 0 and not cache.k_cache.numel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_distinct_requests_cannot_race_shared_rotary_tables():
    model = _model(device="cuda", qsa_dynamic_rope=True)
    model(torch.ones((1, 2), device="cuda", dtype=torch.long), kv_cache=_cache(model))
    with torch.cuda.stream(torch.cuda.Stream()):
        other = _cache(model)
        with pytest.raises(RuntimeError, match="one CUDA stream"):
            model(torch.ones((1, 129), device="cuda", dtype=torch.long), kv_cache=other)
        assert other.get_pos() == 0 and not other.k_cache.numel()
    assert model.cos.size(1) == 128


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or torch.cuda.get_device_capability()[0] < 8, reason="requires SM80+")
@torch.inference_mode()
def test_triton_block_decode_crosses_token_index_and_rotary_pages():
    from nanochat.attention_report import qsa_execution

    fused = dict(qsa_attention_backend="triton", qsa_index_backend="triton",
                 qsa_streaming_topk=True, qsa_index_tile=16, qsa_index_reuse=True,
                 qsa_compact_indices=True)
    reference = _model(False, "cuda", "bfloat16", qsa_attention_backend="reference")
    fixed = _model(False, "cuda", "bfloat16", **fused)
    dynamic = _model(True, "cuda", "bfloat16", qsa_dynamic_rope=True, **fused)
    for model in (fixed, dynamic):
        model.transformer.h[3].attn.block_layout = True
    a, b, c = (_cache(model, batch=2) for model in (reference, fixed, dynamic))
    widths = [1, 2, 1, 122, 1, 1, 1, 2, 1, 1]
    ids = torch.randint(256, (2, sum(widths)), device="cuda")
    for part in ids.split(widths, 1):
        expected = reference(part, kv_cache=a)
        eager = fixed(part, kv_cache=b)
        actual = dynamic(part, kv_cache=c)
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, eager, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=.03, atol=2e-3)
        torch.testing.assert_close(c.hybrid, b.hybrid, rtol=0, atol=0)
        pos = c.get_pos()
        if pos in (4, 129):
            c.k_cache[:, :, pos:].fill_(torch.nan)
            c.v_cache[:, :, pos:].fill_(torch.inf)
        if pos == 4:
            assert dynamic.cos.size(1) == c.qsa_pages.capacity == 128
            assert c.qsa_pages.index[3].size(1) == 32
    assert dynamic.cos.size(1) == c.qsa_pages.capacity == 256
    assert c.qsa_pages.index[3].size(1) == 64 and c.hybrid[3][0].size(1) == 33
    assert qsa_execution(dynamic) == {"3": "triton"}
    for table, full in ((dynamic.cos, fixed.cos), (dynamic.sin, fixed.sin)):
        torch.testing.assert_close(table, full[:, :256], rtol=0, atol=0)


def test_dynamic_rope_prefix_revision_and_batch_admission():
    model = _model(qsa_dynamic_rope=True)
    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=1 << 20)
    with pytest.raises(ValueError, match="quantization"):
        ContinuousBatch(engine, 2, kv_dtype="int8")
    opts = dict(max_tokens=3, temperature=0, enable_tools=False, cache_scope="test")
    prompt = list(range(1, 136))
    first = engine.generate_batch(prompt, 1, **opts)
    assert engine.generate_batch(prompt, 1, **opts) == first
    assert engine.prefix_cache.hits == 1


def test_rollout_cache_policy_is_stage_local_and_preserves_next_update():
    from argparse import Namespace
    from nanochat.training_generation import resolve_training_cache

    model = _model(False)
    args = Namespace(rollout_qsa_paged_cache=True, eval_qsa_paged_cache=False)
    rollout = Engine(model, ByteTokenizer(), qsa_paged_cache=resolve_training_cache(args, "rollout", model))
    evaluation = Engine(model, ByteTokenizer(), qsa_paged_cache=resolve_training_cache(args, "eval", model))
    assert rollout.qsa_paged_cache and not evaluation.qsa_paged_cache
    prompt = list(range(5, 30))
    options = dict(max_tokens=6, temperature=0, enable_tools=False)
    assert rollout.generate_batch(prompt, 2, **options) == evaluation.generate_batch(prompt, 2, **options)
    assert not Engine(model, ByteTokenizer()).qsa_paged_cache
    with pytest.raises(ValueError, match="conflicts"):
        resolve_training_cache(Namespace(rollout_qsa_paged_cache=False), "rollout", model,
                               {"user_config": vars(args)}, resuming=True)
    model.train()
    x = torch.tensor([prompt])
    loss = model(x[:, :-1], targets=x[:, 1:])
    loss.backward()
    weight = model.transformer.h[-1].attn.c_proj.weight
    assert torch.isfinite(loss) and weight.grad.isfinite().all() and weight.grad.count_nonzero()
    before = weight.detach().clone()
    torch.optim.SGD(model.parameters(), lr=.01).step()
    assert not torch.equal(before, weight)


@torch.inference_mode()
def test_stale_page_migration_is_rejected():
    model = _model()
    cache = _cache(model)
    model(torch.ones((1, 4), dtype=torch.long), kv_cache=cache)
    keys = cache.k_cache
    with pytest.raises(ValueError, match="committed"):
        cache.reserve_qsa(0, 129)
    assert cache.get_pos() == 4 and cache.k_cache is keys


def test_prefix_snapshot_and_continuous_batch_reuse():
    model = _model(profile="qwen4")
    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=65536)
    prompt = [1, 2, 3, 4, 5, 6, 7]
    opts = dict(max_tokens=5, temperature=0, prefill_chunk_size=3, enable_tools=False)
    expected = engine.generate_batch(prompt, 2, **opts)
    for _ in range(2):
        assert engine.generate_batch(prompt, 2, cache_scope="test", **opts) == expected
    assert engine.prefix_cache.hits == 1
    scheduler = ContinuousBatch(engine, 2, prefill_chunk_size=3, pool_bytes=65536)
    requests = [(prompt, 1), (prompt[::-1], 6), (prompt + [8], 4)]
    for _ in range(2):
        ids = [scheduler.submit(*request) for request in requests]
        received = defaultdict(list)
        for _ in range(16):
            for event in scheduler.tick():
                received[event.request_id].append(event.token_id)
            if not (scheduler.pending or scheduler.active):
                break
        assert not (scheduler.pending or scheduler.active or scheduler.errors)
        for key, (tokens, limit) in zip(ids, requests):
            expected = engine.generate_steps(tokens, max_tokens=limit, temperature=0, enable_tools=False)
            assert received[key] == [step.token_ids[0] for step in expected]
    assert scheduler.stats["hits"] > 0
    budget = model.kv_bytes_per_token() * len(prompt) + 4
    small = ContinuousBatch(engine, 2, cache_budget=budget)
    first = small.submit(prompt, 1)
    late = small.submit(prompt, 1)
    assert [event.request_id for event in small.tick()] == [first]
    assert [event.request_id for event in small.tick()] == [late]


# Packed key pooling and gradients


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_qsa_packed_keys_match_cache_group_mean(monkeypatch, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA pooling")
    cfg = GPTConfig(sequence_len=513, vocab_size=32, n_layer=4, n_embd=64, n_head=4,
                    n_kv_head=4, qsa_budget=8, qsa_attention_backend="compact")
    layer = QwenSparseAttention(cfg, 3).to(device)
    generator = torch.Generator(device=device).manual_seed(17)
    ik = torch.randn(2, 513, 16, device=device, generator=generator).to(dtype)
    iq = torch.zeros(2, 513, 4, 16, device=device, dtype=dtype)
    cos = torch.ones(2, 513, 1, 8, device=device, dtype=dtype)
    sin = torch.zeros_like(cos)
    docs = (torch.arange(513, device=device)[None] >= torch.tensor([[5], [10]], device=device)).long()
    # Ties must be ordered by the first visible token, including an unfinished tail.
    ranked = []
    rank = layer._rank

    def capture(query, keys, first, *args):
        ranked.append((keys, first))
        return rank(query, keys, first, *args)

    monkeypatch.setattr(layer, "_rank", capture)
    ids, bias = layer._mask(iq, ik, cos, sin, (None, docs), compact=True)
    for batch, cut in enumerate((5, 10)):
        cache = SimpleNamespace(hybrid={}, pending_hybrid={})
        def part(tensor, lo, hi):
            return tensor[batch:batch + 1, lo:hi]
        layer._append_index(*[part(x, cut, cut + 3) for x in (ik, cos, sin)], cache, 0)
        cache.hybrid = cache.pending_hybrid
        streamed = layer._append_index(*[part(x, cut + 3, 513) for x in (ik, cos, sin)], cache, 3)
        keys, first = ranked[0]
        end = ik.size(1) - layer.group + 1
        expected_starts = torch.arange(cut, end, layer.group, device=device)
        in_document = (first[batch] >= cut) & (first[batch] < end)
        torch.testing.assert_close(first[batch, in_document], expected_starts, atol=0, rtol=0)
        packed = keys[batch:batch + 1, in_document]
        torch.testing.assert_close(packed, streamed, atol=0, rtol=0)
        for pos in (cut, cut + 3, cut + 8, cut + 14, 512):
            actual = ids[batch, pos, bias[batch, pos].isfinite()].tolist()
            tail = cut + (pos + 1 - cut) // 4 * 4
            assert actual == list(range(cut, min(cut + 8, tail))) + list(range(tail, pos + 1))


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_qsa_full_queries_preserve_repeated_key_gradients(kv_heads):
    cfg = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=kv_heads, qsa_budget=8)
    layer = QwenSparseAttention(cfg, 3)
    rng = torch.Generator().manual_seed(64)
    q, k, v = [torch.randn(2, 17, heads, 16, generator=rng, dtype=torch.float64, requires_grad=True)
               for heads in (4, kv_heads, kv_heads)]
    ids = torch.randint(5, (2, 17, 7), generator=rng)
    bias = torch.randn(ids.shape, generator=rng, dtype=q.dtype, requires_grad=True)
    parts = list(zip(ids.split(3, 1), bias.split(3, 1)))
    original = torch.cat([layer._attend_selected(u, k, v, i, b)
                          for u, (i, b) in zip(q.split(3, 1), parts)], 1)
    grouped = layer._attend_selected(q, k, v, ids, bias)
    torch.testing.assert_close(original, grouped, atol=1e-12, rtol=1e-12)
    grad = torch.randn(original.shape, generator=rng, dtype=q.dtype)
    expected = torch.autograd.grad(original, (q, k, v, bias), grad)
    actual = torch.autograd.grad(grouped, (q, k, v, bias), grad)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
