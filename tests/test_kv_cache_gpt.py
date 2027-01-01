"""Model-level KV cache regressions, including failures before any layer writes."""

import pytest
import torch

import nanochat.gpt as gpt_module
from nanochat.engine import KVCache
from nanochat.flash_attention import TORCH_FA2
from nanochat.gpt import GPT, GPTConfig


def test_scoped_prefix_reuse(model, monkeypatch):
    from nanochat.engine import Engine
    from test_engine import ByteTokenizer

    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=65536)
    calls = []
    forward = model.forward

    def record(ids, **kwargs):
        calls.append(ids.shape[1])
        return forward(ids, **kwargs)

    monkeypatch.setattr(model, "forward", record)

    def run(scope, tail=5):
        calls.clear()
        return engine.generate_batch([1, 2, 3, 4, tail], cache_scope=scope, temperature=0,
                                     max_tokens=2, num_samples=2, prefill_chunk_size=2)

    expected = run(None)
    assert run("alice") == expected
    assert calls == [2, 2, 1, 1]
    expected = run(None, 6)
    assert run("alice", 6) == expected
    assert calls == [1, 1]
    cache = engine.prefix_cache
    assert cache.reused_tokens == 4
    entry_size = cache.used
    run("bob")
    assert calls == [2, 2, 1, 1]
    assert len(cache.entries) == 2
    run("alice")
    assert calls == [1, 1]
    cache.clear()
    cache.capacity = entry_size
    run("bob")
    run("alice")
    assert len(cache.entries) == 1
    assert cache.misses == 4
    with torch.no_grad():
        model.smear_lambda.add_(0.01)
    run("alice")
    assert cache.misses == 5
    cache.clear()
    assert cache.used == 0
    cache.capacity = 1
    run("alice")
    assert not cache.entries
    stats = cache.stats()
    assert stats["requests"] == stats["hits"] + stats["misses"]
    assert stats["longest_reuse"] == 4
    assert stats["evictions"] == 1
    assert stats["miss_reasons"]["revision_changed"] == 1
    assert stats["save_skips"]["capacity"] == 1
    assert stats["used_bytes"] == 0


def test_explicit_prefix_boundary(model):
    from nanochat.engine import Engine
    from test_engine import ByteTokenizer

    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=65536)
    for prompt in ([1, 2, 3, 4], [1, 2, 5, 6, 7], [1, 9, 5, 6, 7]):
        expected = engine.generate_batch(prompt, max_tokens=1, temperature=0)
        assert engine.generate_batch(prompt, max_tokens=1, temperature=0,
                                     cache_scope="alice", prefix_length=2) == expected
    assert engine.prefix_cache.reused_tokens == 2
    assert engine.prefix_cache.misses == 2


@pytest.fixture
def model(monkeypatch):
    # Keep the numerical comparison precise and runnable on CPU/SDPA.
    monkeypatch.setattr(gpt_module, "COMPUTE_DTYPE", torch.float32)
    torch.manual_seed(1907)
    config = GPTConfig(
        sequence_len=8, vocab_size=32, n_layer=3, n_head=4,
        n_kv_head=2, n_embd=32, window_pattern="L", smear=True,
    )
    result = GPT(config)
    result.init_weights()
    result.configure_attention_backend("cpu", "sdpa")
    result.eval()
    with torch.no_grad():
        result.smear_lambda.fill_(0.8)
        for block in result.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=0.1)
    return result


@pytest.mark.parametrize("temperature,top_k", [(0., None), (.8, 5)])
@torch.inference_mode()
def test_generate_projects_one_state_per_step_at_context_limit(model, temperature, top_k):
    from nanochat.engine import sample_next_token

    prompt = [3, 7, 2]
    budget = model.config.sequence_len - len(prompt)
    rng = torch.Generator().manual_seed(31)
    expected = []
    for _ in range(budget):
        logits = model(torch.tensor([prompt + expected]))[:, -1]
        expected.append(sample_next_token(logits, rng, temperature, top_k).item())

    lengths = []
    model.lm_head.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
    assert list(model.generate(prompt, 0)) == []
    with pytest.raises(ValueError):
        list(model.generate(prompt, budget + 1))
    assert lengths == []
    assert list(model.generate(prompt, budget, temperature, top_k, seed=31)) == expected
    assert lengths == [1] * budget


def make_cache(model, *, seq_len=16, batch_size=1, num_layers=None, num_heads=None, head_dim=None):
    config = model.config
    return KVCache(
        batch_size=batch_size,
        num_heads=config.n_kv_head if num_heads is None else num_heads,
        seq_len=seq_len,
        head_dim=config.n_embd // config.n_head if head_dim is None else head_dim,
        num_layers=config.n_layer if num_layers is None else num_layers,
        device=model.cos.device,
        dtype=model.cos.dtype,
    )


def cache_state(cache):
    return (
        cache.k_cache.clone(), cache.v_cache.clone(), cache.cache_seqlens.clone(),
        None if cache.prev_embedding is None else cache.prev_embedding.clone(),
    )


def assert_cache_unchanged(cache, before):
    torch.testing.assert_close(cache.k_cache, before[0], atol=0, rtol=0)
    torch.testing.assert_close(cache.v_cache, before[1], atol=0, rtol=0)
    torch.testing.assert_close(cache.cache_seqlens, before[2], atol=0, rtol=0)
    if before[3] is None:
        assert cache.prev_embedding is None
    else:
        torch.testing.assert_close(cache.prev_embedding, before[3], atol=0, rtol=0)


@pytest.mark.parametrize("cache_kwargs", [
    {"num_layers": 2},
    {"num_heads": 3},
    {"head_dim": 10},
    {"batch_size": 2},
])
@torch.inference_mode()
def test_model_rejects_incompatible_cache_before_writing(model, cache_kwargs):
    cache = make_cache(model, **cache_kwargs)
    before = cache_state(cache)
    with pytest.raises((TypeError, ValueError)):
        model(torch.tensor([[1, 2, 3]]), kv_cache=cache)
    assert_cache_unchanged(cache, before)


@pytest.mark.parametrize("mutate", [
    lambda cache: setattr(cache, "k_cache", cache.k_cache[:-1]),
    lambda cache: setattr(cache, "cache_seqlens", cache.cache_seqlens.to(torch.int64)),
    lambda cache: setattr(cache, "cache_seqlens", torch.zeros(2, dtype=torch.int32)),
    lambda cache: setattr(cache, "prev_embedding", torch.zeros(1, 1, 32)),
])
@torch.inference_mode()
def test_model_rejects_invalid_cache_state_before_writing(model, mutate):
    cache = make_cache(model)
    mutate(cache)
    before = cache_state(cache)
    with pytest.raises((TypeError, ValueError)):
        model(torch.tensor([[1, 2, 3]]), kv_cache=cache)
    assert_cache_unchanged(cache, before)


@torch.inference_mode()
def test_model_rejects_mixed_batch_positions_and_targets_before_writing(model):
    cache = make_cache(model, batch_size=2)
    cache.cache_seqlens[1] = 1
    before = cache_state(cache)
    with pytest.raises((TypeError, ValueError)):
        model(torch.tensor([[1, 2], [3, 4]]), kv_cache=cache)
    assert_cache_unchanged(cache, before)

    cache.reset()
    before = cache_state(cache)
    with pytest.raises((TypeError, ValueError)):
        model(
            torch.tensor([[1, 2], [3, 4]]),
            targets=torch.tensor([[2, 3], [4, 5]]),
            kv_cache=cache,
        )
    assert_cache_unchanged(cache, before)


@torch.inference_mode()
def test_rope_overflow_keeps_cache_unchanged(model):
    cache = make_cache(model)
    model(torch.tensor([[1, 2, 3]]), kv_cache=cache)
    # The history fits, but the next two positions no longer fit in RoPE.
    model.cos = model.cos[:, :4]
    model.sin = model.sin[:, :4]
    before = cache_state(cache)
    with pytest.raises((TypeError, ValueError)):
        model(torch.tensor([[4, 5]]), kv_cache=cache)
    assert_cache_unchanged(cache, before)
    # Exactly reaching the last available RoPE position remains valid.
    model(torch.tensor([[4]]), kv_cache=cache)
    assert cache.get_pos() == 4


@torch.inference_mode()
def test_cached_forward_validates_shared_position_once(model, monkeypatch):
    cache = make_cache(model)
    original_validate = cache.validate_layout
    validations = []

    def count_validation():
        validations.append(1)
        return original_validate()

    monkeypatch.setattr(cache, "validate_layout", count_validation)
    model(torch.tensor([[1, 2, 3]]), kv_cache=cache)

    assert len(validations) == 1
    torch.testing.assert_close(cache.cache_seqlens, torch.tensor([3], dtype=torch.int32))


@torch.inference_mode()
def test_single_token_uncached_prompt_matches_cache_and_generate(model):
    prompt = torch.tensor([[3]])
    uncached = model(prompt)
    cached = model(prompt, kv_cache=make_cache(model))
    torch.testing.assert_close(uncached, cached, atol=1e-6, rtol=1e-6)
    assert list(model.generate([3], max_tokens=1, temperature=0)) == [
        int(uncached[0, -1].argmax().item())
    ]


@torch.inference_mode()
def test_cached_forward_capacity_overflow_keeps_state_unchanged(model):
    cache = make_cache(model, seq_len=3)
    model(torch.tensor([[1, 2, 3]]), kv_cache=cache)
    before = cache_state(cache)

    with pytest.raises(ValueError, match="KV cache capacity exceeded"):
        model(torch.tensor([[4]]), kv_cache=cache)
    assert_cache_unchanged(cache, before)


@torch.inference_mode()
def test_later_unsupported_fa2_torch_window_rejects_before_first_layer(model, monkeypatch):
    cache = make_cache(model)
    model.window_sizes = [(8, 0), (1, 0), (8, 0)]
    model._attention_backend = TORCH_FA2
    calls = []

    def unexpected_backend_call(*args, **kwargs):
        calls.append(1)
        raise AssertionError("A layer ran before the model-level compatibility check")

    monkeypatch.setattr(gpt_module.flash_attn, "flash_attn_with_kvcache", unexpected_backend_call)
    before = cache_state(cache)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        model(torch.tensor([[1, 2, 3]]), kv_cache=cache)
    assert not calls
    assert_cache_unchanged(cache, before)


@torch.inference_mode()
def test_chunked_and_single_token_cached_logits_match_full_sequence(model):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    full = model(ids)

    chunk_cache = make_cache(model)
    chunks = [
        model(ids[:, :3], kv_cache=chunk_cache),
        model(ids[:, 3:], kv_cache=chunk_cache),
    ]
    chunked = torch.cat(chunks, dim=1)

    token_cache = make_cache(model)
    tokenwise = torch.cat([
        model(ids[:, index:index + 1], kv_cache=token_cache)
        for index in range(ids.size(1))
    ], dim=1)

    torch.testing.assert_close(tokenwise, full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(chunked, full, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_reset_reused_batched_cache_matches_a_fresh_full_forward(model):
    cache = make_cache(model, batch_size=2)
    model(torch.tensor([[1, 2, 3, 4], [7, 8, 9, 10]]), kv_cache=cache)
    cache.reset()
    assert cache.get_pos() == 0 and cache.prev_embedding is None
    ids = torch.tensor([[3, 2, 1], [6, 5, 4]])
    prefill = model(ids[:, :2], kv_cache=cache)
    decode = model(ids[:, 2:], kv_cache=cache)
    torch.testing.assert_close(torch.cat((prefill, decode), dim=1), model(ids), atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_chunked_cache_state_matches_each_full_prefix_across_short_window(model):
    model.window_sizes = [(2, 0), (2, 0), (8, 0)]
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    check_cached_paths(model, ids, (3, 6, 8), tol=1e-5)


def check_cached_paths(model, ids, boundaries, tol):
    def fresh_cache():
        return make_cache(model, batch_size=ids.size(0), seq_len=model.config.sequence_len)

    full_logits = model(ids)
    chunk_cache = fresh_cache()
    token_cache = fresh_cache()
    start = 0
    for end in boundaries:
        prefix_cache = fresh_cache()
        prefix = model(ids[:, :end], kv_cache=prefix_cache, logits_mode="last")
        chunk = model(ids[:, start:end], kv_cache=chunk_cache, logits_mode="last")
        for i in range(start, end):
            token = model(ids[:, i:i + 1], kv_cache=token_cache, logits_mode="last")
        assert prefix_cache.get_pos() == end
        assert prefix_cache.prev_embedding is not None
        expected = full_logits[:, end - 1:end]
        torch.testing.assert_close(prefix, expected, atol=tol, rtol=tol)
        for path, cache, logits in (("chunk", chunk_cache, chunk), ("token", token_cache, token)):
            context = f"{path} at prefix length {end}"
            assert cache.get_pos() == end, context
            torch.testing.assert_close(logits, expected, atol=tol, rtol=tol,
                                       msg=lambda error: f"{context} logits: {error}")
            # Only the written prefix is defined. Compare all layers and both batch rows.
            for name in ("k_cache", "v_cache"):
                torch.testing.assert_close(
                    getattr(cache, name)[:, :, :end], getattr(prefix_cache, name)[:, :, :end],
                    atol=tol, rtol=tol, msg=lambda error: f"{context} {name}: {error}",
                )
            torch.testing.assert_close(cache.prev_embedding, prefix_cache.prev_embedding,
                                       atol=0, rtol=0, msg=lambda error: f"{context} smear: {error}")
        start = end
    assert start == ids.size(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("backend,residual_mode", [
    *(pytest.param(backend, "standard", id=backend) for backend in ("sdpa", "fa2", "fa2-torch", "fa3")),
    pytest.param("sdpa", "learned", id="sdpa-learned-bf16"),
])
@torch.inference_mode()
def test_cuda_cached_paths_match_full_prefix_with_gqa_and_smear(backend, residual_mode, monkeypatch):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    torch.manual_seed(123)
    config = GPTConfig(
        sequence_len=64, vocab_size=128, n_layer=3, n_head=4, n_kv_head=2,
        n_embd=256, window_pattern="L", residual_mode=residual_mode,
        compute_dtype="bfloat16", smear=True,
    )
    model = GPT(config).cuda().eval()
    model.init_weights()
    try:
        selected = model.configure_attention_backend("cuda", backend)
    except RuntimeError as error:
        if backend == "sdpa":
            raise
        pytest.skip(str(error))
    assert selected == backend
    model.smear_lambda.fill_(0.8)
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.03)
    ids = torch.randint(config.vocab_size, (2, 41), device="cuda")
    model.window_sizes = [(7, 0), (7, 0), (64, 0)]
    if backend == "fa2-torch":
        # The first eight keys fit. A multi-token continuation needs a local mask.
        cache = make_cache(model, batch_size=2, seq_len=64)
        model(ids[:, :8], kv_cache=cache)
        before = cache_state(cache)
        with pytest.raises(RuntimeError, match="requires full attention"):
            model(ids[:, 8:11], kv_cache=cache)
        assert_cache_unchanged(cache, before)
        model.window_sizes = [(64, 0)] * config.n_layer
    check_cached_paths(model, ids, (6, 8, 11, 23, 40, 41),
                       tol=0.05 if config.compute_dtype == "bfloat16" else 0.01)


@torch.inference_mode()
def test_last_logits_projects_only_the_final_position(model, monkeypatch):
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    expected = model(ids)[:, -1:, :]
    projected_shapes = []
    original_forward = model.lm_head.forward

    def record_projection(x):
        projected_shapes.append(tuple(x.shape))
        return original_forward(x)

    monkeypatch.setattr(model.lm_head, "forward", record_projection)
    cache = make_cache(model)
    last = model(ids, kv_cache=cache, logits_mode="last")

    assert last.shape == (1, 1, model.config.vocab_size)
    assert projected_shapes == [(1, 1, model.config.n_embd)]
    torch.testing.assert_close(last, expected, atol=1e-5, rtol=1e-5)
    assert cache.get_pos() == ids.size(1)


@torch.inference_mode()
def test_none_updates_cache_and_smear_before_following_decode(model, monkeypatch):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    full = model(ids)
    reference_cache = make_cache(model)
    model(ids[:, :3], kv_cache=reference_cache)

    cache = make_cache(model)
    projected_shapes = []
    original_forward = model.lm_head.forward

    def record_projection(x):
        projected_shapes.append(tuple(x.shape))
        return original_forward(x)

    monkeypatch.setattr(model.lm_head, "forward", record_projection)
    assert model(ids[:, :3], kv_cache=cache, logits_mode="none") is None
    assert projected_shapes == []
    assert cache.get_pos() == 3
    assert_cache_unchanged(cache, cache_state(reference_cache))

    continuation = model(ids[:, 3:], kv_cache=cache, logits_mode="last")
    torch.testing.assert_close(continuation, full[:, -1:, :], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("logits_mode", "with_targets"), [
    ("invalid", False),
    ("last", True),
    ("none", True),
])
@torch.inference_mode()
def test_invalid_logits_modes_reject_before_cache_mutation(model, logits_mode, with_targets):
    cache = make_cache(model)
    before = cache_state(cache)
    ids = torch.tensor([[1, 2, 3]])
    targets = ids if with_targets else None

    with pytest.raises(ValueError):
        model(ids, targets=targets, kv_cache=cache, logits_mode=logits_mode)
    assert_cache_unchanged(cache, before)


@torch.inference_mode()
def test_none_requires_a_kv_cache(model):
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(TypeError, match="requires a KVCache"):
        model(ids, logits_mode="none")
    with pytest.raises(TypeError, match="requires a KVCache"):
        model(ids, kv_cache=object(), logits_mode="none")


def test_prefill_flops_account_for_last_position_projection(model):
    tokens = 5
    all_flops = model.estimate_prefill_flops(tokens)
    last_flops = model.estimate_prefill_flops(tokens, logits_mode="last")

    assert model.estimate_prefill_flops(tokens, logits_mode="all") == all_flops
    assert all_flops - last_flops == 2 * (tokens - 1) * model.lm_head.weight.numel()
    assert model.estimate_prefill_flops(1, logits_mode="last") == model.estimate_prefill_flops(1)
    with pytest.raises(ValueError, match="logits_mode"):
        model.estimate_prefill_flops(tokens, logits_mode="none")


@pytest.mark.parametrize("option", ["router_balance", "router_z_loss", "mtp_depth"])
@torch.inference_mode()
def test_training_options_rejected_before_cached_prefill(model, option):
    cache = make_cache(model)
    model(torch.tensor([[1, 2, 3, 4]]), kv_cache=cache)
    before = cache_state(cache)
    with pytest.raises(ValueError, match="Router losses|MTP requires"):
        model(torch.tensor([[5, 6]]), kv_cache=cache, logits_mode="none", **{option: 1})
    assert_cache_unchanged(cache, before)


@pytest.mark.parametrize("failure", ["block", "projection"])
@torch.inference_mode()
def test_failed_chunk_can_be_retried(model, monkeypatch, failure):
    ids = torch.arange(8).view(1, -1)
    cache = make_cache(model)
    model(ids[:, :4], kv_cache=cache, logits_mode="none")
    k, v, positions, prev = cache_state(cache)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        if failure == "block":
            patch.setattr(model.transformer.h[1], "forward", fail)
        else:
            patch.setattr(model, "_project_logits", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            model(ids[:, 4:6], kv_cache=cache, logits_mode="last")

    torch.testing.assert_close(cache.cache_seqlens, positions)
    torch.testing.assert_close(cache.prev_embedding, prev)
    torch.testing.assert_close(cache.k_cache[:, :, :4], k[:, :, :4])
    torch.testing.assert_close(cache.v_cache[:, :, :4], v[:, :, :4])
    retry = model(ids[:, 4:6], kv_cache=cache, logits_mode="last")
    torch.testing.assert_close(retry, model(ids[:, :6], logits_mode="last"))
    torch.testing.assert_close(model(ids[:, 6:], kv_cache=cache), model(ids)[:, 6:])
