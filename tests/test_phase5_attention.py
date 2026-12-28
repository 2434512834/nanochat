"""Cross-check expanded and latent DSA caches against ordinary GPT forwards."""

import pytest
import torch

from nanochat.engine import KVCache
from nanochat.flash_attention import SDPA, flash_attn_func, preflight_attention_backend
from nanochat.gpt import GPT, GPTConfig


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if request.param == "cuda" else []):
        torch.random.default_generator.manual_seed(191)
        if request.param == "cuda":
            torch.cuda.manual_seed(191)
        yield request.param


def _model(device, heads, **options):
    cfg = GPTConfig(n_layer=4, n_head=heads, n_kv_head=heads, n_embd=64, sequence_len=24,
                    vocab_size=64, dsa_mla=True, compute_dtype="float32", **options)
    model = GPT(cfg).to(device).eval()
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    for i in range(cfg.n_layer):
        torch.nn.init.normal_(model.get_parameter(f"transformer.h.{i}.attn.c_proj.weight"), std=0.1)
    return model


def _cache(model, latent):
    cfg = model.config
    return KVCache(2, cfg.n_kv_head, cfg.sequence_len, cfg.attention_head_dim, cfg.n_layer,
                   model.get_device(), model.compute_dtype, kv_layers=model.kv_cache_layers(),
                   latent=latent)


@pytest.mark.parametrize("heads", [2, 4])
@torch.inference_mode()
def test_dsa_dense_warmup_latent_cache_matches_full_logits(heads, device):
    # At four heads latent width equals head width, hiding a missing V projection.
    model = _model(device, heads, dsa_top_k=4, window_pattern="SL", short_window=3)
    for block in model.transformer.h:
        block.attn.dense_warmup = True
    tokens = torch.randint(64, (2, 13), device=device)
    expected = model(tokens)
    cache = _cache(model, latent=True)
    actual = torch.cat([model(part, kv_cache=cache) for part in tokens.split([5, 7, 1], 1)], 1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    assert cache.get_pos() == tokens.size(1)


@torch.inference_mode()
def test_kimi_expanded_dsa_cache_needs_only_recurrent_state(device):
    model = _model(device, 4, attention_variant="kda+dsa", text_profile="kimi-pro",
                   attention_last_readout="readout", sparse_budget=4)
    tokens = torch.randint(64, (2, 13), device=device)
    expected = model(tokens)
    cache = _cache(model, latent=False)
    model(tokens[:, :5], kv_cache=cache, logits_mode="none")
    assert set(cache.hybrid) == {0, 1, 2}
    actual = torch.cat([model(part, kv_cache=cache) for part in tokens[:, 5:].split([7, 1], 1)], 1)
    torch.testing.assert_close(actual, expected[:, 5:], atol=2e-5, rtol=2e-4)
    # Still require an index for the same model's *latent* DSA cache.
    latent = _cache(model, latent=True)
    model(tokens[:, :5], kv_cache=latent, logits_mode="none")
    del latent.hybrid[3]
    with pytest.raises(ValueError, match="Missing hybrid"):
        model(tokens[:, 5:6], kv_cache=latent)
    assert latent.get_pos() == 5


@pytest.mark.parametrize("fault", ["hybrid", "previous_token", "allocation"])
@torch.inference_mode()
def test_prefill_never_broadcasts_partial_rows_or_commits_on_clone_failure(fault, device, monkeypatch):
    model = _model(device, 4, dsa_top_k=4, ngram_buckets=37)
    source, dest = _cache(model, latent=True), _cache(model, latent=True)
    tokens = torch.randint(64, (2, 6), device=device)
    model(tokens[:, :5], kv_cache=source)
    error = ValueError
    with monkeypatch.context() as patch:
        if fault == "hybrid":
            patch.setitem(source.hybrid, 0, (source.hybrid[0][0][:1],))
        elif fault == "previous_token":
            patch.setattr(source, "prev_token", source.prev_token[:1])
        else:
            _fail_token_clone(patch)
            error = torch.OutOfMemoryError
        with pytest.raises(error):
            dest.prefill(source)
    assert dest.get_pos() == 0 and dest.state_owner is None
    assert dest.prev_token is None and dest.prev_embedding is None and not dest.hybrid
    assert not dest.k_cache.count_nonzero() and not dest.v_cache.count_nonzero()
    dest.prefill(source)
    actual = model(tokens[:, 5:], kv_cache=dest)
    torch.testing.assert_close(actual, model(tokens)[:, 5:], atol=2e-5, rtol=2e-4)


def _fail_token_clone(patch):
    clone = torch.Tensor.clone

    def fail(tensor, *args, **kwargs):
        if tensor.shape == (2, 1) and tensor.dtype == torch.long:
            raise torch.OutOfMemoryError("injected bigram allocation failure")
        return clone(tensor, *args, **kwargs)

    patch.setattr(torch.Tensor, "clone", fail)


@torch.inference_mode()
def test_bigram_decode_allocation_failure_does_not_advance_cursor(device, monkeypatch):
    model = _model(device, 4, dsa_top_k=4, ngram_buckets=37)
    tokens = torch.randint(64, (2, 6), device=device)
    cache = _cache(model, latent=True)
    model(tokens[:, :5], kv_cache=cache)
    embedding, indices = cache.prev_embedding, cache.hybrid
    with monkeypatch.context() as patch:
        _fail_token_clone(patch)
        with pytest.raises(torch.OutOfMemoryError, match="injected bigram"):
            model(tokens[:, 5:], kv_cache=cache)
    assert cache.get_pos() == 5 and cache.prev_embedding is embedding and cache.hybrid is indices
    assert torch.equal(cache.prev_token, tokens[:, 4:5])
    actual = model(tokens[:, 5:], kv_cache=cache)
    torch.testing.assert_close(actual, model(tokens)[:, 5:], atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("length,outer_inference", [(1, False), (2, True)])
def test_attention_preflight_respects_short_context_and_restores_mode(device, length, outer_inference):
    report = {}
    rng_state = torch.get_rng_state if device == "cpu" else torch.cuda.get_rng_state
    initial = rng_state()
    with torch.inference_mode(outer_inference):
        preflight_attention_backend(SDPA, device, torch.float32, 8, 4, 2, [(1, 0)],
                                    batch_size=2, sequence_len=length, report=report)
        assert torch.is_inference_mode_enabled() == outer_inference
    assert report["checks"] == [
        dict(window=[1, 0], forward=True, backward=True, kv_prefill=1, kv_decode=length - 1, cache_batch=1)
    ]
    assert torch.equal(initial, rng_state())


@pytest.mark.parametrize("case", ["missing_key_row", "missing_value_head", "empty_keys"])
def test_unbatched_or_empty_kv_cannot_broadcast_into_other_rows(case):
    q = torch.zeros(2, 3, 4, 8)
    k = v = torch.ones(2, 7, 4, 8)
    if case == "missing_key_row":
        k = k[:1]
    elif case == "missing_value_head":
        v = v[:, :, :1]
    else:
        k = v = k[:, :0]
    with pytest.raises(ValueError):
        flash_attn_func(q, k, v, causal=True, backend=SDPA)


def test_empty_batch_rejected_before_sparse_chunk_planning(device):
    model = _model(device, 4, dsa_top_k=4)
    with pytest.raises(ValueError, match="batch"):
        model(torch.empty((0, 3), dtype=torch.long, device=device))


def test_dynamic_gqa_training_fullgraph_preserves_gradients(device):
    def attention(q, k, v):
        return flash_attn_func(q, k, v, causal=True, window_size=(2, 0), backend=SDPA)

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    compiled = torch.compile(attention, backend="eager", dynamic=True, fullgraph=True)
    for nq, nk in [(3, 7), (9, 11), (7, 7), (1, 1), (8, 5)]:
        inputs = [torch.randn(2, n, h, 16, device=device, dtype=dtype)[..., ::2].requires_grad_()
                  for n, h in ((nq, 4), (nk, 2), (nk, 2))]
        expected = attention(*inputs)
        actual = compiled(*inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.randn_like(expected)
        reference = torch.autograd.grad(expected, inputs, grad)
        for got, ref in zip(torch.autograd.grad(actual, inputs, grad), reference, strict=True):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
