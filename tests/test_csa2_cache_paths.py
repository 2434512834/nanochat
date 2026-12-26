"""CSA2 cache writes, selected masks and learned-pooling dispatch."""
import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig


def _model(learned=False, dtype="float32"):
    torch.manual_seed(24)
    model = GPT(GPTConfig(n_layer=3, n_head=4, n_kv_head=4, n_embd=32, sequence_len=192,
                          vocab_size=64, compute_dtype=dtype, attention_variant="csa2",
                          sparse_budget=5, csa_learned_pool=learned))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.05)
    return model


def _cache(model):
    cache = KVCache(2, 4, 192, 8, 3, "cpu", model.compute_dtype, kv_layers=(0,))
    cache.k_cache.fill_(torch.nan)
    cache.v_cache.fill_(torch.inf)
    return cache


def test_learned_pool_uses_consistent_layout_and_gradients():
    model = _model(learned=True)
    ids = torch.randint(64, (2, 73))

    def evaluate():
        model.zero_grad(set_to_none=True)
        loss = model(ids, targets=ids)
        loss.backward()
        assert model.transformer.h[0].attn.pool.weight.grad.count_nonzero()
        return loss.detach(), {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    reference = evaluate()
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "torch"
    torch.testing.assert_close(evaluate(), reference, atol=0, rtol=0)


@torch.inference_mode()
def test_only_full_layer_writes_token_kv(monkeypatch):
    model = _model().eval()
    x = torch.randn(2, 9, 32)
    tables = model.cos[:, 3:12], model.sin[:, 3:12]
    actual, expected = _cache(model), _cache(model)
    for cache in (actual, expected):
        cache.k_cache[:, :, :3, 0].zero_()
        cache.v_cache[:, :, :3, 0].zero_()
        cache.advance(3)
    model.transformer.h[0].attn(x, tables, (-1, 0), expected, shared={}, _validated_pos=3)
    for block in model.transformer.h:
        attn = block.attn
        monkeypatch.setattr(attn, "project", lambda *_: pytest.fail("computed a discarded query"))
        assert attn(x, tables, (-1, 0), actual, shared={}, _validated_pos=3, _store_only=True) is None
    assert actual.get_pos() == 3
    for field in ("k_cache", "v_cache"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=0, rtol=0, equal_nan=True)
    with pytest.raises(ValueError, match="validated cache position"):
        model.transformer.h[0].attn(x, tables, (-1, 0), None, _store_only=True)


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@torch.no_grad()
def test_compact_cached_selection_matches_full_ranking(learned, dtype):
    model = _model(learned, dtype).eval().requires_grad_(False)
    ref, fast = _cache(model), _cache(model)
    # Tied scores, partially filled groups, chunk boundary and final legal slot.
    model.transformer.h[0].attn.index_q.weight.zero_()
    ids = torch.randint(64, (2, 192))
    for chunk in ids.split([128, 1, 3, 59, 1], dim=1):
        # Grad mode ranks the full history, even when inference shortens it.
        with torch.enable_grad():
            expected = model(chunk, kv_cache=ref)
        actual = model(chunk, kv_cache=fast)
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert ref.get_pos() == fast.get_pos() == 192


@pytest.mark.parametrize("length,grad", [(1, False), (1, True), (2, False)])
def test_reuse_shares_gather_only_for_single_step_inference(monkeypatch, length, grad):
    model = _model().eval()
    cache = _cache(model)
    shared = {}
    captured = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def record(q, k, v, **kwargs):
        captured.append((k, v))
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    with torch.set_grad_enabled(grad):
        for pos in (0, length):
            x = torch.randn(2, length, 32)
            tables = model.cos[:, pos:pos+length], model.sin[:, pos:pos+length]
            for block in model.transformer.h:
                x = block.attn(x, tables, (-1, 0), cache, shared=shared, _validated_pos=pos)
            assert x.isfinite().all()
            assert "gathered" not in shared
            assert len(captured) == 3
            for a, b in zip(captured[1], captured[2]):
                assert (a is b) == (length == 1 and not grad)
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            captured.clear()
            cache.advance(length)


@pytest.mark.parametrize("training_layer", [0, 1])
@torch.no_grad()
def test_reindex_uses_full_layer_layout_in_mixed_mode(training_layer):
    model = _model().eval()
    ids = torch.randint(64, (2, 135))
    expected = model(ids, kv_cache=_cache(model))
    model.transformer.h[training_layer].attn.train()
    actual = model(ids, kv_cache=_cache(model))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
