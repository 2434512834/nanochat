"""Single-head sparse KV storage must preserve the legacy wide-cache semantics."""
import pytest
import torch

from nanochat.engine import Engine, KVCache
from nanochat.gpt import GPT, GPTConfig


def _model(depth, **options):
    torch.manual_seed(71)
    model = GPT(GPTConfig(n_layer=depth, n_head=4, n_kv_head=4, n_embd=32, sequence_len=136,
                          vocab_size=64, window_pattern="L", compute_dtype="float32", **options))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.08)
    return model.eval()


@pytest.fixture(params=["csa2", "gdp+sparse-mqa"])
def sparse(request):
    depth, layers = (7, (0, 3, 6)) if request.param == "csa2" else (8, (3, 7))
    model = _model(depth, attention_variant=request.param, sparse_budget=4)
    return model, layers


def _cache(model, rows=1, **options):
    cfg = model.config
    return KVCache(rows, cfg.n_kv_head, cfg.sequence_len, cfg.attention_head_dim, cfg.n_layer,
                   model.get_device(), model.compute_dtype, **options)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@torch.inference_mode()
def test_sparse_storage_matches_wide_prefill_and_decode(sparse, device):
    model, layers = sparse
    model.to(device)
    model.configure_attention_backend(device, "sdpa")
    options = model.kv_cache_options()
    assert options["single_kv_head"] is True
    narrow, wide = _cache(model, 2, **options), _cache(model, 2)
    assert narrow.kv_layers == layers
    assert narrow.n_heads == wide.n_heads == model.config.n_kv_head
    assert not wide.single_kv_head and wide.k_cache.size(-2) == wide.n_heads
    assert narrow.k_cache.shape == narrow.v_cache.shape == (len(layers), 2, 136, 1, 8)
    allocated = narrow.k_cache.nbytes + narrow.v_cache.nbytes
    assert model.kv_bytes_per_token() * 136 * 2 == allocated
    assert model.kv_read_bytes(136) * 2 == allocated

    # Poison unread positions, wide spare heads and non-owning layers.
    for cache in (narrow, wide):
        cache.k_cache.fill_(torch.nan)
        cache.v_cache.fill_(torch.inf)
    ids = torch.randint(64, (2, 136), device=device)
    end = 0
    for chunk, mode in zip(ids.split([3, 126, 6, 1], 1), ("none", "none", "last", "last"), strict=True):
        end += chunk.size(1)
        a, b = [model(chunk, kv_cache=cache, logits_mode=mode) for cache in (narrow, wide)]
        if mode == "last":
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert narrow.get_pos() == wide.get_pos() == end
        torch.testing.assert_close(narrow.hybrid, wide.hybrid, rtol=0, atol=0)
        for layer in layers:
            for small, large in zip(narrow.get_layer_cache(layer), wide.get_layer_cache(layer), strict=True):
                torch.testing.assert_close(small[:, :end], large[:, :end, :1], rtol=0, atol=0)
        assert narrow.k_cache[:, :, end:].isnan().all()
        assert narrow.v_cache[:, :, end:].isposinf().all()


@torch.inference_mode()
def test_sparse_cache_replication_and_incompatible_layout(sparse):
    model, layers = sparse
    options = model.kv_cache_options()
    source = _cache(model, **options)
    ids = torch.arange(11).view(1, -1)
    model(ids, kv_cache=source, logits_mode="none")
    batch = _cache(model, 2, **options)
    batch.prefill(source)
    assert batch.get_pos() == 11 and batch.state_owner is source.state_owner
    for key in ("k_cache", "v_cache"):
        expected = getattr(source, key).expand_as(getattr(batch, key))
        torch.testing.assert_close(getattr(batch, key), expected, rtol=0, atol=0)
    assert torch.isfinite(model(torch.tensor([[7], [9]]), kv_cache=batch)).all()
    assert source.get_pos() == 11 and not source.k_cache[:, :, 11:].count_nonzero()

    # Keep all logical dimensions and layer selections identical.
    wide = _cache(model, kv_layers=layers)
    assert source.kv_layers == wide.kv_layers and source.single_kv_head != wide.single_kv_head
    model(ids, kv_cache=wide, logits_mode="none")
    for dest, src in [(_cache(model, kv_layers=layers), source), (_cache(model, **options), wide)]:
        with pytest.raises(ValueError):
            dest.prefill(src)
        assert dest.get_pos() == 0 and dest.state_owner is None
        assert not dest.k_cache.count_nonzero() and not dest.v_cache.count_nonzero()


def test_engine_reuses_single_head_prefix(sparse):
    from test_engine import ByteTokenizer

    model, layers = sparse
    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=2**20)

    def generate():
        return engine.generate_batch(list(range(12)), cache_scope="test", prefix_length=9,
                                     prefill_chunk_size=4, temperature=0, max_tokens=3, enable_tools=False)

    first = generate()
    assert generate() == first
    assert engine.prefix_cache.hits == 1 and engine.prefix_cache.reused_tokens == 9
    snapshot, _ = next(iter(engine.prefix_cache.entries.values()))
    assert snapshot.kv_layers == layers and snapshot.k_cache.size(-2) == 1


@torch.inference_mode()
def test_dense_model_rejects_single_head_storage_before_writing():
    model = _model(2)
    assert not model.kv_cache_options().get("single_kv_head", False)
    cache = _cache(model, single_kv_head=True)
    with pytest.raises(ValueError):
        model(torch.tensor([[1, 2]]), kv_cache=cache, logits_mode="none")
    assert cache.get_pos() == 0 and cache.state_owner is None
    assert not cache.k_cache.count_nonzero() and not cache.v_cache.count_nonzero()
