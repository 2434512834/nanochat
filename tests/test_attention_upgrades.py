import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.selection import stable_indices
from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.hybrids import GatedDeltaProduct, KimiDeltaAttention, SparseMQA
from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config


def make(**kwargs):
    torch.manual_seed(97)
    cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=32, vocab_size=64,
                    sequence_len=512, compute_dtype="float32", **kwargs)
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.1)
    return model


def test_topk_ties_and_padding():
    scores = torch.randint(-2, 4, (2, 23, 1027)).float()
    scores[:, 0].fill_(-torch.inf)
    scores[:, 1, 3:] = -torch.inf
    ids = stable_indices(scores, 16)
    assert torch.equal(ids, scores.argsort(dim=-1, descending=True, stable=True)[..., :16])


@torch.no_grad()
def test_latent_cache():
    model = make(use_mla=True, window_pattern="SL", short_window=5).eval()
    x = torch.randint(64, (2, 83))
    x[1, :19] = x[0, :19]
    source = KVCache(1, 4, 19, 8, 4, "cpu", torch.float32, latent=True)
    cache = KVCache(2, 4, 83, 8, 4, "cpu", torch.float32, latent=True)
    model(x[:1, :19], kv_cache=source)
    cache.prefill(source)
    result = torch.cat([model(chunk, kv_cache=cache) for chunk in x[:, 19:].split([7, 56, 1], 1)], 1)
    torch.testing.assert_close(result, model(x)[:, 19:], atol=2e-6, rtol=1e-4)
    assert model.kv_bytes_per_token() == (cache.k_cache.nbytes+cache.v_cache.nbytes)//166 == 192
    cache.reset()
    torch.testing.assert_close(model(x, kv_cache=cache), model(x), atol=2e-6, rtol=1e-4)
    with pytest.raises(ValueError):
        KVCache(2, 4, 83, 8, 4, "cpu", torch.float32).prefill(source)


@pytest.mark.parametrize("options", [
    dict(attention_variant="gated-dsa+indexcache", sparse_budget=5, index_refresh_threshold=.999),
    dict(qsa_budget=8, qsa_multiscale=True),
    dict(attention_variant="csa2", sparse_budget=3, csa_learned_pool=True),
])
def test_adaptive_cache_and_packing(options, monkeypatch):
    m = make(**options)
    x = torch.randint(64, (2, 85))
    m(x, targets=x).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    m.eval()
    with torch.no_grad():
        cache = KVCache(2, 4, 85, 8, 4, "cpu", torch.float32)
        out = [m(part, kv_cache=cache) for part in x.split([16, 68, 1], 1)]
        torch.testing.assert_close(torch.cat(out, 1), m(x), atol=3e-6, rtol=1e-4)
        docs = (torch.arange(85) >= 17).long().expand(2, -1)
        packed = m(x, document_ids=docs)
        with monkeypatch.context() as positions:
            positions.setattr(m, "cos", m.cos[:, 17:])
            positions.setattr(m, "sin", m.sin[:, 17:])
            separate = m(x[:, 17:])
        torch.testing.assert_close(packed[:, 17:], separate, atol=3e-6, rtol=1e-4)


@pytest.mark.parametrize("cls", [KimiDeltaAttention, GatedDeltaNet, GatedDeltaProduct])
@torch.no_grad()
def test_long_delta_state(cls):
    torch.manual_seed(234)
    net = cls(GPTConfig(n_head=2, n_kv_head=2, n_embd=32), 0).eval()
    torch.nn.init.uniform_(net.taps, -.5, .5)
    x = torch.randn(1, 2049, 32)
    cache = KVCache(1, 2, 2049, 16, 1, "cpu", torch.float32)
    def run():
        y = net(x, None, (-1,0), cache, _validated_pos=0)
        return (y, *cache.pending_hybrid[0])
    result = run()
    net.parallel_stride = None
    reference = run()
    for a, b in zip(result, reference):
        assert a.isfinite().all()
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)


def test_shared_kv_path():
    net = SparseMQA(GPTConfig(n_head=4, n_kv_head=4, n_embd=32), 0)
    tensors = [torch.randn(2, 17, h, 8, requires_grad=True) for h in (4, 1, 1)]
    ids = torch.randint(17, (2, 17, 5))
    scores = torch.randn(2, 17, 5, requires_grad=True)
    a = net._gather(*tensors, ids, scores)
    b = DeepSeekSparseAttention._gather(net, *tensors, ids, scores)
    torch.testing.assert_close(a, b)
    for p, q in zip(*(torch.autograd.grad(y.sum(), tensors+[scores]) for y in (a,b))):
        torch.testing.assert_close(p, q, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("multiscale", [True, False, "adaptive"])
def test_compact_qsa_matches_masked(multiscale):
    from nanochat.attention_common import apply_rotary_emb
    model = make(qsa_budget=8, qsa_multiscale=bool(multiscale), qsa_adaptive=multiscale == "adaptive")
    layer = model.transformer.h[3].attn
    x = torch.randn(2, 129, 32, requires_grad=True)
    cs = (model.cos[:, :129], model.sin[:, :129])
    result = layer(x, cs, (-1, 0), None)
    q, k, v = layer.project(x, cs)
    iq = layer.index_q(x).view(2, 129, 4, 8)
    iq = apply_rotary_emb(F.rms_norm(iq, (8,), eps=1e-6), *cs)
    mask = layer._mask(iq, layer.index_k(x), *(a.expand(2,-1,-1,-1) for a in cs), None)
    full = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2),
                                          v.transpose(1,2), attn_mask=mask[:, None])
    full = layer.c_proj(full.transpose(1,2).reshape_as(x) * layer.gate(x).sigmoid())
    torch.testing.assert_close(result, full, atol=2e-6, rtol=1e-4)
    for a, b in zip(*(torch.autograd.grad(y.sum(), [x, layer.index_q.weight]) for y in (result, full))):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=2e-4)


def test_index_quality_sparse_only():
    from nanochat.attention.indexer_loss import IndexTeacher
    model = make(dsa_top_k=4)
    obs = IndexTeacher()
    model.transformer.h[0].attn.observer = obs
    with torch.no_grad():
        model(torch.randint(64, (2, 69)))
    row = obs.summary()
    assert row["queries"] == 138 and row["sparse_queries"] == 130
    assert 0 <= row["sparse_mass"] <= row["attention_mass"]
    assert 0 <= row["sparse_recall"] <= row["recall"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_long_cuda_ties():
    scores = torch.randint(-8, 9, (2, 8, 32768), device="cuda").float()
    scores[:, 0, 8:] = -torch.inf
    expected = scores.argsort(dim=-1, descending=True, stable=True)[..., :64]
    assert torch.equal(stable_indices(scores, 64), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("options", [
    dict(use_mla=True), dict(qsa_budget=16, qsa_multiscale=True),
    dict(attention_variant="csa2", sparse_budget=4, csa_learned_pool=True),
    dict(attention_variant="gated-dsa+indexcache", sparse_budget=4, index_refresh_threshold=.999),
    dict(attention_variant="gdp+sparse-mqa", sparse_budget=4),
])
def test_cuda_training(options):
    torch.manual_seed(31)
    cfg = GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=128, vocab_size=128,
                    sequence_len=257, compute_dtype="bfloat16", **options)
    model = GPT(cfg).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    ids = torch.randint(128, (2, 257), device="cuda")
    model(ids, targets=ids).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    if cfg.use_mla:
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=.05)
        model.eval()
        with torch.no_grad():
            cache = KVCache(2, 4, 257, 32, 4, "cuda", torch.bfloat16, latent=True)
            out = torch.cat([model(part, kv_cache=cache) for part in ids.split([256, 1], 1)], 1)
            torch.testing.assert_close(out, model(ids), atol=.003, rtol=.05)


def test_adaptive_reuse_refreshes_only_drifted_rows():
    m = make(attention_variant="gated-dsa+indexcache", sparse_budget=3, index_refresh_threshold=.5)
    first, second = (block.attn for block in m.transformer.h[:2])
    x = torch.randn(2, 6, 32)
    prior = x.clone()
    prior[0, 4].neg_()
    k = torch.randn(2, 6, 4, 8)
    mask = torch.ones(6, 6, dtype=torch.bool).tril()
    cached = (torch.zeros(2,6,3,dtype=torch.long), torch.full((2,6,3), 50.))
    ids, scores = second._refresh(x, k, mask, prior, first, cached)
    assert (scores[1] == 50.).all() and (scores[0, :4] == 50.).all()
    assert (scores[0,4] != 50.).all() and (ids[0,4] <= 4).all()
    assert (cached[1] == 50.).all()


def test_delta_extreme_decay():
    from nanochat.attention.delta_chunk import chunk_delta
    layer = KimiDeltaAttention(GPTConfig(n_head=2, n_kv_head=2, n_embd=32), 0)
    torch.nn.init.uniform_(layer.taps, -.5, .5)
    raw = torch.randn(1, 33, 96)
    log_decay = -torch.ones(1, 33, 2, 16)
    log_decay[:, :3] = -2e38
    beta = torch.rand(1, 33, 1, 2)
    state, history = torch.randn(1, 2, 16, 16), torch.randn(1, 3, 96)
    actual = chunk_delta(raw, log_decay, beta, state, history, None, layer.taps)
    expected = layer._scan(raw, log_decay.exp(), beta, state, history, None)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
