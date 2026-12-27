"""Architecture identities, projection math, cache ownership and checkpoint contracts."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.config import ATTENTION_CHOICES
from nanochat.attention.dense import apply_rotary_emb
from nanochat.attention_report import configure_training_attention
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from scripts.attention_smoke import smoke_config
from scripts.bench_attention import EXTRA_CASES
from scripts.model_scale import preview_model
from scripts.scaling_law import plan
from scripts.training_cli import base_parser


def _config(name, **kw):
    return GPTConfig(n_embd=32, n_layer=4, n_head=4, n_kv_head=4, vocab_size=64,
                     sequence_len=32, compute_dtype="float32", attention_variant=name, **kw)


def test_comparison_covers_all_choices_and_has_distinct_bound_configs():
    path = Path(__file__).parents[1] / "runs/attention_comparison.json"
    spec = json.loads(path.read_text())
    parser = base_parser()
    digests, choices, budgets, tiny = set(), set(), set(), set()
    for name, flags in plan(spec, ablation=True):
        args = parser.parse_args(flags)
        config = preview_model(args, 64, "float32").config
        document = bind_model_config(config)
        assert parse_model_config(document, require_digest=True) == config
        assert document["model_config_sha256"] not in digests, name
        digests.add(document["model_config_sha256"])
        choices.add(args.attention)
        assert args.independent_documents is None
        assert not hasattr(args, "reset_document_positions")
        tiny.add(bind_model_config(smoke_config(args))["model_config_sha256"])
        budgets.add((args.num_iterations, args.total_batch_size, args.model_seed, args.data_shuffle_seed))
    assert choices == set(ATTENTION_CHOICES)
    assert len(tiny) == len(digests) == len(ATTENTION_CHOICES) + len(EXTRA_CASES)
    assert len(budgets) == 1


@pytest.mark.parametrize("name, options", [
    ("moba", {"attention_block_size": 0}), ("linformer", {"attention_block_size": 4096}),
    ("tpa", {"tpa_rank": False}), ("tpa", {"tpa_rank": 0}), ("retnet", {"tpa_rank": 4}),
    ("gla", {"attention_block_size": 8}),
])
def test_invalid_mechanism_parameters(name, options):
    with pytest.raises(ValueError):
        GPT(_config(name, **options))


def test_tensor_products_match_explicit_outer_products():
    model = GPT(_config("tpa", tpa_rank=3))
    model.init_weights()
    attention = model.transformer.h[0].attn
    x = torch.randn(2, 5, 32)
    rope = model.cos[:, :5], model.sin[:, :5]
    actual = attention.project(x, rope)
    for index, layer in enumerate((attention.q_factors, attention.k_factors, attention.v_factors)):
        heads, channels = layer(x).view(2, 5, 3, 12).split((4, 8), -1)
        expected = (heads.unsqueeze(-1) * channels.unsqueeze(-2)).mean(dim=2)
        if index != 2:
            expected = apply_rotary_emb(expected, *rope)
        torch.testing.assert_close(actual[index], expected)


def test_differential_matches_two_explicit_causal_maps():
    model = GPT(_config("differential"))
    model.init_weights()
    layer = model.transformer.h[2].attn
    q, k, v = torch.randn(3, 2, 6, 4, 8)
    visible = torch.ones(2, 6, 6, dtype=torch.bool).tril()
    scores = []
    for i in range(2):
        logits = torch.einsum("bthd,bshd->bhts", q[..., i::2], k[..., i::2]) / 2
        scores.append(logits.masked_fill(~visible[:, None], -torch.inf).softmax(-1))
    a, b, c, d = layer.lambda_vectors
    scale = (a * b).sum().exp() - (c * d).sum().exp() + layer.lambda_init
    diff = torch.einsum("bhts,bshd->bthd", scores[0] - scale * scores[1], v)
    expected = F.rms_norm(diff, (8,), eps=1e-5) * (1 - layer.lambda_init)
    torch.testing.assert_close(layer.attend(None, q, k, v, None, visible), expected)


@pytest.mark.parametrize("name,sources", [
    ("gemma-kv", [0, 1, 2, 3, 2, 2, 2, 3]),
    ("yoco", [0, 1, 2, 3, 4, 4, 4, 4]),
])
def test_cross_layer_kv_ownership_and_gradient(name, sources):
    model = GPT(replace(_config(name, short_window=3), n_layer=8))
    model.init_weights()
    layers = [block.attn for block in model.transformer.h]
    assert [layer.source for layer in layers] == sources
    assert model.kv_cache_layers() == tuple(sorted(set(sources)))
    assert model.kv_bytes_per_token() == len(set(sources)) * 32 * 2 * 4
    assert model.kv_read_bytes(10) == sum(min(w + 1, 10) for w, _ in model.window_sizes) * 32 * 2 * 4
    assert all(hasattr(layer, "c_k") == layer.owns_kv for layer in layers)
    for layer in layers:
        torch.nn.init.normal_(layer.c_proj.weight, std=0.1)
    shared = {}
    rope = model.cos[:, :10], model.sin[:, :10]
    inputs = torch.randn(1, 10, 32)
    source = sources[-1]
    layers[source](inputs, rope, model.window_sizes[source], None, shared=shared)
    layers[-1](inputs, rope, model.window_sizes[-1], None, shared=shared).square().mean().backward()
    for matrix in (layers[source].c_k, layers[source].c_v, layers[-1].c_q):
        assert matrix.weight.grad.isfinite().all() and matrix.weight.grad.norm() > 0


@pytest.mark.parametrize("name,options,states", [
    ("gated-dsa+indexcache", {"dsa_mla": True, "sparse_budget": 3}, {0, 2}),
    ("kda+mla+dsa", {"sparse_budget": 3}, {0, 1, 2, 3}),
    ("gemma-kv", {"short_window": 3}, set()), ("yoco", {"short_window": 3}, set()),
    ("performer", {}, {0, 1, 2, 3}), ("mamba+swa", {"short_window": 3}, {0, 1, 2}),
])
@torch.inference_mode()
def test_compact_cache_and_prefix_copy(name, options, states):
    torch.manual_seed(73)
    cfg = _config(name, **options)
    model = GPT(cfg).eval()
    model.init_weights()
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.03)
    ids = torch.randint(64, (2, 32))
    ids[1, :17] = ids[0, :17]
    layout = model.kv_cache_options()
    assert layout["latent"] == cfg.latent_dsa
    a, b = [KVCache(batch, 4, 32, 8, 4, "cpu", torch.float32, **layout) for batch in (1, 2)]
    model(ids[:1, :17], kv_cache=a, logits_mode="none")
    assert set(a.hybrid) == states
    b.k_cache.fill_(torch.nan)
    b.v_cache.fill_(torch.inf)
    b.prefill(a)
    result = torch.cat([model(chunk, kv_cache=b) for chunk in ids[:, 17:].split([2, 12, 1], 1)], 1)
    torch.testing.assert_close(result, model(ids)[:, 17:], atol=1e-6, rtol=1e-5)
    b.reset()
    assert not b.hybrid and not b.pending_hybrid


@pytest.mark.parametrize("name", ["gemma-kv", "yoco"])
@pytest.mark.parametrize("mode", ["alternate", "block"])
def test_shared_kv_recomputation_keeps_gradients_and_runs_again(name, mode):
    torch.manual_seed(901)
    model = GPT(replace(_config(name, short_window=3), n_layer=8))
    model.init_weights()
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.03)
    ids = torch.randint(64, (2, 12))
    expected = model(ids, targets=ids)
    expected.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    model.recompute_mode = mode
    calls = []
    for i, block in enumerate(model.transformer.h):
        block.attn.c_q.register_forward_pre_hook(lambda _, args, idx=i: calls.append(idx))
    actual = model(ids, targets=ids)
    actual.backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for n, p in model.named_parameters():
        if n in grads:
            torch.testing.assert_close(p.grad, grads[n], rtol=0, atol=0)
    assert [calls.count(i) for i in range(8)] == [2 if mode == "block" or i % 2 == 0 else 1 for i in range(8)]


@pytest.mark.parametrize("name,backend", [("gla", "torch"), ("nsa", "torch"), ("mamba+swa", "torch+sdpa")])
def test_reference_preflight_distinguishes_policy_from_execution(name, backend, tmp_path):
    model = GPT(_config(name))
    report = configure_training_attention(model, torch.device("cpu"), "auto", 1, True, tmp_path, 0)
    assert report["selected"] == "sdpa" and report["training_backend"] == backend
    assert report["attention_layers"] == [type(b.attn).__name__ for b in model.transformer.h]


@pytest.mark.parametrize("name", ["gla", "retnet", "moba", "reformer", "chunked+nope"])
def test_reference_compiled_projection_only_used_in_training(name):
    model = GPT(_config(name))
    model.init_weights()
    layer = model.transformer.h[0].attn
    calls = []

    def wrapper(module, x, rope):
        calls.append(module)
        return module.project(x, rope)

    layer.compiled_projection = wrapper
    ids = torch.arange(12).unsqueeze(0)
    model(ids, targets=ids)
    model.eval()(ids)
    assert calls == [layer]


def test_chunked_attention_boundaries_and_nope_readout():
    model = GPT(_config("chunked+nope", attention_block_size=4))
    model.init_weights()
    chunk = model.transformer.h[0].attn
    global_layer = model.transformer.h[3].attn
    x = torch.randn(1, 8, 32)
    rope = model.cos[:, :8], model.sin[:, :8]
    other_rope = tuple(t.flip(1) for t in rope)
    torch.testing.assert_close(global_layer.project(x, rope), global_layer.project(x, other_rope))
    assert not torch.equal(chunk.project(x, rope)[0], chunk.project(x, other_rope)[0])
    q = torch.zeros(1, 8, 4, 8)
    v = torch.arange(8.).view(1, 8, 1, 1).expand_as(q)
    visible = torch.ones(1, 8, 8, dtype=torch.bool).tril()
    y = chunk.attend(x, q, q, v, torch.arange(8)[None], visible)
    torch.testing.assert_close(y[0, :, 0, 0], torch.tensor([0., .5, 1., 1.5, 4., 4.5, 5., 5.5]))


def test_delta_product_has_multiple_updates_without_intertoken_decay():
    x = torch.randn(2, 7, 32)
    for name in ("delta-product", "gdp"):
        model = GPT(_config(name))
        model.init_weights()
        _, _, log_decay, beta = model.transformer.h[0].attn.project_inputs(x)
        assert beta.shape == (2, 7, 3, 4)
        assert (beta > 0).all() and (beta < 1).all()
        if name == "delta-product":
            assert log_decay.eq(0).all()
        else:
            assert log_decay.lt(0).all()


@pytest.mark.parametrize("latent", [False, True])
def test_indexcache_recomputes_expanded_kv_with_exact_selector_gradients(monkeypatch, latent):
    from nanochat.attention import dsa

    torch.manual_seed(39)
    cfg = _config("gated-dsa+indexcache", dsa_mla=latent, sparse_budget=8)
    model = GPT(replace(cfg, sequence_len=80))
    model.init_weights()
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.05)
    ids = torch.randint(64, (2, 79))
    docs = (torch.arange(79)[None] >= torch.tensor([[13], [35]])).long()

    def train():
        model.zero_grad(set_to_none=True)
        loss = model(ids, targets=ids, document_ids=docs)
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    with monkeypatch.context() as patch:
        patch.setattr(dsa, "recompute", lambda fn, *args: fn(*args))
        expected = train()
    calls = []
    gather = dsa.DeepSeekSparseAttention._gather

    def record(module, *args):
        calls.append(module.layer_idx)
        return gather(module, *args)

    monkeypatch.setattr(dsa.DeepSeekSparseAttention, "_gather", record)
    actual = train()
    assert [calls.count(i) for i in range(4)] == [4] * 4  # Two chunks in each direction.
    assert actual[1]["transformer.h.0.attn.index_q.weight"].norm() > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
