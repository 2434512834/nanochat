"""Exercise QSA dispatch through GPT, including packed boundaries and cache growth."""
from dataclasses import replace

import pytest
import torch

from nanochat.attention.config import QSA_DEFAULTS
from nanochat.attention_report import qsa_execution
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config


def _config(**options):
    return replace(GPTConfig(sequence_len=80, vocab_size=32, n_layer=4, n_embd=32, n_head=4,
                             n_kv_head=4, qsa_budget=4, compute_dtype="float32"), **options)


def _model(device="cpu", **kwargs):
    torch.manual_seed(871)
    m = GPT(_config(**kwargs)).to(device)
    m.init_weights()
    for b in m.transformer.h:
        torch.nn.init.normal_(b.attn.c_proj.weight, std=.05)
    return m


def _cache(m, batch=2):
    c = m.config
    return KVCache(batch, c.n_kv_head, c.sequence_len, c.attention_head_dim, c.n_layer,
                   m.get_device(), m.compute_dtype, **m.kv_cache_options())


def test_historical_binding_and_strict_load():
    # Captured under schema 1, relu2, and the historical automatic layout.
    legacy = replace(_config(), ffn_activation="relu2", ffn_hidden_dim=None,
                     attention_layout="auto", attention_last_readout="auto")
    doc = bind_model_config(legacy, schema_version=1)
    assert not QSA_DEFAULTS.keys() & doc["model_config"].keys()
    assert doc["model_config_sha256"] == "8a8680fab7a6c5c011584c6037b39944e527e4ce764a1e594a6d5431e585db5b"
    assert parse_model_config(doc, require_digest=True) == legacy
    tampered = {**doc, "model_config": {**doc["model_config"], "qsa_budget": 8}}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        parse_model_config(tampered, require_digest=True)
    old = GPT(parse_model_config(doc, require_digest=True))
    changed = _model(ffn_activation="relu2", ffn_hidden_dim=None,
                     attention_layout="auto", attention_last_readout="auto",
                     qsa_attention_backend="compact", qsa_dynamic_rope=True)
    old.load_state_dict(changed.state_dict(), strict=True)
    assert parse_model_config(bind_model_config(changed.config), require_digest=True) == changed.config


def test_eval_override_preserves_checkpoint_and_cannot_inherit_extended_limit(monkeypatch, tmp_path):
    from nanochat import checkpoint_manager as manager
    from nanochat.inference import load_inference_model
    from test_checkpoint_manager import make_tokenizer

    tokenizer = make_tokenizer()
    model = _model(vocab_size=tokenizer.get_vocab_size())
    meta = dict(bind_model_config(model.config), checkpoint_id="old-qsa",
                context_policy=dict(runtime_max_len=100, validated_context_len=100, validation_record={}))
    monkeypatch.setattr(manager, "get_base_dir", lambda: tmp_path)
    checkpoint_dir = tmp_path / "base_checkpoints" / "test"
    manager.save_checkpoint(checkpoint_dir, 1, model.state_dict(), None, meta, tokenizer=tokenizer)
    opts = dict(qsa_attention_backend="compact", qsa_paged_cache=True, qsa_dynamic_rope=True)
    loaded, _, effective = load_inference_model("base", torch.device("cpu"), model_tag="test", step=1,
                                                qsa_overrides=opts, diagnostic_checkpoint=True)
    assert opts.items() <= effective["effective_qsa"].items()
    assert effective["model_config"] == meta["model_config"]
    assert loaded.context_policy.runtime_max_len == 80
    with pytest.raises(ValueError, match="QSA execution override"):
        loaded.context_policy._check_validation_record(loaded)
    with torch.inference_mode():
        x = torch.ones((2, 5), dtype=torch.long)
        torch.testing.assert_close(loaded(x, kv_cache=_cache(loaded)), model.eval()(x))
    assert qsa_execution(loaded) == {"3": "compact"}
    for phase, overrides in (("train", opts), ("eval", {"qsa_budget": 32})):
        with pytest.raises(manager.CheckpointCompatibilityError):
            manager.build_model(checkpoint_dir, 1, torch.device("cpu"), phase, qsa_overrides=overrides)


def test_qsa_unquantized_cache_and_model_scale():
    from nanochat.quantization.cache import make_cache
    from scripts.model_scale import build_model_meta, preview_model
    from scripts.training_cli import base_parser

    model = _model(qsa_paged_cache=True).eval()
    assert make_cache(model, 1, 16, "none").qsa_paged_cache
    with pytest.raises(ValueError, match="quantization"):
        make_cache(model, 1, 16, "int8")
    with pytest.raises(ValueError, match="growth"):
        make_cache(model, 1, 16, "none", growth_budget=4096)
    args = base_parser().parse_args(["--attention=gdn+qsa", "--qsa-attention-backend=triton",
                                     "--qsa-index-backend=triton", "--qsa-paged-cache",
                                     "--ffn-activation=relu2",
                                     "--embedding-precision=A"])
    assert preview_model(args, 512, "bfloat16").config.qsa_attention_backend == "triton"
    ref = build_model_meta(args, 12, "mha", 512, "bfloat16", aspect_ratio=64)
    assert all(getattr(ref.config, key) == default for key, default in QSA_DEFAULTS.items())


def test_public_qsa_choices_and_new_default():
    from scripts.model_scale import preview_model
    from scripts.training_cli import base_parser

    parser = base_parser()
    args = parser.parse_args(["--attention=gdn+qsa"])
    assert preview_model(args, 512, "bfloat16").config.qsa_attention_backend == "compact"
    for old_or_inference_only in ("legacy", "triton-block", "flashinfer"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--qsa-attention-backend", old_or_inference_only])
    for training_backend in ("reference", "compact", "triton"):
        assert parser.parse_args(["--qsa-attention-backend", training_backend]).qsa_attention_backend == training_backend


@pytest.mark.parametrize("options", [
    {"qsa_budget": None, "qsa_paged_cache": True},
    {"qsa_compact_indices": 1}, {"qsa_index_tile": 0}, {"qsa_attention_backend": "unavailable"},
    {"qsa_multiscale": True, "qsa_selected_backward": True},
    {"qsa_streaming_topk": True, "qsa_tie_policy": "upstream", "text_profile": "qwen4"},
    {"qsa_index_reuse": True, "qsa_attention_backend": "reference"},
])
def test_reject_incompatible_qsa(options):
    with pytest.raises(ValueError):
        GPT(_config(**options))


@pytest.mark.parametrize("backend", ["flashinfer", "triton", "triton-block"])
def test_no_silent_backend_substitution(backend):
    m = _model(qsa_attention_backend=backend)
    with pytest.raises(ValueError, match="CUDA"):
        m(torch.ones(1, 12, dtype=torch.long))
    assert not qsa_execution(m)


def test_compact_masked_gather_avoids_poisoned_kv():
    layer = _model(qsa_attention_backend="compact", n_kv_head=2).transformer.h[3].attn
    q = torch.ones(1, 1, 4, 8, requires_grad=True)
    k = torch.ones(1, 2, 2, 8)
    v = k.clone()
    k[:, 0], v[:, 0] = torch.nan, torch.inf
    ids = torch.tensor([[[0, 1, 0]]], dtype=torch.int32)
    bias = torch.tensor([[[-torch.inf, 0., -torch.inf]]], requires_grad=True)
    out = layer._attend_selected(q, k.requires_grad_(), v.requires_grad_(), ids, bias)
    torch.testing.assert_close(out, torch.ones_like(out))
    out.sum().backward()
    assert all(t.grad.isfinite().all() for t in (q, k, v, bias))
    assert not k.grad[:, 0].count_nonzero() and not v.grad[:, 0].count_nonzero()


@pytest.mark.parametrize("backend", ["reference", "compact"])
@torch.inference_mode()
def test_dynamic_rope_uneven_chunks_and_boundaries(backend):
    m = _model(sequence_len=170, qsa_attention_backend=backend, qsa_dynamic_rope=True).eval()
    assert m.cos.size(1) == 128 and m.rotary_capacity == 1700
    ref = _model(sequence_len=170).eval()
    x = torch.randint(32, (2, 165))
    cache = _cache(m)
    actual = torch.cat([m(part, kv_cache=cache) for part in x.split([1, 2, 1, 123, 6, 32], 1)], 1)
    torch.testing.assert_close(actual, ref(x), atol=1e-6, rtol=1e-4)
    assert m.cos.size(1) == 256
    torch.testing.assert_close(m.cos, ref.cos[:, :256], atol=0, rtol=0)
    with pytest.raises(ValueError, match="limit"):
        m.grow_rotary_cache(1701)
    assert qsa_execution(m) == {"3": backend}


@pytest.mark.parametrize("backend", ["compact", "triton", "triton-block"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("reference_graph", [False, True])
def test_full_qsa_model(monkeypatch, backend, dtype, reference_graph):
    cuda = backend.startswith("triton")
    if cuda and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8):
        pytest.skip("Requires SM80+")
    device = "cuda" if cuda else "cpu"
    options = dict(compute_dtype=dtype, text_profile="qwen4" if reference_graph else "native",
                   attention_layout="grouped-qsa" if reference_graph else "standard",
                   qsa_reference_graph=reference_graph, n_kv_head=2, n_embd=64, qsa_budget=12)
    ref = _model(device, **options, qsa_attention_backend="reference")
    fast = _model(device, **options, qsa_attention_backend=backend, qsa_paged_cache=True,
                  qsa_index_backend="triton" if cuda else "tiled", qsa_index_tile=16,
                  qsa_selected_backward=True, qsa_compact_indices=True,
                  qsa_index_reuse=True, qsa_streaming_topk=True)
    fast.load_state_dict(ref.state_dict())
    x = torch.randint(32, (2, 67), device=device)
    pos = torch.arange(67, device=device)
    docs = ((pos >= 7) & (pos < 29)).long().expand(2, -1)
    kw = dict(document_ids=docs)
    tol = dict(atol=2e-5, rtol=1e-4) if dtype == "float32" else dict(atol=2e-3, rtol=.03)
    y = ref(x, **kw)
    loss = ref(x, targets=x, **kw)
    loss.backward()

    def no_dense(*args):
        pytest.fail("Compact QSA allocated a dense document mask")

    monkeypatch.setattr("nanochat.gpt.packed_document_attention_masks", no_dense)
    actual = fast(x, **kw)
    actual_loss = fast(x, targets=x, **kw)
    actual_loss.backward()
    assert qsa_execution(fast) == {"3": backend}
    torch.testing.assert_close(actual, y, **tol)
    torch.testing.assert_close(actual_loss, loss, **tol)
    for (name, p), (_, r) in zip(fast.named_parameters(), ref.named_parameters(), strict=True):
        if r.grad is None:
            assert p.grad is None, name
        else:
            assert p.grad.isfinite().all(), name
            torch.testing.assert_close(p.grad, r.grad, **tol, msg=lambda s: name + " " + s)
    idx = fast.transformer.h[3].attn.index_q.weight
    assert (idx.grad is None) if reference_graph else idx.grad.count_nonzero() > 0
    with torch.inference_mode():
        fast.eval()
        perturbed = x.clone()
        perturbed[:, :7] = 1
        perturbed[:, 48:] = 2
        torch.testing.assert_close(fast(perturbed, **kw)[:, 7:48], actual[:, 7:48], atol=0, rtol=0)
        split = x.split([1, 5, 58, 1, 2], 1)
        a, b = _cache(fast), _cache(ref)
        ref.eval()
        for part in split:
            cached = fast(part, kv_cache=a)
            torch.testing.assert_close(cached, ref(part, kv_cache=b), **tol)
