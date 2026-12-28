"""Training, checkpoint identity and cached decoding for the scaled vendor profiles."""
import pytest
import torch

from nanochat.attention import attention_class
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config


@pytest.fixture
def strict_cache_matmul():
    # Checkpoint loads can enable TF32. This FP32 cache comparison must not
    # depend on which profile a previous test loaded.
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.usefixtures("strict_cache_matmul")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(("profile", "gated_streams"), [
    ("kimi-pro", False), ("qwen4", False), ("qwen4", True),
])
def test_text_profile(profile, gated_streams, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(123)
    options = (dict(attention_variant="kda+dsa", sparse_budget=4, ffn_activation="situ", n_layer=5)
               if profile == "kimi-pro" else dict(qsa_budget=8, qsa_index_dim=8, qsa_rope_dim=4,
                                                  ngram_buckets=37, mtp_attention=True, ffn_activation="swiglu"))
    cfg = GPTConfig(n_head=4, n_kv_head=4, n_embd=32, sequence_len=32, vocab_size=32,
                    compute_dtype="float32", experts=4, expert_top_k=2, shared_expert=True,
                    text_profile=profile, qwen_gated_streams=gated_streams,
                    attention_layout="grouped-qsa" if profile == "qwen4" else "standard",
                    attention_last_readout="readout" if profile == "kimi-pro" else "periodic",
                    **({"n_layer": 4} | options))
    binding = bind_model_config(cfg)
    if profile == "qwen4":
        assert binding["model_config"]["qwen_gated_streams"] is gated_streams
        incomplete = {**binding, "model_config": binding["model_config"].copy()}
        del incomplete["model_config"]["qwen_gated_streams"]
        with pytest.raises(ValueError, match="explicit qwen_gated_streams"):
            parse_model_config(incomplete, require_digest=True)
    assert parse_model_config(binding, require_digest=True) == cfg
    with torch.device("meta"):
        model = GPT(cfg)
    assert (model.stream_readout is not None) == gated_streams
    assert all((block.attn_stream is not None) == gated_streams for block in model.transformer.h)
    model.to_empty(device=device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    assert model.num_scaling_params()["total"] == sum(p.numel() for p in model.parameters())
    optimizer = model.setup_optimizer()
    for layer in model.transformer.h:
        torch.nn.init.normal_(layer.attn.c_proj.weight, std=0.04)
    ids = torch.randint(1, 32, (2, 23), device=device)
    opts = dict(mtp_depth=2, mtp_bos=0) if cfg.mtp_attention else {}
    loss = model(ids[:, :-1], targets=ids[:, 1:], loss_reduction="sum", **opts)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        full = model(ids)
        cache = KVCache(2, 4, 32, cfg.attention_head_dim, cfg.n_layer, device, torch.float32,
                        kv_layers=model.kv_cache_layers())
        parts = [model(chunk, kv_cache=cache) for chunk in ids.split([5, 8, 1, 9], 1)]
        torch.testing.assert_close(torch.cat(parts, 1), full, atol=2e-5, rtol=2e-4)
        docs = (torch.arange(23, device=device) >= 7).expand(2,-1).long()
        packed = model(ids, document_ids=docs)
        with monkeypatch.context() as positions:
            positions.setattr(model, "cos", model.cos[:, 7:])
            positions.setattr(model, "sin", model.sin[:, 7:])
            separate = model(ids[:, 7:])
        torch.testing.assert_close(packed[:, 7:], separate, atol=2e-5, rtol=2e-4)


def test_kimi_layer_layout():
    cfg = GPTConfig(text_profile="kimi-pro", attention_variant="kda+dsa",
                    attention_last_readout="readout", n_layer=93)
    sparse = [i + 1 for i in range(93) if attention_class(cfg,i).__name__ == "GatedDSA"]
    assert sparse == list(range(4, 93, 4)) + [93]


def test_situ_gate_and_shared_expert_width():
    from nanochat.gpt import MLP
    from nanochat.training_routes.experts import SparseExperts

    cfg = GPTConfig(n_embd=32, ffn_activation="situ", expert_hidden_dim=24,
                    experts=4, expert_top_k=2, shared_expert=True, text_profile="kimi-pro")
    moe = SparseExperts(cfg, MLP)
    assert moe.shared.c_fc.out_features == 2 * cfg.expert_hidden_dim
    x = torch.linspace(-100, 100, 21, requires_grad=True)
    v = x.detach().flip((0,)).requires_grad_()
    actual = moe.experts[0].gated_product(x, v)
    reference = 100 * torch.tanh(x / 4) * torch.sigmoid(x) * torch.tanh(v / 25)
    torch.testing.assert_close(actual, reference)
    jac = torch.autograd.grad(actual.sum(), (x, v))
    expected_jac = torch.autograd.grad(reference.sum(), (x, v))
    for grad, expected in zip(jac, expected_jac):
        torch.testing.assert_close(grad, expected)


def test_qwen_projection_geometry_and_ties():
    cfg = GPTConfig(n_embd=32, n_head=4, n_kv_head=2, n_layer=4,
                    qsa_budget=4, text_profile="qwen4", attention_layout="grouped-qsa", qsa_tie_policy="upstream")
    model = GPT(cfg)
    delta = model.transformer.h[0].attn
    sparse = model.transformer.h[-1].attn
    assert delta.dim == 8 and delta.heads == 8
    assert delta.qkv.weight.shape == (128, 32)
    assert sparse.c_q.weight.shape == (64, 32)
    assert sparse.c_k.weight.shape == (32, 32)
    query = torch.zeros(1, 1, 4, sparse.index_dim)
    keys = torch.ones(1, 7, sparse.index_dim)
    starts = torch.zeros(1, 1, dtype=torch.long)
    scores, choice = sparse._rank(query, keys, torch.arange(0, 28, 4)[None], starts, starts + 24)
    assert torch.equal(choice, scores.topk(1).indices)


@pytest.mark.parametrize("length", [8, 20])
def test_qwen_qsa_reference_graph_topk_gradient(length):
    """Both dense-mask and compact TopK paths follow the reference graph."""
    cfg = GPTConfig(n_embd=32, n_head=4, n_kv_head=2, n_layer=4,
                    sequence_len=32, qsa_budget=4, text_profile="qwen4", attention_layout="grouped-qsa", qsa_reference_graph=True)
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    sparse = attention_class(cfg, 3)(cfg, 3)
    x = torch.randn(2, length, 32, requires_grad=True)
    cos = x.new_ones(1, length, 1, cfg.attention_head_dim // 2)
    sin = torch.zeros_like(cos)
    sparse(x, (cos, sin), (-1, 0), None).square().sum().backward()
    assert sparse.c_q.weight.grad is not None
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name in ("index_q", "index_k"):
        assert getattr(sparse, name).weight.grad is None
    assert sparse.query_scale.grad is None
    assert sparse.key_scale.grad is None
