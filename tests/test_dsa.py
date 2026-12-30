from dataclasses import replace

import pytest
import torch

from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig, CausalSelfAttention
from nanochat.mla import MultiHeadLatentAttention
from nanochat.model_config import bind_model_config, parse_model_config
from scripts.training_cli import base_parser


def make_model(top_k=2):
    torch.manual_seed(12)
    cfg = GPTConfig(sequence_len=80, vocab_size=32, n_layer=2, n_head=4, n_kv_head=4,
                    n_embd=32, dsa_top_k=top_k, compute_dtype="float32")
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "auto")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.1)
    return model


def test_dsa_training():
    args = base_parser().parse_args(["--attention", "dsa", "--dsa-top-k", "2"])
    model = make_model(args.dsa_top_k)
    layer = model.transformer.h[0].attn
    assert isinstance(layer, DeepSeekSparseAttention)
    assert not isinstance(layer, MultiHeadLatentAttention)
    assert not model.config.use_mla
    ids = torch.randint(32, (2, 70))
    model(ids, targets=ids).backward()
    for proj in (layer.index_q, layer.index_k, layer.index_weight, layer.c_q, layer.c_k, layer.c_v):
        grad = proj.weight.grad
        assert grad.isfinite().all() and grad.abs().sum() > 0
    with pytest.raises(ValueError, match="DSA"):
        bind_model_config(replace(model.config, n_kv_head=2))


@torch.no_grad()
def test_dsa_cache_and_documents():
    model = make_model().eval()
    ids = torch.randint(32, (2, 10))
    cache = KVCache(2, 4, 10, 8, 2, "cpu", torch.float32)
    parts = [model(part, kv_cache=cache) for part in ids.split([4, 5, 1], 1)]
    torch.testing.assert_close(torch.cat(parts, 1), model(ids), atol=1e-6, rtol=1e-4)
    docs = torch.arange(10).expand(2, -1) // 5
    altered = ids.clone()
    altered[:, :5] = 0
    torch.testing.assert_close(model(ids, document_ids=docs)[:, 5:],
                               model(altered, document_ids=docs)[:, 5:])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_isolated_sft_matches_standalone_logits_gradients_and_update(device, monkeypatch):
    model = make_model().to(device)
    model.configure_attention_backend(device, "sdpa")
    with torch.no_grad():
        model.smear_lambda.fill_(0.8)
    initial = {k: v.clone() for k, v in model.state_dict().items()}

    def run(prefix):
        model.load_state_dict(initial)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        optimizer.zero_grad(set_to_none=True)
        tokens = torch.tensor([prefix + [0, 6, 7, 8]], device=device)
        docs = torch.tensor([[0] * len(prefix) + [1] * 4], device=device)
        targets = torch.tensor([[-1] * len(prefix) + [-1, -1, 8, 9]], device=device)
        args = dict(document_ids=docs)
        logits = model(tokens, **args)[:, -4:].detach()
        loss = model(tokens, targets, **args)
        loss.backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        assert norm > 0 and loss.isfinite()
        optimizer.step()
        updates = {k: p.detach() - initial[k] for k, p in model.named_parameters()}
        assert updates["lm_head.weight"].abs().sum() > 0
        return logits, loss.detach(), grads, updates

    with monkeypatch.context() as positions:
        positions.setitem(model._buffers, "cos", model.cos[:, 4:])
        positions.setitem(model._buffers, "sin", model.sin[:, 4:])
        expected = run([])
    for prefix in ([0, 3, 4, 5], [0, 12, 13, 14]):
        torch.testing.assert_close(run(prefix), expected, atol=1e-6, rtol=1e-6)


@torch.no_grad()
def test_index_selects_two_highest_visible_keys():
    layer = make_model(2).transformer.h[0].attn
    q = torch.zeros(1, 1, 4, 8)
    k = torch.zeros(1, 4, 4, 8)
    v = torch.arange(4.0).view(1, 4, 1, 1).expand_as(k)
    ik = torch.tensor([1., 4., 3., 9.]).view(1, 4, 1).expand(1, 4, 8)
    visible = torch.tensor([[True, True, True, False]])
    selected = layer._select(torch.ones_like(q), ik, torch.ones(1, 1, 4), visible)
    result = layer._gather(q, k, v, *selected)
    torch.testing.assert_close(result, torch.full_like(q, 1.5))


def test_reject_combined_mla_dsa_checkpoint():
    document = bind_model_config(GPTConfig(dsa_top_k=2))
    document["model_config"]["use_mla"] = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_model_config(document)


@torch.no_grad()
def test_full_selection_matches_dense_projection():
    model = make_model(16).eval()
    sparse = model.transformer.h[0].attn
    dense = CausalSelfAttention(replace(model.config, dsa_top_k=None), 0)
    dense.load_state_dict(sparse.state_dict(), strict=False)
    x = torch.randn(2, 10, 32)
    rope = (model.cos[:, :10], model.sin[:, :10])
    for window in ((-1, 0), (3, 0)):
        torch.testing.assert_close(sparse(x, rope, window, None), dense(x, rope, window, None),
                                   atol=1e-6, rtol=1e-4)
