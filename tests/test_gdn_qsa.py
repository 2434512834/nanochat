import pytest
import torch

from nanochat.engine import KVCache
from nanochat.attention.gdn import GatedDeltaNet
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.attention.qsa import QwenSparseAttention
from scripts.training_cli import base_parser


def make_model(dtype="float32"):
    torch.manual_seed(42)
    args = base_parser().parse_args(["--attention", "gdn+qsa", "--qsa-budget", "4"])
    cfg = GPTConfig(sequence_len=80, vocab_size=32, n_layer=4, n_embd=32, n_head=4,
                    n_kv_head=4, qsa_budget=args.qsa_budget, compute_dtype=dtype)
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "auto")
    for layer in model.transformer.h:
        torch.nn.init.normal_(layer.attn.c_proj.weight, std=0.1)
    return model


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_hybrid_train(dtype):
    model = make_model(dtype)
    layers = model.transformer.h
    assert [type(block.attn) for block in layers] == [GatedDeltaNet] * 3 + [QwenSparseAttention]
    x = torch.randint(32, (2, 67))
    model(x, targets=x).backward()
    for param in (layers[0].attn.rates.weight, layers[0].attn.taps, layers[3].attn.index_q.weight):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0


@pytest.mark.parametrize("compact", [False, True])
@torch.no_grad()
def test_cache(compact):
    model = make_model().eval()
    ids = torch.randint(32, (1, 17))
    layers = model.kv_cache_layers() if compact else None
    cache = KVCache(1, 4, 24, 8, 4, "cpu", torch.float32, kv_layers=layers)
    assert cache.k_cache.shape[0] == (1 if compact else 4)
    parts = [model(chunk, kv_cache=cache) for chunk in ids.split([2, 4, 7, 3, 1], 1)]
    torch.testing.assert_close(torch.cat(parts, 1), model(ids), atol=1e-6, rtol=1e-4)
    other = KVCache(2, 4, 24, 8, 4, "cpu", torch.float32, kv_layers=layers)
    other.prefill(cache)
    extra = torch.tensor([[3], [7]])
    expected = model(torch.cat((ids.expand(2, -1), extra), 1))[:, -1:]
    torch.testing.assert_close(model(extra, kv_cache=other), expected, atol=1e-6, rtol=1e-4)
    cache.reset()
    assert not cache.hybrid


@torch.no_grad()
def test_packed_documents():
    model = make_model().eval()
    ids = torch.randint(32, (2, 19))
    docs = (torch.arange(19) >= 5).long().expand(2, -1)
    packed = model(ids, document_ids=docs, reset_document_positions=True)
    torch.testing.assert_close(packed[:, 5:], model(ids[:, 5:]), atol=1e-6, rtol=1e-4)


def test_group_budget_and_tail():
    model = make_model()
    layer = model.transformer.h[3].attn
    mask = layer._mask(torch.zeros(1, 11, 4, 8), torch.zeros(1, 11, 8),
                       model.cos[:, :11], model.sin[:, :11], None)
    assert mask.isfinite()[0, -1].nonzero().flatten().tolist() == [0, 1, 2, 3, 8, 9, 10]
    with pytest.raises(ValueError, match="multiple"):
        GPT(GPTConfig(qsa_budget=7))
