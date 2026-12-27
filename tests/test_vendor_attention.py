import pytest
import torch

from nanochat.attention import BUDGETED, VARIANTS, VENDORS
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from scripts.training_cli import base_parser


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_vendor_attention(name, dtype, monkeypatch):
    torch.manual_seed(21)
    args = base_parser().parse_args(["--attention", name])
    assert VENDORS[name]
    config = GPTConfig(sequence_len=32, vocab_size=32, n_layer=4, n_embd=32,
                       n_head=4, n_kv_head=4, compute_dtype=dtype,
                       attention_variant=args.attention, sparse_budget=2 if name in BUDGETED else 128)
    assert parse_model_config(bind_model_config(config), require_digest=True) == config
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "auto")
    for layer in model.transformer.h:
        torch.nn.init.normal_(layer.attn.c_proj.weight, std=0.1)
    ids = torch.randint(32, (2, 29))
    model(ids, targets=ids).backward()
    for layer in model.transformer.h:
        for key, p in layer.attn.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all(), key
    model.eval()
    with torch.no_grad():
        cache = KVCache(2, 4, 32, 8, 4, "cpu", model.compute_dtype)
        parts = [model(chunk, kv_cache=cache) for chunk in ids.split([5, 11, 12, 1], 1)]
        torch.testing.assert_close(torch.cat(parts, 1), model(ids), atol=1e-6, rtol=1e-4)
        docs = (torch.arange(29) >= 5).long().expand(2, -1)
        packed = model(ids, document_ids=docs)
        with monkeypatch.context() as positions:
            positions.setattr(model, "cos", model.cos[:, 5:])
            positions.setattr(model, "sin", model.sin[:, 5:])
            separate = model(ids[:, 5:])
        torch.testing.assert_close(packed[:, 5:], separate, atol=1e-6, rtol=1e-4)


@torch.no_grad()
def test_csa2_groups_and_reuse():
    model = GPT(GPTConfig(n_layer=3, n_head=4, n_kv_head=4, n_embd=32, vocab_size=32,
                          attention_variant="csa2", compute_dtype="float32", sparse_budget=2))
    model.init_weights()
    shared = {}
    x = torch.randn(1, 27, 32)
    masks = []
    for layer in model.transformer.h:
        layer.attn(x, (model.cos[:, :27], model.sin[:, :27]), (-1, 0), None, shared=shared)
        masks.append(shared["mask"])
    assert masks[1] is masks[2]
    assert shared["candidates"][0, -1].sum() == 4
    assert masks[0][0, -1, :27].isfinite().sum() == 2
    assert masks[0][0, -1, 27:].isfinite().nonzero().flatten().tolist() == list(range(20, 27))
    assert not (masks[1][..., :27].isfinite() & ~shared["candidates"]).any()
