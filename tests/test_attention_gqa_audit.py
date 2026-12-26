"""Regressions found during the GQA comparison."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig


def config(name, dtype="float32"):
    return GPTConfig(n_layer=4, n_head=4, n_kv_head=4, n_embd=64, sequence_len=32, vocab_size=64,
                     attention_variant=name, attention_block_size=4, short_window=3, compute_dtype=dtype)


@pytest.mark.parametrize("name", ["chunked+nope", "longformer"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("offset,size", [(5, 1), (6, 4), (8, 1), (11, 12), (31, 1)])
@torch.inference_mode()
def test_irrelevant_old_cache_is_never_read(name, dtype, offset, size):
    torch.manual_seed(33)
    cfg = config(name, dtype)
    model = GPT(cfg).eval()
    model.init_weights()
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.1)
    ids = torch.randint(64, (2, offset + size))
    cache = KVCache(2, 4, 32, 16, 4, "cpu", model.compute_dtype, **model.kv_cache_options())
    model(ids[:, :offset], kv_cache=cache, logits_mode="none")
    positions = torch.arange(32)
    if name == "longformer":
        expired = (positions < offset - cfg.short_window) & (positions != 0) & (positions != cfg.attention_block_size)
    else:
        expired = positions < (offset // cfg.attention_block_size) * cfg.attention_block_size
    assert expired.any()
    for i in range(4 if name == "longformer" else 3):
        keys, values = cache.get_layer_cache(i)
        keys[:, expired] = torch.nan
        values[:, expired] = torch.inf
    actual = model(ids[:, offset:], kv_cache=cache)
    assert torch.isfinite(actual).all() and cache.get_pos() == ids.size(1)
    torch.testing.assert_close(actual, model(ids)[:, offset:], atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("positive,negative", [(3.5, 3.5), (3.5, 3.4), (0., 3.5), (3.5, 0.)])
def test_large_differential_coefficients(positive, negative):
    torch.manual_seed(661)
    model = GPT(replace(config("differential"), attention_block_size=16))
    model.init_weights()
    attn = model.transformer.h[0].attn
    with torch.no_grad():
        attn.lambda_vectors[:2].fill_(positive)
        attn.lambda_vectors[2:].fill_(negative)
    q, k, v = (torch.randn(1, 7, 4, 16, requires_grad=True) for _ in range(3))
    mask = torch.ones(1, 7, 7, dtype=torch.bool).tril()
    actual = attn.attend(None, q, k, v, None, mask)
    with torch.no_grad():
        a, b, c, d = attn.lambda_vectors.double()
        weight = (a @ b).exp() - (c @ d).exp() + attn.lambda_init
        reads = []
        for i in (0, 1):
            scores = torch.einsum("bthd,bshd->bhts", q.double()[..., i::2], k.double()[..., i::2]) / (8 ** .5)
            probs = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
            reads.append(torch.einsum("bhts,bshd->bthd", probs, v.double()))
        expected = F.rms_norm(reads[0] - weight * reads[1], (16,), eps=1e-5) * (1 - attn.lambda_init)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-5, atol=1e-6)
    (actual * torch.randn_like(actual)).sum().backward()
    for t in (attn.lambda_vectors, q, k, v):
        assert torch.isfinite(t.grad).all()
