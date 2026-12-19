import torch
from nanochat.gpt import GPT, GPTConfig
from nanochat.engine import KVCache
from nanochat.model_config import bind_model_config, parse_model_config


def test_optional_bigram():
    plain = GPTConfig(sequence_len=16, n_layer=2, n_embd=32, n_head=4, n_kv_head=4,
                      vocab_size=32, compute_dtype="float32")
    assert "ngram_buckets" not in bind_model_config(plain)["model_config"]
    assert GPT(plain).ngram is None
    cfg = GPTConfig(**{**vars(plain), "ngram_buckets": 37, "residual_span": 2, "gated_residual": True})
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    m = GPT(cfg)
    m.init_weights()
    m.configure_attention_backend("cpu", "auto")
    m.num_scaling_params()
    m.setup_optimizer()
    x = torch.randint(32, (2, 10))
    m(x, targets=x).backward()
    assert m.ngram.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(m.ngram.weight)
    with torch.no_grad():
        cache = KVCache(2, 4, 10, 8, 2, "cpu", torch.float32)
        parts = [m(z, kv_cache=cache) for z in x.split([3, 6, 1], 1)]
        torch.testing.assert_close(torch.cat(parts, 1), m(x), atol=1e-6, rtol=1e-4)
        cache.reset()
        assert cache.prev_token is None
        source = KVCache(1, 4, 10, 8, 2, "cpu", torch.float32)
        m(x[:1, :5], kv_cache=source)
        cache.prefill(source)
        joined = torch.cat((x[:1, :5].expand(2, -1), x[:, 5:]), 1)
        torch.testing.assert_close(m(x[:, 5:], kv_cache=cache), m(joined)[:, 5:], atol=1e-6, rtol=1e-4)
        docs = torch.arange(10).expand(2, -1) // 5
        y = x.clone()
        y[:, :5] = 0
        torch.testing.assert_close(m(x, document_ids=docs)[:, 5:], m(y, document_ids=docs)[:, 5:])
