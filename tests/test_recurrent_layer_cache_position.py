import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig


@pytest.mark.parametrize("variant", ["gdn", "gdp", "kda"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@torch.no_grad()
def test_direct_recurrent_layer_append_uses_cache_cursor(variant, device):
    device = torch.device(device)
    torch.manual_seed(942)
    config = GPTConfig(sequence_len=32, vocab_size=64, n_layer=1, n_embd=32, n_head=2,
                       n_kv_head=2, compute_dtype="float32", attention_variant=variant)
    with torch.device(device):
        model = GPT(config).eval()
        model.init_weights()
        attention = model.transformer.h[0].attn
        attention.c_proj.weight.normal_(std=.1)
    model.configure_attention_backend(device, "sdpa")
    cache = KVCache(2, 2, 32, 16, 1, device, torch.float32, **model.kv_cache_options())
    model(torch.randint(64, (2, 10), device=device), kv_cache=cache)
    pos = cache.get_pos()
    committed = cache.hybrid[0]

    x = torch.randn(2, 1, 32, device=device)
    rope = model.cos[:, pos:pos+1], model.sin[:, pos:pos+1]
    expected = attention(x, rope, (32, 0), cache, _validated_pos=pos)
    expected_pending = cache.pending_hybrid[0]
    actual = attention(x, rope, (32, 0), cache)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for result, reference in zip(cache.pending_hybrid[0], expected_pending):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
    assert cache.get_pos() == pos and cache.hybrid[0] is committed
