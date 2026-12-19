import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.mla import MultiHeadLatentAttention
from nanochat.model_config import bind_model_config, parse_model_config
from scripts.training_cli import base_parser


def test_mla_training_and_cached_decode():
    assert base_parser().parse_args(["--attention", "mla"]).attention == "mla"
    config = GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=4,
                       n_kv_head=4, n_embd=32, use_mla=True, compute_dtype="float32")
    assert parse_model_config(bind_model_config(config), require_digest=True) == config
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        assert isinstance(block.attn, MultiHeadLatentAttention)
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.1)
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    model(tokens, targets=tokens).backward()
    for param in model.transformer.h[0].attn.parameters():
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    model.eval()
    cache = KVCache(1, 4, 8, 8, 2, "cpu", torch.float32)
    with torch.no_grad():
        expected = model(tokens)
        first = model(tokens[:, :3], kv_cache=cache)
        last = model(tokens[:, 3:], kv_cache=cache)
        torch.testing.assert_close(torch.cat((first, last), dim=1), expected, atol=1e-6, rtol=1e-4)
