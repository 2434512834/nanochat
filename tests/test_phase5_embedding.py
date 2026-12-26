"""The rows used for physical alignment are outside the logical input vocabulary."""

import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.quantization import QuantizationConfig
from nanochat.quantization.linear import convert


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        net = GPT(GPTConfig(sequence_len=8, vocab_size=65, n_layer=1, n_head=2,
                            n_kv_head=1, n_embd=32, compute_dtype="float32"))
        net.init_weights()
        net.configure_attention_backend("cpu", "sdpa")
        return net


def test_reserved_embedding_rows_never_receive_input_gradients(model):
    labels = torch.tensor([[3, 4]])
    with pytest.raises(RuntimeError, match="vocabulary"):
        model(torch.tensor([[65, 127]]), labels).backward()
    assert all(p.grad is None for p in model.parameters())
    model(torch.tensor([[64, 64]]), labels).backward()
    grad = model.transformer.wte.weight.grad
    assert grad[64].count_nonzero() and not grad[65:].count_nonzero()


@pytest.mark.parametrize("packed", [False, True])
@torch.no_grad()
def test_reserved_input_never_advances_cache(model, packed):
    model.eval()
    if packed:
        convert(model, QuantizationConfig(enabled=True, method="rtn", target_modules=("transformer.wte",)))
    cache = KVCache(1, 1, 8, 16, 1, "cpu", torch.float32)
    model(torch.tensor([[0, 64]]), kv_cache=cache)
    with pytest.raises(RuntimeError, match="vocabulary"):
        model(torch.tensor([[65]]), kv_cache=cache)
    assert cache.get_pos() == 2
    logits = model(torch.tensor([[3]]), kv_cache=cache)
    torch.testing.assert_close(logits, model(torch.tensor([[0, 64, 3]]))[:, -1:])


@pytest.mark.parametrize("vocab", [64, 65])
@torch.no_grad()
def test_compiled_embedding_does_not_wrap_negative_ids(vocab):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        net = GPT(GPTConfig(sequence_len=8, vocab_size=vocab, n_layer=1, n_head=2,
                            n_kv_head=1, n_embd=32, compute_dtype="float32")).eval()
        net.init_weights()
        net.configure_attention_backend("cpu", "sdpa")
        compiled = torch.compile(net, backend="inductor", fullgraph=True)
        valid = torch.tensor([[0, vocab - 1]])
        torch.testing.assert_close(compiled(valid), net(valid))
        with pytest.raises(RuntimeError, match="vocabulary"):
            compiled(torch.tensor([[0, -1]]))
