"""Repeated CUDA token IDs must accumulate exactly like the native embedding."""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compiled_fp16_token_gradient_replay():
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(82)
        model = GPT(GPTConfig(n_layer=1, n_embd=64, n_head=1, n_kv_head=1, vocab_size=320,
                              sequence_len=8, compute_dtype="float16")).cuda().train()
        table = model.transformer.wte
        ids = torch.full((1, 8), 17, device="cuda")
        scale = torch.logspace(-4, 4, steps=8, device="cuda")[None, :, None]
        grad = (torch.randn(1, 8, 64, device="cuda") * scale).half()
        assert grad.isfinite().all()
        compiled = torch.compile(lambda x: table(x).half(), fullgraph=True, dynamic=False)
        for tokens in (ids, ids % torch.arange(1, 9, device="cuda"), torch.arange(8, device="cuda")[None]):
            expected = torch.autograd.grad(table(tokens).half(), table.weight, grad)[0]
            for _ in range(32):
                actual = torch.autograd.grad(compiled(tokens), table.weight, grad)[0]
                assert torch.equal(actual, expected)
