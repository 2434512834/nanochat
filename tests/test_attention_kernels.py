"""Numerical guards for optimized whole-sequence kernels."""
import pytest
import torch
from torch.nn import functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.attention.dsa import DeepSeekSparseAttention


@pytest.mark.parametrize("name", ["csa2", "gdn+qsa"])
@pytest.mark.parametrize("length", [72, 73])
def test_full_unpacked(name, length):
    torch.manual_seed(7)
    model = GPT(GPTConfig(n_layer=4, n_embd=32, n_head=4, n_kv_head=4, vocab_size=64,
                          sequence_len=80, compute_dtype="float32",
                          qsa_budget=8 if name == "gdn+qsa" else None,
                          attention_variant="csa2" if name == "csa2" else None))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    ids = torch.randint(64, (2, length))
    for layer in model.transformer.h:
        layer.attn.full_sequence_backend = "torch"
        torch.nn.init.normal_(layer.attn.c_proj.weight, std=.1)

    def evaluate(fast):
        for layer in model.transformer.h:
            layer.attn.fast_full = fast
        model.zero_grad(set_to_none=True)
        logits = model(ids)
        logits.square().sum().backward()
        return logits.detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    for ref, actual in zip(evaluate(False), evaluate(True)):
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-4)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


@cuda
@pytest.mark.parametrize("length,k", [(135, 32), (512, 64), (2048, 128)])
def test_selector(length, k):
    torch.manual_seed(17)
    layer = DeepSeekSparseAttention(GPTConfig(n_embd=512, n_head=8, n_kv_head=8, dsa_top_k=k), 0)
    inputs = [torch.randn(2, length, *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
              for shape in [(4, 32), (32,), (4,)]]
    mask = torch.ones(2, length, length, device="cuda", dtype=torch.bool).tril()
    mask[1, 41:, :41] = False
    with torch.no_grad():
        inputs[2][:, 5:15].zero_()
    ids, ref = layer._select(*inputs, mask)
    layer.full_sequence_backend = "torch"
    actual_ids, actual = layer._select(*inputs, mask)
    torch.testing.assert_close(actual_ids, ids)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    seed = torch.randn_like(ref) * ref.isfinite()
    for a, r in zip(torch.autograd.grad(actual, inputs, seed), torch.autograd.grad(ref, inputs, seed)):
        assert (a-r).float().norm() / r.float().norm() < .012


@cuda
@pytest.mark.parametrize("count", [64, 71])
def test_indexed_mqa(count):
    from nanochat.attention.sparse_cuda import IndexedMQA
    torch.manual_seed(45)
    b, t, h, d = 2, 145, 8, 64
    q, k, v = [torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for shape in [(b,t,h,d), (b,t,d), (b,t,d)]]
    ids = torch.randint(t, (b,t,count), device="cuda")
    bias = torch.zeros_like(ids, dtype=q.dtype)
    bias[:, :, -5:] = -torch.inf
    bias.requires_grad_()
    rows = torch.arange(b, device="cuda")[:, None, None]
    ref = F.scaled_dot_product_attention(q, k[rows, ids], v[rows, ids], attn_mask=bias[:, :, None])
    actual = IndexedMQA.apply(q, k, v, ids, bias)
    seed = torch.randn_like(ref)
    inputs = q, k, v, bias
    grads = torch.autograd.grad(actual, inputs, seed)
    expected = torch.autograd.grad(ref, inputs, seed)
    for a, r in zip((actual, *grads), (ref, *expected)):
        assert (a-r).float().norm() / r.float().norm() < .02
