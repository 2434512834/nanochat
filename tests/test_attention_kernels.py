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

@cuda
@pytest.mark.parametrize("length", [512, 2048])
def test_continuous_qsa_preserves_visible_tokens(length):
    from nanochat.attention.qsa import QwenSparseAttention

    torch.manual_seed(81)
    cfg = GPTConfig(n_embd=512, n_head=8, n_kv_head=8, qsa_budget=64)
    layer = QwenSparseAttention(cfg, 3).cuda()
    layer.full_sequence_backend = "fla"
    q = torch.randn(2, length, 4, 64, device="cuda", dtype=torch.bfloat16)
    # The reference pool uses BF16 atomic sums. These exact quarter-increments
    # isolate mask equivalence from run-to-run changes in the reference itself.
    k = torch.randint(-8, 9, (2, length, 64), device="cuda").to(torch.bfloat16)
    # Include tied scores and the unfinished suffix within each four-token group.
    q[:, ::9] = 0
    angles = torch.randn(2, length, 1, 32, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        full = layer._mask(q, k, angles.cos(), angles.sin(), None)
        compact = layer._mask(q, k, angles.cos(), angles.sin(), None, compact=True)
        visible = []
        for ids, bias in compact:
            counts = torch.zeros((*ids.shape[:2], length), device="cuda", dtype=torch.int32)
            visible.append(counts.scatter_add_(-1, ids, bias.isfinite().int()) > 0)
    torch.testing.assert_close(full.isfinite(), torch.cat(visible, dim=1))

@cuda
def test_ada_stable_selection():
    from nanochat.attention.ada_train import stable_topk
    for length in (512, 513):
        scores = torch.randn(2, 128, length, device="cuda").round()
        scores[:, ::2] = -torch.inf
        scores[:, 1, :5] = torch.nan
        scores[:, 3, 0] = -0.
        for count in (64, 128):
            ref = scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
            torch.testing.assert_close(stable_topk(scores, count), ref)


@cuda
def test_selected_bias_backward():
    from nanochat.attention.ada_train import SelectedBiasGradient

    torch.manual_seed(19)
    t, count = 256, 64
    q, k, v = [torch.randn(2, t, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for _ in range(3)]
    scores = torch.randn(2, t, t, device="cuda").masked_fill(
        torch.ones(t, t, device="cuda", dtype=torch.bool).triu(1), -torch.inf)
    vals, ids = scores.topk(count)
    bias = torch.zeros_like(vals, dtype=q.dtype).masked_fill(~vals.isfinite(), -torch.inf).requires_grad_()
    seed = torch.randn_like(q)
    result = []
    for fast in (False, True):
        mask = q.new_full((2, t, t), -torch.inf).scatter(-1, ids, bias.detach() if fast else bias)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=mask[:, None]).transpose(1, 2)
        if fast:
            y = SelectedBiasGradient.apply(y, q, k, v, ids, bias)
        result.append((y, *torch.autograd.grad(y, (q, k, v, bias), seed)))
    for a, b in zip(*result):
        assert (a.float() - b.float()).norm() / a.float().norm() < .01
