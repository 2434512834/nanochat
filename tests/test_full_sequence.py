"""Whole-sequence execution must preserve attention and gradient paths."""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from scripts.training_cli import base_parser


def test_gdn_packing_uses_segment_boundaries(monkeypatch):
    config = GPTConfig(sequence_len=128, vocab_size=64, n_embd=64, n_layer=1,
                       n_head=1, n_kv_head=1, attention_variant="gdn", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    torch.nn.init.normal_(model.transformer.h[0].attn.c_proj.weight, std=0.05)
    ids = torch.randint(64, (1, 128))
    documents = torch.arange(128).div(64, rounding_mode="floor")[None, :]

    def no_dense(*args):
        pytest.fail("GDN packed documents must use segment boundaries")

    monkeypatch.setattr("nanochat.gpt.packed_document_attention_masks", no_dense)
    changed = ids.clone()
    changed[:, :64] = (changed[:, :64] + 1) % 64
    original = model(ids, document_ids=documents)
    actual = model(changed, document_ids=documents)
    torch.testing.assert_close(original[:, 64:], actual[:, 64:])
    actual.square().mean().backward()


def test_long_packed_dense_mask_is_rejected_before_allocation():
    from nanochat.flash_attention import packed_document_attention_masks

    positions = torch.arange(8193)
    with pytest.raises(ValueError, match="require a backend that supports compact boundaries"):
        packed_document_attention_masks(positions, torch.zeros((1, len(positions)), dtype=torch.bool), [(-1, 0)])


@pytest.mark.parametrize("variant", ["gdn+qsa", "kda+dsa", "gdp", "gdp+sparse-mqa", "dsa",
                                     "gated-dsa+indexcache", "csa2"])
def test_full_sequence(variant):
    args = base_parser().parse_args(["--attention", variant, "--full-sequence-backend", "torch"])
    torch.manual_seed(35)
    cfg = GPTConfig(sequence_len=80, vocab_size=64, n_embd=32, n_layer=4, n_head=4, n_kv_head=4,
                    qsa_budget=4 if variant == "gdn+qsa" else None,
                    dsa_top_k=4 if variant == "dsa" else None,
                    attention_variant=None if variant in ("gdn+qsa", "dsa") else variant,
                    sparse_budget=4 if variant in ("kda+dsa", "gdp+sparse-mqa", "gated-dsa+indexcache", "csa2") else 128,
                    compute_dtype="float32")
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for layer in model.transformer.h:
        torch.nn.init.normal_(layer.attn.c_proj.weight, std=0.05)
    ids = torch.randint(64, (2, 73))
    docs = torch.arange(73).expand_as(ids) // 31

    def evaluate():
        model.zero_grad(set_to_none=True)
        output = model(ids, document_ids=docs)
        output.square().mean().backward()
        return output.detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    ref, grad = evaluate()
    for layer in model.transformer.h:
        layer.attn.full_sequence_backend = args.full_sequence_backend
    result, fast_grad = evaluate()
    torch.testing.assert_close(result, ref, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(fast_grad, grad, atol=1e-6, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("updates,channels,save_product", [(1, 1, False), (1, 64, False),
                                                          (3, 1, False), (3, 1, True)])
@pytest.mark.parametrize("packed", [False, True])
def test_fla_gradients(updates, channels, packed, save_product):
    pytest.importorskip("fla")
    from nanochat.attention.delta_chunk import chunk_delta
    from nanochat.attention.fla_train import fla_delta

    torch.manual_seed(21)
    c = 512 * (1 + 2 * updates)
    raw = torch.randn(2, 256, c, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    taps = torch.empty(c, 4, device="cuda").uniform_(-0.5, 0.5).requires_grad_()
    g = (-torch.rand(2, 256, 8, channels, device="cuda")).requires_grad_()
    beta = torch.rand(2, 256, updates, 8, device="cuda", requires_grad=True)
    keep = None
    if packed:
        keep = torch.ones(2, 256, device="cuda", dtype=torch.bool)
        keep[0, [13, 70, 166]] = False
        keep[1, [1, 109]] = False
    ref = chunk_delta(raw, g, beta, torch.zeros(2, 8, 64, 64, device="cuda"),
                      raw.new_zeros(2, 3, c), keep, taps)[0]
    got = fla_delta(raw, g, beta, taps, keep, save_product=save_product)
    seed = torch.randn_like(got)
    inputs = (raw, g, beta, taps)
    expected = torch.autograd.grad(ref, inputs, seed)
    actual = torch.autograd.grad(got, inputs, seed)
    for a, r in zip((got, *actual), (ref, *expected)):
        assert (a - r).float().norm() / r.float().norm() < 0.025
