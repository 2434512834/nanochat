"""Distinguish the public Qwen4 forward graph from nanochat's QSA training proxy."""

import torch

from nanochat.attention.qsa import QwenSparseAttention
from nanochat.model_config import GPTConfig


def _qsa(reference_graph):
    config = GPTConfig(
        n_layer=4, n_embd=32, n_head=4, n_kv_head=2, sequence_len=16,
        text_profile="qwen4", attention_layout="grouped-qsa", qsa_budget=4, qsa_tie_policy="upstream",
        qsa_reference_graph=reference_graph,
    )
    return QwenSparseAttention(config, 3).eval()


def test_reference_topk_and_training_proxy_have_equal_values_but_different_indexer_gradients():
    torch.manual_seed(20261220)
    training = _qsa(False)
    reference = _qsa(True)
    reference.load_state_dict(training.state_dict(), strict=True)
    x = torch.randn(1, 8, 32)
    angles = torch.arange(8).float()[None, :, None, None] * 0.07
    cos, sin = angles.cos(), angles.sin()
    train_out = training(x, (cos, sin), (-1, 0), None)
    ref_out = reference(x, (cos, sin), (-1, 0), None)
    # Use the FP32 module tolerance fixed in docs/qwen4_text_graph_alignment.md.
    torch.testing.assert_close(train_out, ref_out, atol=1e-5, rtol=1e-4)

    # The default surrogate intentionally gives indexer parameters a gradient
    # from the language-model path. Public Transformers TopK returns integer
    # indices, so that path cannot carry an index-score gradient.
    train_grad = torch.autograd.grad(train_out.square().sum(), training.index_q.weight)[0]
    ref_grad = torch.autograd.grad(ref_out.square().sum(), reference.index_q.weight,
                                   allow_unused=True)[0]
    assert torch.isfinite(train_grad).all() and train_grad.abs().sum().item() > 0
    assert ref_grad is None

