"""Sparse SFT projection must preserve the dense training objective."""

import pytest
import torch

import nanochat.gpt as gpt_module
from nanochat.gpt import GPT, GPTConfig


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(gpt_module, "COMPUTE_DTYPE", torch.float32)
    torch.manual_seed(724)
    model = GPT(GPTConfig(
        sequence_len=8, vocab_size=32, n_layer=2, n_head=1,
        n_kv_head=1, n_embd=32, window_pattern="L",
        smear=True, backout=True, residual_lambda=True,
    ))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    return model


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_sparse_projection_matches_dense_loss_and_gradients(model, reduction):
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    targets = torch.tensor([[-1, 2, -1, 4, -1, 6], [-1, 8, -1, -1, -1, -1]])

    dense = model(inputs, targets, loss_reduction=reduction)
    dense.sum().backward()
    dense_grads = {name: param.grad.clone() for name, param in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    sparse = model(inputs, targets, loss_reduction=reduction, sparse_lm_head_capacity=5)
    sparse.sum().backward()
    assert sparse.shape == dense.shape
    torch.testing.assert_close(sparse, dense, atol=1e-5, rtol=1e-5)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, dense_grads[name], atol=1e-5, rtol=1e-5)


def test_sparse_projection_falls_back_when_capacity_is_too_small(model):
    inputs = torch.tensor([[1, 2, 3, 4]])
    targets = torch.tensor([[1, 2, 3, -1]])
    dense = model(inputs, targets, loss_reduction="sum")
    fallback = model(inputs, targets, loss_reduction="sum", sparse_lm_head_capacity=2)
    torch.testing.assert_close(fallback, dense, atol=0, rtol=0)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("capacity", [None, 2, 4])
def test_all_masked_window_has_zero_loss_and_connected_gradients(model, reduction, capacity):
    inputs = torch.tensor([[1, 2, 3, 4]])
    targets = torch.full_like(inputs, -1)
    loss = model(inputs, targets, loss_reduction=reduction, sparse_lm_head_capacity=capacity)
    assert torch.isfinite(loss).all()
    assert (loss == 0).all()
    loss.sum().backward()
    assert model.lm_head.weight.grad is not None
    assert torch.isfinite(model.lm_head.weight.grad).all()
    assert (model.lm_head.weight.grad == 0).all()


def test_sparse_projection_rejects_invalid_capacity(model):
    inputs = torch.tensor([[1, 2, 3, 4]])
    with pytest.raises(ValueError, match="positive integer"):
        model(inputs, inputs, sparse_lm_head_capacity=0)


@pytest.mark.usefixtures("fresh_compilation_cache")
@pytest.mark.parametrize("verified", [False, True])
def test_sparse_projection_compiles_without_graph_break(model, verified):
    inputs = torch.tensor([[1, 2, 3, 4]])
    documents = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    targets_examples = [
        torch.tensor([[-1, 2, -1, 4]]),  # sparse branch
        torch.tensor([[-1, -1, -1, -1]]),  # all ignored
    ]
    if not verified:
        targets_examples.append(torch.tensor([[1, 2, 3, -1]]))  # dense fallback
    for targets in targets_examples:
        expected = model(inputs, targets, document_ids=documents)
        actual = compiled(inputs, targets, sparse_lm_head_capacity=2,
                          sparse_lm_head_targets_verified=verified,
                          document_ids=documents)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        assert model.lm_head.weight.grad is not None
        assert torch.isfinite(model.lm_head.weight.grad).all()
        model.zero_grad(set_to_none=True)
