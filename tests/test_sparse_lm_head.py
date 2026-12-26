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


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("capacity,empty", [(5, False), (5, True), (2, False)])
def test_sparse_chunking_limits_head_rows_and_replays_gradients(model, reduction, capacity, empty):
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    y = torch.full_like(x, -1) if empty else torch.tensor([[-1, 3, 4, -1, 6, -1, 8]])
    dense = model(x, y, loss_reduction=reduction)
    dense.sum().backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    model.loss_chunk_size = model.sparse_loss_chunk_size = 2
    widths = []
    model.lm_head.register_forward_pre_hook(lambda _, xs: widths.append(xs[0].shape[-2]))
    loss = model(x, y, loss_reduction=reduction, sparse_lm_head_capacity=capacity,
                 sparse_lm_head_targets_verified=capacity == 5)
    # A full window with insufficient capacity still goes through chunked dense CE.
    expected = [2, 2, 1] if capacity == 5 else [2, 2, 2, 1]
    assert widths == expected
    torch.testing.assert_close(loss, dense, rtol=1e-5, atol=1e-5)
    loss.sum().backward()
    assert max(widths) == 2 and len(widths) > len(expected)
    for p, grad in zip(model.parameters(), grads, strict=True):
        torch.testing.assert_close(p.grad, grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("key", ["sparse_loss_chunk_size", "rlvr_loss_chunk_size"])
def test_legacy_projection_chunk_settings_keep_their_original_path(key):
    from nanochat.training_routes.recompute import effective_projection_chunk

    assert effective_projection_chunk(3, None, key) == 3
    with pytest.raises(ValueError, match=f"Resume contract differs for {key}"):
        effective_projection_chunk(3, {"loss_chunk_size": 3}, key)
    assert effective_projection_chunk(0, {key: 0}, key) == 0
    assert effective_projection_chunk(0, {}, key) == 0
    assert effective_projection_chunk(3, {key: 3}, key) == 3
    for previous in (0, True, "3", -1, 4):
        with pytest.raises(ValueError, match=key):
            effective_projection_chunk(3, {key: previous}, key)


@pytest.mark.parametrize("verified,chunk", [(False, 0), (True, 0), (True, 1)])
def test_sparse_projection_compiles_without_graph_break(model, verified, chunk):
    model.sparse_loss_chunk_size = chunk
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
        expected = model(inputs, targets, document_ids=documents, reset_document_positions=True)
        actual = compiled(inputs, targets, sparse_lm_head_capacity=2,
                          sparse_lm_head_targets_verified=verified,
                          document_ids=documents, reset_document_positions=True)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        assert model.lm_head.weight.grad is not None
        assert torch.isfinite(model.lm_head.weight.grad).all()
        model.zero_grad(set_to_none=True)
