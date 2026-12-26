"""Region identity must survive packing and define one globally weighted objective."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from eval.loss_eval import evaluate_sft_metrics
from nanochat.reasoning.protocol import REGION_IDS
from nanochat.supervised_loss import (
    coefficients_for_window, count_target_regions, regional_metrics, resolve_region_weights, sum_region_losses,
)
from scripts.chat_sft_core import ConversationPacker
from scripts.sft_admission import prepare_examples


I, G, R, A, E = (REGION_IDS[name] for name in ("ignore", "general", "reasoning", "answer", "end"))


def test_region_cache_packing_and_pending_state(tmp_path):
    rows = [([0, 3, 4, 5], [0, 0, 1, 1], [I, I, R, E], 0),
            ([0, 2, 6, 5], [0, 0, 1, 1], [I, I, A, E], 0),
            ([0, 7, 5], [0, 1, 1], [I, G, E], 0)]

    def open_packer(render):
        return ConversationPacker(rows, render, 0, row_capacity=7, batch_size=1, buffer_size=3)

    original = open_packer(lambda row: row)
    with pytest.raises(ValueError, match="region"):
        bad = open_packer(lambda row: (row[0], row[1], [G] * len(row[0]), 0))
        prepare_examples(bad, tmp_path, {"data": "bad"})

    store = prepare_examples(original, tmp_path, {"data": "regional"})
    try:
        original.prepared_examples = store
        first = next(original)
        assert first.region_ids == [[I, I, R, E, I, G, E]]
        assert first.masks[0][1:] == [int(region != I) for region in first.region_ids[0][1:]]
        state = original.state_dict()
        expected = next(original)
        assert expected.region_ids == [[I, I, A, E, I, I, I]]
    finally:
        store.close()

    resumed = open_packer(lambda _: pytest.fail("verified token cache must be reused"))
    reused = prepare_examples(resumed, tmp_path, {"data": "regional"})
    try:
        assert reused.reused
        resumed.prepared_examples = reused
        malformed = deepcopy(state)
        malformed["buffer"][0][4][2] = I
        with pytest.raises(ValueError, match="region"):
            resumed.load_state_dict(malformed)
        resumed.load_state_dict(state)
        assert next(resumed) == expected
    finally:
        reused.close()


def test_fixed_step_ranks_share_admission_after_epoch_reshuffle(tmp_path):
    dataset = list(range(7))
    def packer(rank, render):
        return ConversationPacker(dataset, render, 0, row_capacity=3, batch_size=1,
                                  rank=rank, world_size=2, repeat=True, buffer_size=2)

    rank0 = packer(0, lambda i: ([0, 1, i + 2], [0, 0, 1], [I, I, A], 0))
    store = prepare_examples(rank0, tmp_path, {"data": "regional"})
    store.close()
    rank1 = packer(1, lambda _: pytest.fail("rank must read the shared cache"))
    reused = prepare_examples(rank1, tmp_path, {"data": "regional"})
    try:
        assert reused.reused and reused.plan["accepted_examples"] == len(dataset)
        rank1.prepared_examples = reused
        outcomes = [next(rank1) for _ in range(8)]
        assert max(batch.epoch_ids[0] for batch in outcomes) >= 2
        assert all(batch.region_ids == [[I, I, A]] for batch in outcomes)
    finally:
        reused.close()


def test_weighted_global_split_and_locally_masked_rank_have_expected_gradient():
    torch.manual_seed(51)
    logits = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[-1, 1, 2], [3, 4, -1]])
    regions = torch.tensor([[I, R, A], [A, E, I]])
    weights = resolve_region_weights("token_weighted", answer_weight=2.0, overrides=["reasoning=0.5"])
    counts = count_target_regions(regions).tolist()
    table = torch.tensor(weights, dtype=logits.dtype)
    flat_losses = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-1,
                                  reduction="none").view_as(labels)
    expected = (flat_losses * table[regions]).sum() / table[regions].sum()
    expected_grad, = torch.autograd.grad(expected, logits, retain_graph=True)

    coefficients = torch.tensor(coefficients_for_window(counts, weights, 3), dtype=logits.dtype)
    rank0 = (flat_losses[0] * coefficients[regions[0]]).sum()
    rank1 = (flat_losses[1, :1] * coefficients[regions[1, :1]]).sum()
    rank1 = rank1 + (flat_losses[1, 1:] * coefficients[regions[1, 1:]]).sum()
    rank2 = (flat_losses[regions.eq(I)] * coefficients[I]).sum()
    assert rank2.requires_grad and rank2.item() == 0.0
    distributed = (rank0 + rank1 + rank2) / 3
    distributed_grad, = torch.autograd.grad(distributed, logits)
    torch.testing.assert_close(distributed, expected)
    torch.testing.assert_close(distributed_grad, expected_grad)
    metrics = regional_metrics(counts, sum_region_losses(flat_losses, regions).tolist(), weights)
    assert metrics["region_ce"]["plan"] is None
    assert metrics["region_weight_sums"]["answer"] == 4.0
    assert metrics["weighted_loss"] == pytest.approx(expected.item())
    with pytest.raises(ValueError, match="positive and finite"):
        resolve_region_weights("token_weighted", answer_weight=0)
    with pytest.raises(ValueError, match="duplicate"):
        resolve_region_weights("token_weighted", answer_weight=1, overrides=["answer=5"])


@pytest.mark.parametrize("weight", [1e-300, float(torch.finfo(torch.float32).max)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_extreme_equal_sft_weights_keep_positive_loss_and_gradients(weight, device):
    logits = torch.tensor([[2., 0., -1.], [0., -2., 1.]], device=device, requires_grad=True)
    targets = torch.tensor([1, 0], device=device)
    regions = torch.tensor([A, A], device=device)
    counts = count_target_regions(regions).tolist()
    weights = resolve_region_weights("token_weighted", answer_weight=weight)
    coefficients = torch.tensor(coefficients_for_window(counts, weights, 1), device=device)
    loss = (F.cross_entropy(logits, targets, reduction="none") * coefficients[regions]).sum()
    reference = F.cross_entropy(logits.double(), targets)

    gradient, = torch.autograd.grad(loss, logits)
    expected, = torch.autograd.grad(reference, logits)
    assert loss.item() > 0 and torch.count_nonzero(gradient) == gradient.numel()
    torch.testing.assert_close(loss.double(), reference)
    torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize("mode", ["uniform", "token_weighted"])
@pytest.mark.parametrize("chunk", [0, 2])
def test_regional_ce_matches_dense_sparse_forward_and_gradients(mode, chunk):
    torch.manual_seed(41)
    model = GPT(GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=1, n_kv_head=1, n_embd=32,
                          window_pattern="L", compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6]])
    targets = torch.tensor([[-1, 2, 5, -1, -1, 6]])
    regions = torch.tensor([[I, R, A, I, I, E]])
    weights = resolve_region_weights(mode, answer_weight=2.0 if mode == "token_weighted" else None)
    coefficients = torch.tensor(coefficients_for_window(count_target_regions(regions).tolist(), weights, 1))
    dense_losses = model(inputs, targets, loss_reduction="none").view_as(targets)
    dense = (dense_losses * coefficients[regions]).sum()
    if mode == "uniform":
        torch.testing.assert_close(dense, model(inputs, targets, loss_reduction="mean"))
    dense.backward()
    reference = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad(set_to_none=True)
    model.sparse_loss_chunk_size = chunk
    sparse_losses = model(inputs, targets, loss_reduction="none", sparse_lm_head_capacity=4).view_as(targets)
    sparse = (sparse_losses * coefficients[regions]).sum()
    sparse.backward()
    torch.testing.assert_close(sparse, dense, atol=1e-5, rtol=1e-5)
    for parameter, grad in zip(model.parameters(), reference):
        torch.testing.assert_close(parameter.grad, grad, atol=1e-5, rtol=1e-5)


def test_regional_eval_keeps_native_metrics_and_reports_missing_regions():
    class Model:
        def get_device(self):
            return torch.device("cpu")

        def __call__(self, x):
            return torch.tensor([[[0., 1., 2.], [0., 2., 1.], [0., 1., 3.], [0., 0., 0.]]])

    x = torch.zeros((1, 4), dtype=torch.int32)
    y = torch.tensor([[-1, 1, 2, -1]])
    regions = torch.tensor([[I, A, E, I]])
    weights = resolve_region_weights("token_weighted", answer_weight=2.0)
    args = (Model(), [(x, y, ((0, 0, 2),), None, regions.eq(A), regions)], 1, torch.tensor([1, 1, 0]), 2)
    metric = evaluate_sft_metrics(*args, region_weights=weights)
    assert metric["assistant_end_accuracy"] == 1
    assert metric["answer_target_count"] == 1
    assert metric["region_ce"]["answer"] == metric["answer_target_ce"]
    assert metric["region_ce"]["reasoning"] is None
    assert metric["weighted_loss"] == pytest.approx(
        (2 * metric["region_ce"]["answer"] + metric["region_ce"]["end"]) / 3)
