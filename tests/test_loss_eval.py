import math
from unittest.mock import patch

import pytest
import torch

from nanochat.loss_eval import evaluate_bpb, evaluate_sft_metrics


class _ConstantLossModel:
    def __init__(self):
        self.seen_document_ids = None
        self.seen_position_reset = False

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, y, *, loss_reduction, document_ids=None, reset_document_positions=False):
        assert loss_reduction == "none"
        self.seen_document_ids = document_ids
        self.seen_position_reset = reset_document_positions
        return torch.ones_like(y, dtype=torch.float32)


def test_bpb_rejects_empty_budget_and_global_zero_bytes():
    model = _ConstantLossModel()
    token_bytes = torch.tensor([0, 1], dtype=torch.int64)
    with pytest.raises(ValueError, match="at least one batch"):
        evaluate_bpb(model, [], 0, token_bytes)
    batch = [(torch.tensor([[0]]), torch.tensor([[-1]]))]
    with pytest.raises(ValueError, match="across all ranks"):
        evaluate_bpb(model, batch, 1, token_bytes)


def test_bpb_keeps_rank_with_zero_local_bytes_in_global_evaluation():
    model = _ConstantLossModel()
    batch = [(torch.tensor([[0]]), torch.tensor([[-1]]))]

    def add_other_rank(tensor, *, op):
        tensor.add_(10 if tensor.dtype == torch.int64 else 2)

    with patch("nanochat.loss_eval.dist.is_initialized", return_value=True), \
         patch("nanochat.loss_eval.dist.get_world_size", return_value=2), \
         patch("nanochat.loss_eval.dist.all_reduce", side_effect=add_other_rank):
        result = evaluate_bpb(model, batch, 1, torch.tensor([0, 1]))
    assert result == pytest.approx(2 / (10 * math.log(2)))


def test_bpb_passes_document_boundaries_to_model():
    model = _ConstantLossModel()
    document_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    batch = [(torch.tensor([[0, 0]]), torch.tensor([[1, -1]]), document_ids)]
    result = evaluate_bpb(model, batch, 1, torch.tensor([0, 1]), reset_document_positions=True)
    assert result == pytest.approx(1 / math.log(2))
    assert model.seen_document_ids is document_ids
    assert model.seen_position_reset


class _FixedLogitsModel:
    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, *, document_ids=None, reset_document_positions=False):
        return torch.tensor([[[0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]])


def test_sft_metrics_report_text_and_stop_targets_separately():
    model = _FixedLogitsModel()
    batch = [(torch.tensor([[0, 1]]), torch.tensor([[1, 2]]), (0,), None)]
    result = evaluate_sft_metrics(model, batch, 1, torch.tensor([0, 1, 0]), 2)
    expected_ce = torch.nn.functional.cross_entropy(
        torch.tensor([[0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]), torch.tensor([1, 2]),
    ).item()
    assert result["bpb"] == pytest.approx(expected_ce / math.log(2), abs=1e-6)
    assert result["target_ce"] == pytest.approx(expected_ce, abs=1e-6)
    assert result["assistant_end_accuracy"] == 1.0
    assert result["assistant_end_count"] == 1
    assert result["valid_targets"] == 2
    assert result["valid_bytes"] == 1


def test_sft_metrics_reject_global_zero_targets():
    model = _FixedLogitsModel()
    batch = [(torch.tensor([[0, 1]]), torch.tensor([[-1, -1]]), (), None)]
    with pytest.raises(ValueError, match="across all ranks"):
        evaluate_sft_metrics(model, batch, 1, torch.tensor([0, 1, 0]), 2)
