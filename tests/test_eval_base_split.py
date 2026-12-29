"""The frozen BASE split adapter keeps the project's byte scoring contract."""

import math

import pytest
import torch

from scripts.eval_base_split import score_batches


class ConstantLossModel:
    def get_device(self):
        return torch.device("cpu")

    def forward(self, inputs, targets=None, *, loss_reduction=None, document_ids=None):
        assert loss_reduction == "none"
        return torch.full_like(inputs, 2, dtype=torch.float32).reshape(-1)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


@pytest.mark.parametrize("flat", [False, True])
def test_base_split_reports_masked_cross_entropy_and_bpb(flat):
    class Model(ConstantLossModel):
        def forward(self, *args, **kwargs):
            losses = super().forward(*args, **kwargs)
            return losses if flat else losses.reshape(1, 3)

    model = Model()
    batch = (torch.tensor([[0, 1, 0]]), torch.tensor([[1, -1, 2]]),
             {"batch_metrics": {"documents_started": 1}}, None)
    result = score_batches(model, iter([batch]), torch.tensor([0, 1, 2]), 2)
    assert result["valid_targets"] == 2
    assert result["loss_nats_sum"] == 4
    assert result["cross_entropy"] == 2
    assert result["perplexity"] == pytest.approx(math.exp(2))
    assert result["bpb"] == pytest.approx(4 / (3 * math.log(2)))
    assert model.forward.__func__ is Model.forward


def test_base_split_refuses_partial_budget():
    batch = (torch.tensor([[0]]), torch.tensor([[1]]),
             {"batch_metrics": {"documents_started": 1}}, None)
    with pytest.raises(ValueError, match="before proving split exhaustion"):
        score_batches(ConstantLossModel(), iter([batch, batch]), torch.tensor([0, 1]), 1)
