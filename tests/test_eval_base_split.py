"""The frozen BASE split adapter keeps the project's byte scoring contract."""

import hashlib
import json
import math

import pytest
import torch

from scripts.eval_base_split import frozen_split, publish_result, score_batches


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
    assert result["split_exhausted"] is True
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


def test_frozen_test_split_must_match_checkpoint_inventory(tmp_path):
    test = tmp_path / "test"
    test.mkdir()
    path = test / "shard.parquet"
    path.write_bytes(b"original bytes")
    row = {"split": "test", "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    metadata = {"training_data_identity": {"shards": [row]}}
    inventory, fingerprint = frozen_split(tmp_path, "test", metadata, require_bound=True)
    assert inventory == [{"path": row["path"], "sha256": row["sha256"]}]
    assert len(fingerprint) == 64
    path.write_bytes(b"different bytes")
    with pytest.raises(ValueError, match="differs? from|differ from"):
        frozen_split(tmp_path, "test", metadata, require_bound=True)
    with pytest.raises(ValueError, match="no bound dataset inventory"):
        frozen_split(tmp_path, "test", {}, require_bound=True)


def test_existing_or_invalid_metrics_cannot_replace_published_result(tmp_path):
    output = tmp_path / "report.json"
    with pytest.raises(ValueError):
        publish_result(output, {"bpb": float("nan")})
    assert not list(tmp_path.iterdir())
    publish_result(output, {"bpb": 1.0})
    with pytest.raises(FileExistsError):
        publish_result(output, {"bpb": 2.0})
    assert json.loads(output.read_text()) == {"bpb": 1.0}
