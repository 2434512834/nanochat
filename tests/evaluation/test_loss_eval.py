import math

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tasks.loss_eval import evaluate_bpb


class TokenLossModel:
    def get_device(self):
        return "cpu"

    def __call__(self, x, y, **kwargs):
        return x


class FlatTokenLossModel(TokenLossModel):
    def __call__(self, x, y, **kwargs):
        return x.flatten()


@pytest.mark.parametrize("model_class", [TokenLossModel, FlatTokenLossModel])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "permute", "slice"])
def test_evaluate_bpb_layout(layout, model_class):
    x = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    y = torch.tensor([[0, 1, 2, -1], [1, 2, 1, 0], [-1, 1, 2, 1]])
    if layout == "transpose":
        x, y = x.T, y.T
    elif layout == "permute":
        x, y = x.permute(1, 0), y.permute(1, 0)
    elif layout == "slice":
        x, y = x[:, ::2], y[:, ::2]
    table = [0, 2, 3]
    pairs = [(loss, table[token]) for xs, ys in zip(x.tolist(), y.tolist())
             for loss, token in zip(xs, ys) if token >= 0 and table[token]]
    expected = sum(loss for loss, _ in pairs) / (math.log(2) * sum(size for _, size in pairs))
    assert evaluate_bpb(model_class(), [(x, y)], 1, torch.tensor(table)) == pytest.approx(expected)


def _distributed_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        x = torch.ones((2 - rank, 3))
        y = torch.tensor([[1, 2, -1], [0, -1, -1]]) if rank == 0 else torch.full((1, 3), -1)
        counts = {}
        value = evaluate_bpb(TokenLossModel(), [(x, y)], 1, torch.tensor([0, 2, 3]), counts=counts)
        assert value == pytest.approx(2 / (5 * math.log(2)))
        assert counts == {
            "input_token_slots": 9, "supervised_tokens": 3, "supervised_rows": 2,
            "scored_tokens": 2, "scored_rows": 1, "scored_bytes": 5,
        }

        x = torch.tensor([[2.0, 4.0]]) if rank == 0 else torch.tensor([[9.0]])
        y = torch.tensor([[1, 1]]) if rank == 0 else torch.tensor([[2]])
        value = evaluate_bpb(TokenLossModel(), [(x, y)], 1, torch.tensor([0, 2, 3]))
        assert value == pytest.approx((2 + 4 + 9) / (7 * math.log(2)))

        x = torch.tensor([[3e38]])
        y = torch.ones_like(x, dtype=torch.long)
        value = evaluate_bpb(TokenLossModel(), [(x, y)], 1, torch.tensor([0, 1]))
        assert value == pytest.approx(x.item() / math.log(2))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_evaluate_bpb_reduces_actual_slots(tmp_path):
    mp.spawn(_distributed_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_evaluate_bpb_excludes_nonfinite_losses_at_zero_byte_targets():
    x = torch.tensor([[float("nan"), 2.0, float("inf")]])
    y = torch.tensor([[0, 1, -1]])
    assert evaluate_bpb(
        TokenLossModel(), [(x, y)], 1, torch.tensor([0, 2]),
    ) == pytest.approx(1 / math.log(2))


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA"
    )),
])
def test_evaluate_bpb_sums_large_finite_token_losses(device):
    class DeviceLossModel(TokenLossModel):
        def get_device(self):
            return device

    x = torch.full((1, 2), 3e38, device=device)
    y = torch.ones_like(x, dtype=torch.long)
    value = evaluate_bpb(
        DeviceLossModel(), [(x, y)], 1, torch.tensor([0, 1], device=device),
    )
    assert value == pytest.approx(x[0, 0].item() / math.log(2))


@pytest.mark.parametrize("loss", [float("nan"), float("inf")])
def test_evaluate_bpb_rejects_nonfinite_scored_loss(loss):
    x = torch.tensor([[loss]])
    y = torch.tensor([[1]])
    with pytest.raises(FloatingPointError, match="non-finite loss on scored targets"):
        evaluate_bpb(TokenLossModel(), [(x, y)], 1, torch.tensor([0, 2]))
