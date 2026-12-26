"""Per-update router counts across layers, including ranks without local routes."""

from copy import deepcopy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import multiprocessing as mp, nn

from nanochat.gpt import GPTConfig, MLP
from nanochat.training_routes.experts import SparseExperts, finish_routing


def _router(n, rate=.05):
    cfg = GPTConfig(sequence_len=16, n_layer=1, n_head=2, n_kv_head=2, n_embd=32,
                    vocab_size=64, compute_dtype="float32", experts=n, expert_top_k=1,
                    expert_hidden_dim=32, router_bias_rate=rate)
    layer = SparseExperts(cfg, MLP)
    layer.monitor = True
    return layer


def _expected(bias, counts, rate):
    load = counts.float()
    direction = (load.mean() - load).sign()
    return bias.add(direction - direction.mean(), alpha=rate).clamp(-1., 1.)


@pytest.mark.parametrize("report", [False, True])
def test_one_collective_for_bias_and_optional_monitor(monkeypatch, report):
    model = nn.ModuleList([_router(4), _router(2, 0.), _router(2, .125)])
    model[0].pending_counts = torch.tensor([2**24 + 1, 0, 11, 2])
    model[0].route_bias[1] = .999
    model[1].pending_counts = torch.zeros(2, dtype=torch.long)
    # Layer 2 has no local backward. It still participates with the full
    # number of global experts even when we only own a single expert.
    model[2].experts = model[2].experts[:1]
    model[2].sharded = True
    start = model[0].route_bias.clone()
    calls = []

    def reduce(counts):
        assert counts.dtype == torch.int64 and counts.is_contiguous()
        calls.append(counts.tolist())
        counts[-2] += 7

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    result = finish_routing(model, report=report)
    first = [2**24 + 1, 0, 11, 2]
    assert calls == [first + [0, 0] * (2 if report else 1)]
    assert all(layer.pending_counts is None for layer in model)
    torch.testing.assert_close(model[0].route_bias, _expected(start, torch.tensor(first), .05), rtol=0, atol=0)
    torch.testing.assert_close(model[2].route_bias, torch.tensor([-.125, .125]), rtol=0, atol=0)
    if report:
        load = torch.tensor(first).float()
        assert list(result) == ["0", "1", "2"]
        assert result["0"] == dict(counts=first, unused=1, peak_to_mean=float(load.max() / load.mean()))
        assert result["1"] == dict(counts=[0, 0], unused=2, peak_to_mean=0.)
        assert result["2"] == dict(counts=[7, 0], unused=1, peak_to_mean=2.)
    else:
        assert result == {}

    model[0].pending_counts = torch.tensor([0, 0, 0, 2])
    before = model[0].route_bias.clone()
    assert finish_routing(model, discard=True, report=True) == {}
    assert model[0].pending_counts is None and torch.equal(model[0].route_bias, before)
    model[1].pending_counts = torch.tensor([0, 1])
    assert finish_routing(model[1]) == {} and model[1].pending_counts is None
    assert len(calls) == 1


def test_accumulation_and_next_update_match_individual_layers():
    torch.manual_seed(19)
    model = nn.Sequential(_router(4), _router(2))
    control = deepcopy(model)
    optimizers = [torch.optim.SGD(net.parameters(), lr=.01) for net in (model, control)]
    for step in range(3):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        for length in (7, 11):
            x = torch.randn(1, length, 32)
            for net in (model, control):
                net(x).square().sum().backward()
        for p, q in zip(model.parameters(), control.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        for optimizer in optimizers:
            optimizer.step()
        expected_counts = []
        for layer in control:
            counts, layer.pending_counts = layer.pending_counts, None
            assert counts.sum() == 18
            expected_counts.append(counts.tolist())
            layer.route_bias.copy_(_expected(layer.route_bias, counts, layer.bias_rate))
        report = finish_routing(model, report=step != 1)
        assert [v["counts"] for v in report.values()] == (expected_counts if step != 1 else [])
        torch.testing.assert_close(model.state_dict(), control.state_dict(), rtol=0, atol=0)


def test_multi_device_layout_retains_original_collective_order(monkeypatch):
    model = nn.ModuleList([_router(4), _router(2).to("meta"), _router(2)])
    model[2].pending_counts = torch.tensor([0, 4])
    calls = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda t: calls.append((t.device.type, t.numel())))
    assert finish_routing(model) == {}
    assert calls == [("cpu", 4), ("meta", 2), ("cpu", 2)]
    assert all(layer.pending_counts is None for layer in model)
    torch.testing.assert_close(model[2].route_bias, torch.tensor([.05, -.05]))


def _gloo_worker(rank, path):
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        model = nn.ModuleList([_router(4), _router(2)])
        for update in range(2):
            if rank == update:
                model[0].pending_counts = torch.tensor([0, 0, 0, 5])
                model[1].pending_counts = torch.tensor([1, 3])
            stats = finish_routing(model, report=True)
            assert stats["0"]["counts"] == [0, 0, 0, 5]
            assert stats["1"]["counts"] == [1, 3]
            torch.testing.assert_close(model[1].route_bias, torch.tensor([.05, -.05]) * (update + 1))
    finally:
        dist.destroy_process_group()


def test_two_ranks_alternating_no_backward(tmp_path):
    mp.start_processes(_gloo_worker, args=(str(tmp_path / "routing"),), nprocs=2, start_method="spawn")
