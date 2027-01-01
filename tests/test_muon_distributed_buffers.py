"""Native Muon buffer ownership with deferred CPU collectives."""

import weakref

import pytest
import torch
import torch.distributed as dist

from nanochat.optim import MuonAdamW


class _Work:
    def __init__(self, finish):
        self.wait = finish

    def get_future(self):
        return self


def _optimizer(params):
    return MuonAdamW([dict(kind="muon", params=params, lr=.02, momentum=.95,
                           ns_steps=3, beta2=.9, weight_decay=.1, use_bf16=False)])


@pytest.mark.parametrize("count,rank", [(4, 1), (3, 0), (3, 1), (1, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_muon_collective_buffers(monkeypatch, count, rank, dtype):
    """Full, partial and empty owners, including a noncontiguous gradient."""
    slots = (count + 1) // 2
    start = rank * slots
    owned = min(slots, count - start)
    values = torch.arange(count * 6, dtype=dtype).reshape(count, 2, 3) / 16
    gradients = torch.arange(1, count * 6 + 1, dtype=dtype).reshape(count, 3, 2).mT
    params = [torch.nn.Parameter(value.clone()) for value in values]
    for param, grad in zip(params, gradients):
        param.grad = grad.clone()
        assert not param.grad.is_contiguous()
    optimizer = _optimizer(params)

    # Independent local updates of each owner's actual (unpadded) matrices.
    expected = values.new_zeros(2 * slots, 2, 3)
    for offset in range(0, count, slots):
        local = [torch.nn.Parameter(v.clone()) for v in values[offset:offset + slots]]
        for param, grad in zip(local, gradients[offset:offset + slots]):
            param.grad = grad.clone()
        _optimizer(local).step()
        expected[offset:offset + len(local)] = torch.stack(local).detach()

    stack = torch.stack
    pointers = {}

    def track_stack(tensors, *args, **kwargs):
        result = stack(tensors, *args, **kwargs)
        if tensors[0] is params[0].grad:
            pointers["grads"] = result.data_ptr()
        if owned and tensors[0] is params[start]:
            pointers["weights"] = result.data_ptr()
        return result

    def reduce_scatter(output, source, *, op, async_op):
        assert async_op and op == dist.ReduceOp.SUM
        assert source.is_contiguous() and source.shape == expected.shape
        assert source.data_ptr() == pointers["grads"] != output.data_ptr()
        assert source.dtype == output.dtype == torch.float64
        assert torch.equal(source[:count], gradients)
        assert torch.count_nonzero(source[count:]) == 0
        # Simulate two ranks with identical gradients. Gloo averages after wait.
        return _Work(lambda: output.copy_(source[start:start + slots]).mul_(2))

    def gather(output, source, *, async_op):
        assert async_op and output.dtype == source.dtype == dtype
        if owned == slots:
            assert source.data_ptr() == pointers["weights"]
        assert source.is_contiguous() and source.data_ptr() != output.data_ptr()
        pending = weakref.ref(source)

        def finish():
            # Do not let the mock keep the optimizer's input alive.
            assert pending() is not None
            assert torch.equal(pending(), expected[start:start + slots])
            assert torch.equal(stack(params), values)
            output.copy_(expected)

        return _Work(finish)

    def all_reduce(value, *, op):
        if op == dist.ReduceOp.SUM:
            value.copy_(gradients.float().square().sum())
        else:
            assert op == dist.ReduceOp.MAX and value.item() == 0

    monkeypatch.setattr(torch, "stack", track_stack)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", reduce_scatter)
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    optimizer.step()
    assert torch.equal(stack(params), expected[:count])
    assert torch.equal(stack([p.grad for p in params]), gradients)
    for moment in optimizer.state[params[0]].values():
        assert torch.count_nonzero(moment[owned:]) == 0
