from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.runtime.training_runtime import GRADIENT_SYNC_MODES, average_gradients


def _init_rank(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=timedelta(seconds=15),
    )


def _gradient_presence_worker(rank, rendezvous):
    _init_rank(rank, rendezvous)
    try:
        for strategy in GRADIENT_SYNC_MODES:
            params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
            params[0].grad = torch.tensor([2.0 + 4 * rank])
            params[rank + 1].grad = torch.tensor([3.0 + 4 * rank])
            before = [None if param.grad is None else param.grad.clone() for param in params]
            with pytest.raises(RuntimeError, match="gradient presence differs across ranks"):
                average_gradients(iter(params), world_size=2, strategy=strategy)
            for param, expected in zip(params, before, strict=True):
                torch.testing.assert_close(param.grad, expected)

            for param in params:
                param.grad = None
            assert average_gradients(params, world_size=2, strategy=strategy)
            assert all(param.grad is None for param in params)

        param = torch.nn.Parameter(torch.zeros(2))
        param.grad = (
            torch.sparse_coo_tensor([[0]], [1.0], (2,)) if rank == 0 else torch.ones(2)
        )
        with pytest.raises(ValueError, match="does not support sparse gradients"):
            average_gradients([param], world_size=2, strategy="bucketed")
    finally:
        dist.destroy_process_group()


def _gradient_precision_worker(rank, rendezvous):
    _init_rank(rank, rendezvous)
    try:
        for strategy in GRADIENT_SYNC_MODES:
            for dtype, large in ((torch.float32, 100.0), (torch.float16, 60000.0), (torch.bfloat16, 2e38)):
                left = torch.tensor([large, 0.123, -0.987], dtype=dtype)
                right = torch.tensor([large, -0.121, 0.994], dtype=dtype)
                param = torch.nn.Parameter(torch.zeros_like(left))
                param.grad = (left if rank == 0 else right).clone()
                inactive = torch.nn.Parameter(torch.zeros_like(left))
                expected = (left.double() * 0.5 + right.double() * 0.5).to(dtype)
                assert average_gradients([param, inactive], world_size=2, strategy=strategy)
                torch.testing.assert_close(param.grad, expected, atol=0, rtol=0)
                assert inactive.grad is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("worker", [_gradient_presence_worker, _gradient_precision_worker])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_gradient_sync(worker, tmp_path):
    mp.spawn(worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)
