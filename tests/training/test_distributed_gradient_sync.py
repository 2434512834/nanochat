from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from nanochat.post_training.rl_objective import scale_gradients_for_token_mean
from nanochat.model.optim import MuonAdamW
from nanochat.runtime.training_runtime import (
    GRADIENT_SYNC_MODES, average_gradients, reduce_supervised_token_loss,
)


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
            for dtype, large, small in (
                (torch.float32, torch.finfo(torch.float32).max, 2.0**-149),
                (torch.float16, 60000.0, 2.0**-24),
                (torch.bfloat16, 2e38, 2.0**-133),
            ):
                left = torch.tensor([large, -large, large, 0.123, -0.987, small], dtype=dtype)
                right = torch.tensor([large, -large, -large, -0.121, 0.994, small], dtype=dtype)
                param = torch.nn.Parameter(torch.zeros_like(left))
                param.grad = (left if rank == 0 else right).clone()
                reversed_param = torch.nn.Parameter(torch.zeros_like(left))
                reversed_param.grad = param.grad.flip(0)
                inactive = torch.nn.Parameter(torch.zeros_like(left))
                expected = (left.double() * 0.5 + right.double() * 0.5).to(dtype)
                assert average_gradients([param, inactive, reversed_param], world_size=2, strategy=strategy)
                torch.testing.assert_close(param.grad, expected, atol=0, rtol=0)
                torch.testing.assert_close(reversed_param.grad, expected.flip(0), atol=0, rtol=0)
                assert inactive.grad is None
    finally:
        dist.destroy_process_group()


def _global_token_mean_worker(rank, rendezvous):
    _init_rank(rank, rendezvous)
    try:
        inputs = torch.linspace(-1.0, 1.0, 330, dtype=torch.float64).reshape(110, 3)
        targets = torch.arange(110) % 2
        initial = torch.tensor([[0.2, 0.4, 0.5], [0.1, -0.2, 0.3]], dtype=torch.float64)
        expected = torch.nn.Parameter(initial.clone())
        reference = torch.optim.AdamW([expected], lr=0.001)
        expected_loss = F.cross_entropy(F.linear(inputs, expected), targets)
        expected_loss.backward()
        expected_gradient = expected.grad.clone()
        reference.step()
        for split in ((100, 10), (55, 55), (1, 99, 10), (110, 0)):
            candidate = torch.nn.Parameter(initial.clone())
            optimizer = torch.optim.AdamW([candidate], lr=0.001)
            loss_sum = torch.zeros((), dtype=torch.float64)
            valid_count = torch.zeros((), dtype=torch.long)
            offset = 0
            for index, count in enumerate(split):
                if index % 2 == rank:
                    x = F.pad(inputs[offset:offset + count], (0, 0, 0, 110 - count))
                    y = F.pad(targets[offset:offset + count], (0, 110 - count), value=-1)
                    partial = F.cross_entropy(F.linear(x, candidate), y, ignore_index=-1, reduction="sum")
                    loss_sum += partial.detach()
                    valid_count += (y != -1).sum()
                    (partial / 220).backward()
                offset += count
            loss, _, count = reduce_supervised_token_loss(
                loss_sum, valid_count, distributed=True, empty_message="empty fixture",
            )
            assert count == 110
            scale_gradients_for_token_mean([candidate], count, world_size=2, local_loss_divisor=220)
            average_gradients([candidate], world_size=2, strategy="bucketed")
            torch.testing.assert_close(loss, expected_loss)
            torch.testing.assert_close(candidate.grad, expected_gradient)
            torch.testing.assert_close(candidate.grad.norm(), expected_gradient.norm())
            optimizer.step()
            torch.testing.assert_close(candidate, expected)
            torch.testing.assert_close(optimizer.state_dict(), reference.state_dict())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("worker", [
    _gradient_presence_worker, _gradient_precision_worker, _global_token_mean_worker,
])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_gradient_sync(worker, tmp_path):
    mp.spawn(worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)


def _optimizer_presence_worker(rank, rendezvous):
    _init_rank(rank, rendezvous)
    try:
        shared = torch.nn.Parameter(torch.ones(8))
        sharded = torch.nn.Parameter(torch.ones(1024))
        shared.grad = torch.ones_like(shared)
        if rank == 0:
            sharded.grad = torch.ones_like(sharded)
        optimizer = MuonAdamW([{"kind": "adamw", "params": [shared, sharded]}], compile_step=False)
        for synchronized in (False, True):
            with pytest.raises(RuntimeError, match="gradient presence differs across ranks"):
                optimizer.step(gradients_are_synchronized=synchronized)
            assert not optimizer.state
            assert shared.eq(1).all() and sharded.eq(1).all()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_sharded_adamw_checks_per_rank_gradient_presence_before_collectives(tmp_path):
    mp.spawn(_optimizer_presence_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)


def _muon_presence_worker(rank, rendezvous):
    _init_rank(rank, rendezvous)
    try:
        params = [torch.nn.Parameter(torch.ones(4, 4)) for _ in range(2)]
        # Rank 0 owns the first matrix but only rank 1 has its gradient.
        if rank == 1:
            params[0].grad = torch.eye(4)
        optimizer = MuonAdamW([{
            "kind": "muon", "params": params, "lr": 0.01, "momentum": 0.9,
            "beta2": 0.95, "weight_decay": 0.0, "ns_steps": 5,
        }], compile_step=False)
        for synchronized in (True, False):
            with pytest.raises(RuntimeError, match="gradient presence differs across ranks"):
                optimizer.step(gradients_are_synchronized=synchronized)
            assert not optimizer.state
            assert all(param.eq(1).all() for param in params)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_sharded_muon_checks_per_rank_gradient_presence_before_collectives(tmp_path):
    mp.spawn(_muon_presence_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)
