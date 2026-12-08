from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.runtime.training_runtime import reduce_mean_and_any


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required",
    )),
])
def test_finite_microbatch_losses_can_overflow_during_accumulation(device, dtype):
    micro_loss = torch.tensor(2e38, dtype=dtype, device=device)
    assert torch.isfinite(micro_loss)
    mean = (micro_loss.float() + micro_loss.float()) / 2
    reduced, bad = reduce_mean_and_any(mean, False, world_size=1, distributed=False)
    assert torch.isinf(reduced)
    assert bad


def _reduction_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20),
    )
    try:
        for value, inject_bad_flag in ((2e38, False), (1.0, True), (1.0, False)):
            reduced, bad = reduce_mean_and_any(
                torch.tensor(value), inject_bad_flag and rank == 1, world_size=2, distributed=True,
            )
            assert bool(torch.isinf(reduced)) == (value == 2e38)
            assert bad == (value == 2e38 or inject_bad_flag)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_cross_rank_loss_overflow_is_visible_to_all_ranks(tmp_path):
    mp.spawn(_reduction_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)
