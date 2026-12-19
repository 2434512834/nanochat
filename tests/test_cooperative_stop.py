import signal
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.cooperative_stop import (
    StopSignals, checkpoint_timer_due_on_primary, stop_flags, stop_requested_across_ranks,
)


def test_handler_only_records_request_and_restores_handlers():
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    stop = StopSignals()
    try:
        stop.install()
        stop._handle(signal.SIGTERM, None)
        assert stop.requested
        assert stop.signal_name == "SIGTERM"
        assert stop_requested_across_ranks(stop.requested, device="cpu", distributed=False)
    finally:
        stop.restore()
    assert {number: signal.getsignal(number) for number in before} == before


def test_remote_rank_request_stops_every_rank(monkeypatch):
    def remote_requested(flag, *, op):
        assert op is torch.distributed.ReduceOp.MAX
        flag.fill_(1)

    monkeypatch.setattr("nanochat.cooperative_stop.dist.all_reduce", remote_requested)
    assert stop_requested_across_ranks(False, device="cpu", distributed=True)


def _timer_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        elapsed = 7 if rank == 0 else 15
        assert stop_flags(rank == 1, rank == 0, device="cpu", distributed=True) == (True, True)
        assert stop_flags(False, rank == 0, device="cpu", distributed=True) == (False, True)
        assert not checkpoint_timer_due_on_primary(elapsed, 10, device="cpu", distributed=True)
        elapsed = 11 if rank == 0 else 2
        assert checkpoint_timer_due_on_primary(elapsed, 10, device="cpu", distributed=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_checkpoint_timer_follows_rank_zero_when_clocks_disagree(tmp_path):
    mp.spawn(_timer_rank, args=((tmp_path / "timer-rendezvous").as_uri(),), nprocs=2)
