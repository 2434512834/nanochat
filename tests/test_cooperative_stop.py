import signal

import torch

from nanochat.cooperative_stop import StopSignals, stop_requested_across_ranks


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
