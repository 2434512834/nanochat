"""Lightweight signal capture and rank-wide stop decisions for training."""

import signal

import torch
import torch.distributed as dist


class StopSignals:
    """Signal handlers only set Python state; training does I/O at a safe boundary."""

    def __init__(self):
        self.requested = False
        self.signal_name = None
        self._previous = {}

    def install(self):
        for number in (signal.SIGINT, signal.SIGTERM):
            self._previous[number] = signal.getsignal(number)
            signal.signal(number, self._handle)

    def _handle(self, number, _frame):
        self.requested = True
        self.signal_name = signal.Signals(number).name

    def restore(self):
        for number, previous in self._previous.items():
            signal.signal(number, previous)
        self._previous.clear()


def stop_requested_across_ranks(local_requested, *, device, distributed):
    """All ranks call at the same boundary; any local signal stops the group."""
    if not distributed:
        return bool(local_requested)
    flag = torch.tensor(int(bool(local_requested)), dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def checkpoint_timer_due_on_primary(elapsed, interval, *, device, distributed):
    """Publish a single timer decision at an agreed training boundary."""
    if interval <= 0:
        return False
    if not distributed:
        return elapsed >= interval
    due = dist.get_rank() == 0 and elapsed >= interval
    flag = torch.tensor(int(due), dtype=torch.int32, device=device)
    dist.broadcast(flag, src=0)
    return bool(flag.item())
