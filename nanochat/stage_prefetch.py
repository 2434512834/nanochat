"""Bounded ordered prefetch for post-training. Producers must never run the model."""
from collections import deque
from threading import Condition, Event, Thread, current_thread
from contextlib import nullcontext
import os

import numpy as np
import torch
from torch.utils._pytree import tree_map_only

from .prefetch import SUPPORTED
from .prefetch_worker import Matrix, Supervised, arrays


def depth(device):
    if SUPPORTED and torch.device(device).type == "cuda" and "NANOCHAT_PREFETCH_BATCHES" not in os.environ:
        return -1  # Linux automatic byte budget, no fixed item count.
    default = 8 if torch.device(device).type == "cuda" else 0
    n = int(os.environ.get("NANOCHAT_PREFETCH_BATCHES", default))
    if not 0 <= n <= 256:
        raise ValueError("NANOCHAT_PREFETCH_BATCHES must be between 0 and 256")
    return n


def _produce(source, device, pending, condition, stopped):
    """The producer owns the source, including thread-local database handles."""
    try:
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            while True:
                with condition:
                    condition.wait_for(lambda: stopped.is_set() or len(pending) < pending.maxlen)
                    if stopped.is_set():
                        return
                item = next(source, None)
                if item is None:
                    return
                with condition:
                    pending.append(item)
                    condition.notify()
    finally:
        if hasattr(source, "close"):
            source.close()


def _ordered(source, slots, device):
    if not slots:
        yield from source
        return
    if SUPPORTED:
        from .stage_ring import ordered
        yield from ordered(source, max(0, slots))
        return
    # A full deque must never silently evict a batch. Exactly one writer
    # checks for a free slot before advancing the dataset.
    pending = deque(maxlen=slots)
    condition = Condition()
    stopped = Event()
    finished = Event()
    errors = []

    def run():
        try:
            _produce(iter(source), device, pending, condition, stopped)
        except BaseException as exc:
            errors.append(exc)
        finally:
            with condition:
                finished.set()
                condition.notify()

    worker = Thread(target=run, name="train-input", daemon=True)
    worker.start()
    try:
        while True:
            with condition:
                condition.wait_for(lambda: pending or finished.is_set())
                if not pending:
                    if errors:
                        raise errors[0]
                    return
                item = pending.popleft()
                condition.notify()
            yield item
    finally:
        with condition:
            stopped.set()
            condition.notify()
        if current_thread() is not worker:
            worker.join()


class Transfer:
    """One CUDA stream per consumer. Model work remains on the caller's stream."""
    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = (torch.cuda.Stream(device=self.device)
                       if self.device.type == "cuda" and depth(device) else None)

    def stage(self, tensors):
        """Stage data that depends on the current policy or replay decision."""
        return self(tensors)

    def __call__(self, tensors):
        if tensors is None or self.device.type == "cpu":
            return tensors
        if self.stream is None:
            return tree_map_only(torch.Tensor, lambda t: t.to(self.device), tensors)
        consumer = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            tensors = tree_map_only(torch.Tensor, lambda t: t.pin_memory().to(self.device, non_blocking=True), tensors)
        consumer.wait_stream(self.stream)
        tree_map_only(torch.Tensor, lambda t: t.record_stream(consumer), tensors)
        return tensors


def batches(source, device, *, region=nullcontext):
    """Yield host metadata and device tensors. Packing time here measures consumer wait."""
    device = torch.device(device)
    transfer = Transfer(device)
    slots = depth(device)
    iterator = _ordered(source, slots, device)
    try:
        while True:
            with region("nanochat.data.packing"):
                item = next(iterator, None)
            if item is None:
                return
            metadata, tensors = item
            with region("nanochat.data.h2d"):
                if not (slots and SUPPORTED):
                    tensors = tree_map_only(np.ndarray, torch.from_numpy, arrays(tensors))
                result = transfer(tensors)
            yield metadata, result
    finally:
        iterator.close()


def pair_plan(example):
    return tuple((Matrix([ids]), Matrix([labels])) for ids, labels in example)


def pair_tensors(example):
    """Keep original host lists for exposure accounting and token counts."""
    return tuple((torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long))
                 for ids, labels in example)
