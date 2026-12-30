"""Bounded ordered prefetch for post-training. Producers must never run the model."""
from collections import deque
from threading import Condition, Event, Thread, current_thread
from contextlib import nullcontext
import os
from time import perf_counter
from concurrent.futures import Future

import numpy as np
import torch
from torch.utils._pytree import tree_map_only

from .prefetch import DEFAULT_BATCHES, SUPPORTED, low_watermark
from .prefetch_worker import Matrix, Supervised as Supervised, arrays


def host_tensors(plan):
    return tree_map_only(np.ndarray, torch.from_numpy, arrays(plan))


def depth(device):
    default = DEFAULT_BATCHES if torch.device(device).type == "cuda" else 0
    n = int(os.environ.get("NANOCHAT_PREFETCH_BATCHES", default))
    if not 0 <= n <= 256:
        raise ValueError("NANOCHAT_PREFETCH_BATCHES must be between 0 and 256")
    return n


def _produce(source, device, pending, condition, stopped):
    """The producer owns the source, including thread-local database handles."""
    low = low_watermark(pending.maxlen)
    try:
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            while True:
                with condition:
                    if stopped.is_set():
                        return
                item = next(source, None)
                if item is None:
                    return
                with condition:
                    pending.append(item)
                    condition.notify()
                    if len(pending) >= pending.maxlen:
                        condition.wait_for(lambda: stopped.is_set() or len(pending) <= low)
    finally:
        if hasattr(source, "close"):
            source.close()


def _ordered(source, slots, device):
    if not slots:
        yield from source
        return
    if SUPPORTED:
        from .stage_ring import ordered
        yield from ordered(source, slots)
        return
    def prepared():
        try:
            for metadata, plan in source:
                yield metadata, host_tensors(plan)
        finally:
            if hasattr(source, "close"):
                source.close()

    yield from _threaded(prepared(), slots, device)


def _threaded(source, slots, device):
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


def flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def prepare_candidate(prepare, pair):
    """One finite CPU-only job. No persistent executor or live dataset cursor."""
    result = Future()

    def run():
        try:
            result.set_result(prepare(pair))
        except BaseException as exc:
            result.set_exception(exc)

    Thread(target=run, name="replay-input").start()
    return result


class Transfer:
    """One CUDA stream per consumer. Model work remains on the caller's stream."""
    def __init__(self, device, *, slots=None):
        self.device = torch.device(device)
        slots = depth(device) if slots is None else slots
        explicit = os.getenv("NANOCHAT_PREFETCH_H2D")
        enabled = bool(slots) if explicit is None else explicit == "1"
        if explicit not in (None, "0", "1"):
            raise ValueError("NANOCHAT_PREFETCH_H2D must be 0 or 1")
        self.stream = (torch.cuda.Stream(device=self.device)
                       if self.device.type == "cuda" and enabled else None)
        self.overlap = bool(slots and self.stream is not None and explicit == "1")

    def stage(self, tensors):
        """Stage data that depends on the current policy or replay decision."""
        return self(tensors)

    def __call__(self, tensors):
        return self.deliver(*self.submit(tensors))

    def submit(self, tensors):
        if tensors is None or self.device.type == "cpu":
            return tensors, None
        if self.stream is None:
            return tree_map_only(torch.Tensor, lambda t: t.to(self.device), tensors), None
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            tensors = tree_map_only(torch.Tensor, lambda t: t.pin_memory().to(self.device, non_blocking=True), tensors)
            ready = self.stream.record_event()
        return tensors, ready

    def deliver(self, tensors, ready):
        if ready is not None:
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(ready)
            tree_map_only(torch.Tensor, lambda t: t.record_stream(consumer), tensors)
        return tensors


def batches(source, device, *, region=nullcontext, stats=None):
    """Consume in order. Optional stats measure host waits without GPU barriers."""
    device = torch.device(device)
    slots = depth(device)
    transfer = Transfer(device, slots=slots)
    overlap = transfer.overlap

    def uploaded():
        iterator = _ordered(source, slots, device)
        try:
            for metadata, tensors in iterator:
                if not slots:
                    tensors = host_tensors(tensors)
                if overlap:
                    tensors = transfer.submit(tensors)
                yield metadata, tensors
        finally:
            iterator.close()

    iterator = _threaded(uploaded(), 1, device) if overlap else uploaded()
    try:
        while True:
            if stats is not None:
                start = perf_counter()
            with region("nanochat.data.packing"):
                item = next(iterator, None)
            if item is None:
                return
            metadata, tensors = item
            if stats is not None:
                stats["consumer_wait_s"] = stats.get("consumer_wait_s", 0.) + perf_counter() - start
                stats["batches"] = stats.get("batches", 0) + 1
            with region("nanochat.data.h2d"):
                result = transfer.deliver(*tensors) if overlap else transfer(tensors)
            yield metadata, result
    finally:
        iterator.close()


def pair_plan(example):
    return tuple((Matrix([ids]), Matrix([labels])) for ids, labels in example)


def pair_tensors(example):
    """Keep original host lists for exposure accounting and token counts."""
    return tuple((torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long))
                 for ids, labels in example)
