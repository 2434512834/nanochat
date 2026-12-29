"""One ordered producer per iterator. Reuse clean CPU interpreters across short updates."""
import atexit
from contextlib import contextmanager
import mmap
from multiprocessing.connection import Connection
from multiprocessing.reduction import send_handle
import os
import pickle
from queue import Empty, Full, LifoQueue
import socket
import subprocess
import sys
from threading import Condition, Thread, current_thread

import numpy as np
import torch
from torch.utils._pytree import tree_map_only

from .prefetch import Ring, create_memfd, low_watermark, memory_limits
from .prefetch_budget import Budget


_idle = LifoQueue(maxsize=1)


def _close(proc, conn):
    conn.close()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


@atexit.register
def _shutdown():
    try:
        _close(*_idle.get_nowait())
    except Empty:
        pass


@contextmanager
def worker(fd):
    try:
        proc, conn = _idle.get_nowait()
    except Empty:
        parent, child = socket.socketpair()
        with parent, child:
            proc = subprocess.Popen(
                [sys.executable, "-c", "from nanochat.prefetch_worker import main; main()", str(child.fileno())],
                pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
            conn = Connection(parent.detach())
    try:
        send_handle(conn, fd, proc.pid)
        yield conn
        if conn.recv() != "closed":
            raise RuntimeError("Prefetch worker failed to close its mapping")
    except BaseException:
        _close(proc, conn)
        raise
    else:
        try:
            _idle.put_nowait((proc, conn))
        except Full:
            _close(proc, conn)


def decode(data):
    meta, tensors = pickle.loads(data)
    return pickle.loads(meta), tree_map_only(np.ndarray, torch.from_numpy, tensors)


def ordered(source, slots):
    with Budget() as budget:
        fd = create_memfd("nanochat-stage")
        try:
            capacity = budget.rank_limit - budget.rank_limit % mmap.PAGESIZE
            os.ftruncate(fd, capacity or budget.rank_limit)
            with mmap.mmap(fd, 0) as mapping:
                yield from pump(iter(source), slots, fd, Ring(mapping), budget)
        finally:
            os.close(fd)


def pump(source, slots, fd, ring, budget):
    low = low_watermark(slots)
    cond = Condition()
    used = count = 0
    stopped = done = waiting = False
    direct = error = None

    def produce():
        nonlocal used, count, done, error, direct
        try:
            with worker(fd) as conn:
                pressure = False
                index = 0
                while True:
                    with cond:
                        if stopped:
                            conn.send(None)
                            return
                    item = next(source, None)
                    if item is None:
                        conn.send(None)
                        return
                    meta, plan = item
                    # Never deserialize parent-side objects (or import their classes) in the worker.
                    plan = tree_map_only(torch.Tensor, lambda t: t.detach().numpy(), plan)
                    conn.send((pickle.dumps(meta, protocol=5), plan))
                    del item, meta, plan
                    needed = conn.recv()
                    if type(needed) is not int:
                        raise RuntimeError(f"CPU prefetch worker failed: {needed}")
                    if index % 32 == 0:
                        total, available = memory_limits()
                        pressure = available < total // 5
                    index += 1
                    with cond:
                        while not stopped:
                            if not pressure and used + needed <= len(ring.buf) and budget.resize(used + needed):
                                used += needed
                                break
                            # Never deadlock a nested consumer behind its own outer queue.
                            # Under pressure bypass buffering only on an explicit request.
                            if waiting and count == 0:
                                conn.send("direct")
                                direct = conn.recv_bytes()
                                cond.notify_all()
                                cond.wait_for(lambda: stopped or direct is None)
                                if stopped:
                                    conn.send(None)
                                    return
                                break
                            cond.wait()
                        if stopped:
                            conn.send("cancel")
                            return
                        if not used:
                            continue
                    conn.send("write")
                    reply = conn.recv()
                    if reply is not True:
                        raise RuntimeError(f"CPU prefetch worker failed: {reply}")
                    with cond:
                        count += 1
                        cond.notify_all()
                        if count >= slots:
                            cond.wait_for(lambda: stopped or count <= low)
        except BaseException as exc:
            error = exc
        finally:
            try:
                if hasattr(source, "close"):
                    source.close()
            except BaseException as exc:
                error = exc
            with cond:
                done = True
                cond.notify_all()

    thread = Thread(target=produce, name="train-input", daemon=True)
    thread.start()
    try:
        while True:
            with cond:
                waiting = True
                cond.notify_all()
                cond.wait_for(lambda: done or count or direct is not None)
                waiting = False
                if direct is not None:
                    data, direct = direct, None
                elif count:
                    data, consumed = ring.pop()
                    used -= consumed
                    count -= 1
                    budget.resize(used)
                else:
                    if error is not None:
                        raise error
                    return
                cond.notify_all()
            yield decode(data)
            del data
    finally:
        with cond:
            stopped = True
            cond.notify_all()
        if current_thread() is not thread:
            thread.join()
