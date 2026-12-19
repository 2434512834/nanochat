"""CPU-only stage tensor construction. No model, tokenizer, dataset or CUDA imports."""
import mmap
import os
import pickle
import sys
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.reduction import recv_handle

from nanochat.prefetch import Ring


@dataclass
class Matrix:
    rows: object


@dataclass
class Supervised:
    rows: object
    masks: object
    documents: object
    regions: object


def arrays(plan):
    import numpy as np
    if isinstance(plan, Matrix):
        return np.asarray(plan.rows, dtype=np.int64)
    if isinstance(plan, Supervised):
        ids = np.asarray(plan.rows, dtype=np.int64)
        targets = ids[:, 1:].copy()
        targets[~np.asarray(plan.masks, dtype=bool)[:, 1:]] = -1
        docs = None if plan.documents is None else np.asarray(plan.documents, dtype=np.int32)[:, :-1].copy()
        regions = None if plan.regions is None else np.asarray(plan.regions, dtype=np.int64)[:, 1:].copy()
        return ids[:, :-1].astype(np.int32), targets, docs, regions
    if isinstance(plan, tuple):
        return tuple(map(arrays, plan))
    if isinstance(plan, list):
        return list(map(arrays, plan))
    if isinstance(plan, dict):
        return {k: arrays(v) for k, v in plan.items()}
    return plan


def serve(conn, mapping):
    ring = Ring(mapping)
    while True:
        request = conn.recv()
        if request is None:
            return
        metadata, plan = request
        data = pickle.dumps((metadata, arrays(plan)), protocol=5)
        del request, metadata, plan
        conn.send(ring.frame_size(len(data)))
        action = conn.recv()
        if action == "cancel":
            return
        if action == "direct":
            conn.send_bytes(data)
        else:
            ring.put(data)
            conn.send(True)
        del data


def main():
    with Connection(int(sys.argv[1])) as conn:
        while True:
            try:
                fd = recv_handle(conn)
            except EOFError:
                return
            try:
                with mmap.mmap(fd, 0) as mapping:
                    serve(conn, mapping)
                conn.send("closed")
            except (BrokenPipeError, EOFError):
                return
            except Exception:
                conn.send(traceback.format_exc())
                return
            finally:
                os.close(fd)

