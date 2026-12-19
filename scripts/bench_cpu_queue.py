"""WSL single-GPU experiment. Set QUEUE_DEPTH to 0 (stock), -1 (async), or batch count."""
import json
import multiprocessing as mp
import os
import pickle
import runpy
import time
import traceback
from pathlib import Path

import torch
from nanochat import dataloader as dl

stock = dl.tokenizing_distributed_data_loader_with_state_bos_bestfit


def pss(pid):
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        if line.startswith("Pss:"):
            return round(int(line.split()[1]) / 1024, 2)


def produce(args, kwargs, queue, slots, filled, depth):
    try:
        loader = stock(*args, **kwargs)
        count = 0
        while True:
            slots.acquire()
            x, y, state, *docs = next(loader)
            # Serialize before advancing the loader, which reuses its buffers.
            payload = pickle.dumps((x.numpy(), y.numpy(), state, [d.numpy() for d in docs]), protocol=5)
            queue.put(payload)
            count += 1
            if count == depth:
                filled.set()
    except Exception:
        queue.put(traceback.format_exc())
        filled.set()


def main():
    depth = int(os.environ["QUEUE_DEPTH"])
    assert torch.cuda.device_count() == 1 and int(os.getenv("WORLD_SIZE", "1")) == 1
    stats = dict(depth=depth, fetch_ms=[], memory=[])

    def loader(*args, **kwargs):
        if kwargs.get("split") != "train":
            yield from stock(*args, **kwargs)
            return
        start = time.perf_counter()
        device = kwargs["device"]
        if depth:
            kwargs["device"] = "cpu"
        if depth > 0:
            ctx = mp.get_context("spawn")
            queue = ctx.Queue(depth)
            slots = ctx.BoundedSemaphore(depth)
            filled = ctx.Event()
            worker = ctx.Process(target=produce, args=(args, kwargs, queue, slots, filled, depth), daemon=True)
            worker.start()
        else:
            it = stock(*args, **kwargs)
        try:
            if depth > 0 and not filled.wait(90):
                raise TimeoutError("CPU producer did not fill the queue")
            while True:
                t = time.perf_counter()
                if depth > 0:
                    payload = queue.get(timeout=60)
                    slots.release()
                    if isinstance(payload, str):
                        raise RuntimeError(payload)
                    x, y, state, docs = pickle.loads(payload)
                    x, y = torch.from_numpy(x), torch.from_numpy(y)
                    docs = [torch.from_numpy(d) for d in docs]
                else:
                    x, y, state, *docs = next(it)
                if depth:
                    x, y = torch.stack((x, y)).pin_memory().to(device, non_blocking=True).unbind()
                    docs = [d.pin_memory().to(device, non_blocking=True) for d in docs]
                stats["fetch_ms"].append((time.perf_counter() - t) * 1000)
                step = len(stats["fetch_ms"])
                if step == 1:
                    stats["first_s"] = time.perf_counter() - start
                    stats["payload_bytes"] = len(payload) if depth > 0 else 0
                if step in (1, 501, 1001):
                    stats["memory"].append([pss(os.getpid()), pss(worker.pid) if depth > 0 else 0])
                yield x, y, state, *docs
        finally:
            if depth > 0:
                worker.terminate()
                worker.join()
                queue.close()
            else:
                it.close()

    dl.tokenizing_distributed_data_loader_with_state_bos_bestfit = loader
    runpy.run_module("scripts.base_train", run_name="__main__")
    Path(os.environ["BENCH_STATS"]).write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
