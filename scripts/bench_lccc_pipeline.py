"""Single-GPU LCCC experiment. Run as a module with normal base_train arguments."""
import json
import os
import runpy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import nanochat.checkpoint_manager as ckpt
import nanochat.dataloader as dl
import nanochat.loss_eval as loss_eval
from nanochat.gpt import GPT


def main():
    mode = os.getenv("TRANSFER", "default")
    ns = int(os.getenv("MUON_STEPS", "5"))
    assert mode in ("default", "async", "prefetch") and ns in (3, 5)
    assert torch.cuda.device_count() == 1 and int(os.getenv("WORLD_SIZE", "1")) == 1
    stats = dict(mode=mode, ns=ns, validation=[], checkpoint=[], fetch=[])
    original = dl.tokenizing_distributed_data_loader_with_state_bos_bestfit
    setup = GPT.setup_optimizer

    def optimizer(*args, **kwargs):
        opt = setup(*args, **kwargs)
        for group in opt.param_groups:
            if group["kind"] == "muon":
                group["ns_steps"] = ns
        return opt

    def timed(module, name, key):
        func = getattr(module, name)

        def call(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            stats[key].append(time.perf_counter() - start)
            return result
        setattr(module, name, call)

    def loader(*args, **kwargs):
        if kwargs.get("split") != "train":
            yield from original(*args, **kwargs)
            return
        device = kwargs["device"]
        if mode != "default":
            kwargs["device"] = "cpu"
        it = original(*args, **kwargs)

        def prepare():
            batch = next(it)
            if mode == "default":
                return batch
            x, y, state, *docs = batch
            # A distinct pinned allocation per batch prevents generator reuse
            # from overwriting an in-flight asynchronous copy.
            return torch.stack((x, y)).pin_memory(), state, [d.pin_memory() for d in docs]

        pool = ThreadPoolExecutor(1) if mode == "prefetch" else None
        future = None
        try:
            while True:
                start = time.perf_counter()
                batch = future.result() if future else prepare()
                if pool:
                    future = pool.submit(prepare)
                if mode != "default":
                    buf, state, docs = batch
                    x, y = buf.to(device, non_blocking=True).unbind()
                    batch = x, y, state, *(d.to(device, non_blocking=True) for d in docs)
                stats["fetch"].append(1000 * (time.perf_counter() - start))
                stats["cache"] = batch[2].get("row_group_cache_stats")
                yield batch
        finally:
            if pool:
                pool.shutdown()
            it.close()

    timed(ckpt, "save_checkpoint", "checkpoint")
    timed(loss_eval, "evaluate_bpb", "validation")
    GPT.setup_optimizer = optimizer
    dl.tokenizing_distributed_data_loader_with_state_bos_bestfit = loader
    runpy.run_module("scripts.base_train", run_name="__main__")
    stats["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    Path(os.environ["BENCH_STATS"]).write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
