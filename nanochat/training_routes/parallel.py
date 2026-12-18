"""Synchronous replicated stage training. Sum gradients weighted by global target count."""
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from filelock import FileLock, Timeout


class StageGroup:
    def __init__(self, args):
        self.size = int(os.environ.get("WORLD_SIZE", "1"))
        if self.size < 1 or (self.size > 1 and args.parallel != "data"):
            raise ValueError("Multi-process stages require --parallel data")
        self.rank = 0
        self.device = torch.device(args.device)
        if self.size > 1:
            if args.device == "cuda":
                self.device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
                torch.cuda.set_device(self.device)
            dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
            self.rank = dist.get_rank()

    def close(self):
        if self.size > 1:
            dist.destroy_process_group()

    def check_contract(self, contract):
        if self.size > 1:
            contracts = [None] * self.size
            dist.all_gather_object(contracts, contract)
            if any(other != contract for other in contracts):
                raise ValueError("Stage inputs or hardware differ between ranks")

    def total(self, value):
        if self.size == 1:
            return int(value)
        result = torch.tensor(int(value), device=self.device, dtype=torch.long)
        dist.all_reduce(result)
        return result.item()

    def sync_gradients(self, model):
        if self.size > 1:
            for p in model.parameters():
                if p.requires_grad:
                    if p.grad is None:
                        raise RuntimeError("Missing stage gradient")
                    dist.all_reduce(p.grad)

    @contextmanager
    def lock(self, directory):
        lock = FileLock(str(directory / ".stage-training.lock"))
        try:
            if self.rank == 0:
                try:
                    lock.acquire(timeout=0)
                except Timeout:
                    pass
            if not self.total(lock.is_locked):
                raise Timeout(str(lock.lock_file))
            yield
        finally:
            if lock.is_locked:
                lock.release()
