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

    def sum_float(self, value):
        if self.size == 1:
            return float(value)
        result = torch.tensor(value, device=self.device, dtype=torch.float64)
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


class TensorShards(torch.nn.Module):
    """Single-process column/row FFN partition with differentiable device transfers."""
    def __init__(self, mlp, devices):
        super().__init__()
        import copy
        if mlp.c_fc.out_features < len(devices):
            raise ValueError("More tensor shards than hidden units")
        self.parts = torch.nn.ModuleList()
        for i, device in enumerate(devices):
            part = copy.copy(mlp)
            part._modules = mlp._modules.copy()
            for key, axis in (("c_fc", 0), ("c_gate", 0), ("c_proj", 1)):
                linear = getattr(mlp, key)
                if linear is None:
                    continue
                weight = linear.weight.tensor_split(len(devices), dim=axis)[i]
                with torch.device("meta"):
                    layer = type(linear)(weight.size(1), weight.size(0), bias=False)
                layer.weight = torch.nn.Parameter(weight.detach().to(device, copy=True).contiguous(),
                                                  requires_grad=linear.weight.requires_grad)
                setattr(part, key, layer)
            self.parts.append(part)

    def forward(self, x):
        result = None
        for part in self.parts:
            out = part(x.to(part.c_fc.weight.device)).to(x.device)
            result = out if result is None else result + out
        return result


def shard_ffns(model, mode, devices):
    """Apply after loading and before constructing the stage optimizer."""
    from .experts import SparseExperts
    if mode not in ("tp", "ep") or len(devices) < 2:
        raise ValueError("Choose tp or ep and at least two devices")
    for block in model.transformer.h:
        mlp = block.mlp
        if mode == "ep":
            if not isinstance(mlp, SparseExperts) or len(mlp.experts) < len(devices):
                raise ValueError("EP needs at least one routed expert per device")
            for index, expert in enumerate(mlp.experts):
                expert.to(devices[index % len(devices)])
        elif isinstance(mlp, SparseExperts):
            raise ValueError("Dense TP requires dense FFNs. Use EP for MoE.")
        else:
            block.mlp = TensorShards(mlp, devices)


def checkpoint_weights(model):
    """Publish canonical unsharded weights so inference needs no training topology."""
    state = model.state_dict()
    for name, module in model.named_modules():
        if not isinstance(module, TensorShards):
            continue
        for key, axis in (("c_fc", 0), ("c_gate", 0), ("c_proj", 1)):
            if getattr(module.parts[0], key) is None:
                continue
            pieces = [state.pop(f"{name}.parts.{i}.{key}.weight").cpu()
                      for i in range(len(module.parts))]
            state[f"{name}.{key}.weight"] = torch.cat(pieces, dim=axis)
    return state
