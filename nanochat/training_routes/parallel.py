"""Process groups, shared counters and model partitioning for stage training."""
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from nanochat.training_routes.metric_reduction import sum_cpu_counters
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
        return self.totals((value,))[0]

    def totals(self, values):
        return sum_cpu_counters(values, distributed=self.size > 1, device=self.device)

    def sum_float(self, value):
        if self.size == 1:
            return float(value)
        result = torch.tensor(value, device=self.device, dtype=torch.float64)
        dist.all_reduce(result)
        return result.item()

    @torch.no_grad()
    def sync_gradients(self, model):
        """Sum full gradients for callers using a replicated optimizer."""
        if self.size > 1:
            private = getattr(model, "expert_parallel", False)
            params = [(name, p) for name, p in model.named_parameters() if p.requires_grad
                      and not (private and ".mlp.experts." in name)]
            missing = next((name for name, p in params if p.grad is None), None)
            if self.total(int(missing is not None)):
                raise RuntimeError(f"Missing stage gradient: {missing or 'on a peer rank'}")
            for _, p in params:
                # Dense collectives sum storage positions. Ranks may use different
                # strides, and gaps in a view can belong to unrelated gradients.
                grad = p.grad
                reduced = grad.contiguous() if grad.layout == torch.strided else grad
                dist.all_reduce(reduced)
                if reduced is not grad:
                    grad.copy_(reduced)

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
            if not isinstance(mlp, SparseExperts) and model.config.experts:
                continue
            if not isinstance(mlp, SparseExperts) or len(mlp.experts) < len(devices):
                raise ValueError("EP needs at least one routed expert per device")
            for index, expert in enumerate(mlp.experts):
                expert.to(devices[index % len(devices)])
        elif isinstance(mlp, SparseExperts):
            raise ValueError("Dense TP requires dense FFNs. Use EP for MoE.")
        else:
            block.mlp = TensorShards(mlp, devices)


def expert_shard_range(experts, group):
    if group.size < 2 or not experts or experts % group.size:
        raise ValueError("Expert parallelism needs an equal nonempty expert partition per rank")
    if not 0 <= group.rank < group.size:
        raise ValueError("Invalid rank for expert parallelism")
    width = experts // group.size
    start = group.rank * width
    return start, start + width


def partition_experts(model, state, group):
    """Keep the owned experts. A fresh meta model has no state to remap."""
    from .experts import SparseExperts

    start, stop = expert_shard_range(model.config.experts, group)
    if getattr(model, "expert_parallel", False):
        raise ValueError("Invalid rank or already partitioned model")
    layers = {name + ".experts.": module for name, module in model.named_modules()
              if isinstance(module, SparseExperts)}
    if not layers or any(len(layer.experts) != model.config.experts for layer in layers.values()):
        raise ValueError("Expert partition requires the complete model layout")

    # Validate global keys and shapes, including experts this rank drops.
    if state is not None:
        for prefix, layer in layers.items():
            expected = {prefix + key: tensor.shape for key, tensor in layer.experts.state_dict().items()}
            actual = {key for key in state if key.startswith(prefix)}
            if expected.keys() != actual:
                raise ValueError(f"Incomplete expert checkpoint for {prefix}")
            if any(not isinstance(state[key], torch.Tensor) or state[key].shape != shape
                   for key, shape in expected.items()):
                raise ValueError(f"Invalid expert checkpoint shape for {prefix}")

    for prefix, module in layers.items():
        module.experts = module.experts[start:stop]
        module.expert_start = start
        module.sharded = True
        if state is None:
            continue
        owned = {}
        for key in list(state):
            if key.startswith(prefix):
                index, suffix = key[len(prefix):].split(".", 1)
                ordinal = int(index)
                tensor = state.pop(key)
                if start <= ordinal < stop:
                    owned[f"{prefix}{ordinal - start}.{suffix}"] = tensor
        state.update(owned)
    model.expert_parallel = True


@torch.no_grad()
def clip_expert_gradients(model, max_norm):
    # Shared gradients were already summed. Count them once but let every
    # replica veto a nonfinite update in the same collective as the experts.
    rank = dist.get_rank()
    owned, replicas = [], []
    for name, p in model.named_parameters():
        if p.grad is not None:
            target = owned if rank == 0 or ".mlp.experts." in name else replicas
            target.append(p.grad)
    if owned or replicas:
        # Even a representable FP32 norm can overflow when squared.
        norms = torch.stack(torch._foreach_norm(owned + replicas, 2, dtype=torch.float64))
        total = norms[:len(owned)].square().sum()
        if replicas:
            total.masked_fill_(~norms[len(owned):].isfinite().all(), torch.inf)
    else:
        total = next(model.parameters()).new_zeros((), dtype=torch.float64)
    dist.all_reduce(total)
    norm = total.sqrt().float()
    scale = (max_norm / (norm + 1e-6)).clamp_max(1.)
    if not (norm.isfinite() & (scale >= torch.finfo(torch.float32).tiny)):
        raise ValueError("Nonfinite distributed gradient norm or unsafe clip coefficient")
    for grad in owned + replicas:
        grad.mul_(scale)
    return norm


@torch.no_grad()
def rollout_weights(model, *, host_experts=False):
    """Reconstruct global expert keys on every sampling rank, in collective order."""
    state = model.state_dict()
    if not getattr(model, "expert_parallel", False):
        return state
    world = dist.get_world_size()
    width = model.config.experts // world
    for key in list(state):
        if ".mlp.experts." not in key:
            continue
        stem, tail = key.split(".experts.")
        index, suffix = tail.split(".", 1)
        local = state.pop(key).contiguous()
        pieces = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(pieces, local)
        for owner in range(world):
            # A queue snapshot is serialized on the host. Finish each transfer
            # before reusing device memory for the next expert tensor.
            global_key = f"{stem}.experts.{owner*width+int(index)}.{suffix}"
            state[global_key] = pieces[owner].cpu() if host_experts else pieces[owner]
        del pieces
    return state


@torch.no_grad()
def rollout_model(model):
    """Read-only policy for independent decoding. Never create optimizer slots for remote experts."""
    if not getattr(model, "expert_parallel", False):
        return model
    from nanochat.gpt import GPT
    with torch.device("meta"):
        policy = GPT(model.config)
    policy.load_state_dict(rollout_weights(model), assign=True)
    policy.init_rotary_embeddings()
    policy.configure_attention_backend(model.get_device(), model.attention_backend)
    return policy.requires_grad_(False).eval()


def checkpoint_weights(model):
    """Publish canonical unsharded weights so inference needs no training topology."""
    state = model.state_dict()
    if getattr(model, "expert_parallel", False):
        # Gather one tensor at a time, retaining a portable CPU copy only on rank zero.
        rank, world = dist.get_rank(), dist.get_world_size()
        width = model.config.experts // world
        for key in list(state):
            if ".mlp.experts." not in key:
                continue
            stem, tail = key.split(".experts.")
            index, suffix = tail.split(".", 1)
            local = state.pop(key).contiguous()
            parts = [torch.empty_like(local) for _ in range(world)] if rank == 0 else None
            dist.gather(local, gather_list=parts, dst=0)
            if parts is not None:
                for owner, tensor in enumerate(parts):
                    state[f"{stem}.experts.{owner*width+int(index)}.{suffix}"] = tensor.cpu()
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
