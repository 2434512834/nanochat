"""FSDP2 block parameters with full-matrix owner updates, NCCL only.

The default world group is the single data/shard axis. Every block parameter
is an equally row-sharded matrix. AdamW tensors remain outside the FSDP units.
"""

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard

from nanochat.optim import MuonAdamW, muon_step_fused


def shard_blocks(model):
    if dist.get_backend() != "nccl":
        raise ValueError("FSDP2 block training requires the NCCL world group")
    mesh = DeviceMesh.from_group(dist.group.WORLD, "cuda", mesh_dim_names=("data",))
    for block in model.transformer.h:
        fully_shard(block, mesh=mesh, reshard_after_forward=True)
    # A common root coordinates prefetch and post-backward execution. The LM
    # head, embeddings and scalars remain replicas under the native AdamW path.
    replicas = {p for p in model.parameters() if not isinstance(p, DTensor)}
    fully_shard(model, mesh=mesh, ignored_params=replicas)


def _check_rows(tensor, world):
    if (not isinstance(tensor, DTensor) or tensor.placements != (Shard(0),)
            or tensor.ndim != 2 or tensor.size(0) % world
            or tensor.device_mesh.size() != world
            or tensor.to_local().shape != (tensor.size(0) // world, tensor.size(1))):
        raise ValueError("expected an equally row-sharded DTensor over the world group")


def rows_to_owners(tensors, world):
    """Transpose [matrix owner, slot, local rows, cols] into intact matrices."""
    slots = (len(tensors) + world - 1) // world
    rows, cols = tensors[0].shape
    local_rows = rows // world
    send = tensors[0].to_local().new_zeros((world * slots, local_rows, cols))
    for i, tensor in enumerate(tensors):
        _check_rows(tensor, world)
        send[i].copy_(tensor.to_local())
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send)
    # Source ranks are ordered by row position. Keep each matrix contiguous.
    return received.view(world, slots, local_rows, cols).transpose(0, 1).contiguous().view(slots, rows, cols)


def owners_to_rows(owned, world):
    """Inverse of rows_to_owners. Padding is dropped at copy-back."""
    slots, rows, cols = owned.shape
    send = owned.view(slots, world, rows // world, cols).transpose(0, 1).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send)
    return received.view(world * slots, rows // world, cols)


class BlockMuonAdamW(MuonAdamW):
    def _reduce_muon(self, group, world_size):
        # FSDP2 already averaged these gradients. Communicate ownership only.
        chunk = rows_to_owners([p.grad for p in group["params"]], world_size)
        return dict(future=None, grad_chunk=chunk, chunk_size=len(chunk))

    def _compute_muon(self, group, info, gather_list, rank):
        world = dist.get_world_size()
        params = group["params"]
        chunk = info["grad_chunk"]
        slots, rows, cols = chunk.shape
        count = min(slots, max(0, len(params) - rank * slots))
        weights = rows_to_owners(params, world)
        state = self.state[params[0]]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(chunk)
            reduced_shape = (slots, rows, 1) if rows >= cols else (slots, 1, cols)
            state["second_momentum_buffer"] = chunk.new_zeros(reduced_shape)
        if count:
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(self._muon_effective_lr(group["lr"], (rows, cols)))
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(
                chunk[:count], weights[:count], state["momentum_buffer"][:count],
                state["second_momentum_buffer"][:count], self._muon_momentum_t,
                self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                group["ns_steps"], -1 if rows >= cols else -2, group["use_bf16"], 0,
            )
        # Every rank, including ranks owning zero full matrices, receives rows.
        local = owners_to_rows(weights, world)
        for param, piece in zip(params, local):
            source = DTensor.from_local(piece, device_mesh=param.device_mesh,
                                        placements=param.placements, run_check=False)
            param.copy_(source)


def make_optimizer(optimizer):
    if type(optimizer) is not MuonAdamW or optimizer.state:
        raise ValueError("build FSDP2 optimizer before restoring owner states")
    for group in optimizer.param_groups:
        if group["kind"] == "muon":
            if group.get("block_rows") or group.get("block_splits") or group.get("expert_local"):
                raise ValueError("FSDP2 supports complete, shared matrices only")
            for p in group["params"]:
                _check_rows(p, dist.get_world_size())
        elif any(isinstance(p, DTensor) for p in group["params"]):
            raise ValueError("AdamW parameters must remain replicated outside the FSDP2 blocks")
    return BlockMuonAdamW(optimizer.param_groups)


@torch.no_grad()
def checkpoint_weights(model):
    """Materialize one tensor at a time, keeping a portable CPU copy on rank zero."""
    state = {}
    for name, value in model.state_dict().items():
        full = value.full_tensor() if isinstance(value, DTensor) else value
        if dist.get_rank() == 0:
            state[name] = full.detach().cpu()
        del full
    return state


def full_tensors(values):
    for value in values:
        yield value.full_tensor() if isinstance(value, DTensor) else value


def _local_view(param):
    if not isinstance(param, DTensor):
        return param
    local = param.detach().to_local()
    if param.grad is not None:
        local.grad = param.grad.detach().to_local()
    return local


class LocalDiagnostics:
    """Expose actual local storage for read-only BASE monitoring and probes."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def parameters(self):
        return (_local_view(p) for p in self.model.parameters())

    @property
    def param_groups(self):
        return [dict(group, params=[_local_view(p) for p in group["params"]])
                for group in self.optimizer.param_groups]

    def register_step_pre_hook(self, hook):
        return self.optimizer.register_step_pre_hook(lambda opt, args, kwargs: hook(self, args, kwargs))

    def register_step_post_hook(self, hook):
        return self.optimizer.register_step_post_hook(lambda opt, args, kwargs: hook(self, args, kwargs))
