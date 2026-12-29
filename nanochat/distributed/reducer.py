"""DDP owns reduction. MuonAdamW still owns clipping, state and parameter gathers."""

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nanochat.optim import MuonAdamW


def _gloo_sum(group, bucket):
    # MuonAdamW.step handles Gloo SUM -> AVG after selecting local owners.
    # Finish the CPU reduction before returning a completed future so the hook
    # cannot leave a Python callback running during process-group teardown.
    grad = bucket.buffer()
    dist.all_reduce(grad, group=group)
    future = torch.futures.Future()
    future.set_result(grad)
    return future


class DDPMuonAdamW(MuonAdamW):
    """Use DDP-reduced buckets once, retaining the native per-rank state layout."""

    def _reduce_adamw(self, group, world_size):
        rank = dist.get_rank()
        inputs = {}
        for p in group["params"]:
            small = p.numel() < 1024
            grad = p.grad if small else p.grad.chunk(world_size, dim=0)[rank]
            # Clipping and the Gloo division must not mutate a view into a DDP bucket.
            inputs[p] = dict(future=None, grad_slice=grad.contiguous().clone(), is_small=small)
        return dict(param_infos=inputs)

    def _reduce_muon(self, group, world_size):
        if group.get("expert_local"):
            raise RuntimeError("rank-private expert gradients cannot use DDP")
        params = group["params"]
        size = (len(params) + world_size - 1) // world_size
        start = dist.get_rank() * size
        owned = params[start:start + size]
        # Even an empty owner must join the inherited parameter all-gather.
        chunk = params[0].grad.new_zeros((size, *params[0].shape))
        for dst, p in zip(chunk, owned):
            dst.copy_(p.grad)
        gather = chunk.new_empty((world_size * size, *params[0].shape))
        return dict(future=None, grad_chunk=chunk, stacked_grads=gather, chunk_size=size)


def wrap_ddp(model, optimizer, device, bucket_cap_mb):
    if type(optimizer) is not MuonAdamW or optimizer.state or optimizer.muon_update_chunk:
        raise ValueError("wrap a fresh, unchunked MuonAdamW before restoring state")
    if any(group.get("expert_local") for group in optimizer.param_groups):
        raise ValueError("DDP cannot broadcast rank-private expert parameters")
    wrapped = DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=False, bucket_cap_mb=bucket_cap_mb,
    )
    if dist.get_backend() == "gloo":
        wrapped.register_comm_hook(dist.group.WORLD, _gloo_sum)
    return wrapped, DDPMuonAdamW(optimizer.param_groups)
