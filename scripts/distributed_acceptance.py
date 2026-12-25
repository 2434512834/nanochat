"""Future torchrun-only acceptance of BASE communication and owner state.

Run separately from model training. Does not access training data or checkpoints.
"""

import argparse
import copy
import io
import json
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import nn

from nanochat.distributed.runtime import ddp_microbatch, prepare_optimizer
from nanochat.distributed.topology import ParallelConfig
from nanochat.optim import MuonAdamW, NonFiniteGradientError


class MatrixUnit(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(width))

    def forward(self, x, factor):
        return x + factor * self.weight.diagonal().sum()


class Probe(nn.Module):
    """Uneven matrix owners, an empty owner, replicated and row-sharded AdamW."""

    def __init__(self, world):
        super().__init__()
        self.transformer = nn.ModuleDict({"h": nn.ModuleList(
            [MatrixUnit(4 * world) for _ in range(world + 1)] + [MatrixUnit(2 * world)]
        )})
        self.table = nn.Parameter(torch.zeros(32 * world, 32))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, y, loss_reduction):
        if loss_reduction != "sum":
            raise ValueError("the probe expects loss sums")
        value = self.bias.sum() + self.table.sum()
        for index, block in enumerate(self.transformer.h):
            value = block(value, index + 1)
        return value * (x * y).sum()

    def optimizer(self):
        muon = dict(kind="muon", momentum=0.95, beta2=0.9, lr=0.01, weight_decay=0.01,
                    use_bf16=False, ns_steps=5)
        return MuonAdamW([
            dict(muon, params=[block.weight for block in self.transformer.h][:-1]),
            dict(muon, params=[self.transformer.h[-1].weight]),
            dict(kind="adamw", params=[self.table, self.bias], lr=0.001,
                 weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8),
        ])


def _same(actual, expected, key):
    if isinstance(actual, torch.Tensor):
        if (actual.shape != expected.shape or actual.dtype != expected.dtype
                or not torch.equal(actual.contiguous().view(-1).view(torch.uint8),
                                   expected.contiguous().view(-1).view(torch.uint8))):
            raise AssertionError(f"tensor mismatch at {key}")
    elif isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f"keys differ at {key}")
        for name in actual:
            _same(actual[name], expected[name], f"{key}.{name}")
    elif isinstance(actual, (list, tuple)):
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            _same(a, b, f"{key}.{index}")
    elif actual != expected:
        raise AssertionError(f"value mismatch at {key}")


def _configuration_probes(world):
    for extra in ({"fsdp": True, "reducer": "ddp"}, {"tensor_parallel": 2}, {"pipeline_parallel": 2},
                  {"context_parallel": 2}, {"sequence_parallel": 2}, {"distributed_checkpoint": False},
                  {"expert_parallel": world, "reducer": "ddp"}, {"nodes": world + 1},
                  {"expert_parallel": True}, {"reducer": "other"}):
        try:
            ParallelConfig(data_parallel=world, **extra)
        except ValueError:
            continue
        raise AssertionError(f"accepted unsupported topology {extra}")


def _run(device, fsdp):
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2 or world & (world - 1):
        raise ValueError("this exact binary-fraction probe requires 2, 4, 8, ... workers")
    _configuration_probes(world)
    config = ParallelConfig(data_parallel=world, reducer="native" if fsdp else "ddp", fsdp=fsdp)
    if fsdp:
        from nanochat.distributed.fsdp import full_tensors, owners_to_rows, rows_to_owners, shard_blocks

    def prepare(candidate):
        if fsdp:
            shard_blocks(candidate)
            matrices = [block.weight for block in candidate.transformer.h][:-1]
            owned = rows_to_owners(matrices, world)
            rows = owners_to_rows(owned, world)
            for i, tensor in enumerate(matrices):
                _same(rows[i], tensor.to_local(), f"row roundtrip {i}")
        return prepare_optimizer(config, candidate, candidate.optimizer(), device)

    def weights(candidate):
        state = candidate.state_dict()
        if not fsdp:
            return state
        return dict(zip(state, full_tensors(state.values()), strict=True))

    reference = Probe(world).to(device)
    candidate = copy.deepcopy(reference)
    native = reference.optimizer()
    wrapped, ddp = prepare(candidate)
    for step in range(4):
        if step == 2:
            buffer = io.BytesIO()
            torch.save((weights(candidate), ddp.state_dict()), buffer)
            buffer.seek(0)
            model_state, state = torch.load(buffer, map_location=device, weights_only=True)
            candidate = Probe(world).to(device)
            candidate.load_state_dict(model_state)
            wrapped, ddp = prepare(candidate)
            ddp.load_state_dict(state, require_initialized=True)
        for optimizer in (native, ddp):
            optimizer.zero_grad(set_to_none=True)
            optimizer.set_gradient_policy(None if step < 2 else 0.5)
        for micro in range(2):
            x = torch.tensor([rank + 1.0, step + 1.0], device=device)
            y = torch.tensor([1.0, float(rank % 2)] if micro == 0 else [2.0 * (rank % 2), 0.0], device=device)
            loss = reference(x, y, loss_reduction="sum")
            (loss / 4).backward()
            if fsdp:
                result = wrapped(x, y, loss_reduction="sum")
                (result / 4).backward()
            else:
                result = ddp_microbatch(wrapped, x, y, None, {}, 4, sync=micro == 1,
                                        reset_positions=False, profile=False)
            _same(result, loss.detach(), f"step.{step}.loss.{micro}")
        # Check the gradient before normalization, independently of either optimizer.
        expected = sum((1 + 2 * (r % 2)) * (r + 1) + (step + 1) * (r % 2) for r in range(world)) / 4
        if fsdp:
            expected = ((1 + 2 * (rank % 2)) * (rank + 1) + (step + 1) * (rank % 2)) / 4
        elif dist.get_backend() != "gloo":
            expected /= world
        if candidate.bias.grad.item() != expected:
            raise AssertionError("wrong AdamW gradient before owner reduction")
        # Uneven valid-token counts, normalized only after the complete window.
        scale = (4 * world) / sum(1 + 2 * (r % 2) for r in range(world))
        for module in (reference, candidate):
            for param in module.parameters():
                param.grad.mul_(scale)
        before = candidate.table.detach().clone()
        with torch.compiler.set_stance("force_eager") if device.type == "cuda" else nullcontext():
            native.step()
            ddp.step()
        if torch.equal(before, candidate.table):
            raise AssertionError("silent zero update")
        _same(weights(candidate), reference.state_dict(), f"step.{step}.weights")
        _same(ddp.state_dict(), native.state_dict(), f"step.{step}.optimizer")
        _same(ddp.last_step_stats, native.last_step_stats, f"step.{step}.stats")
    # One bad input must stop all owners before model/optimizer mutation.
    previous = copy.deepcopy((weights(candidate), ddp.state_dict()))
    if rank == world - 1:
        candidate.bias.grad.fill_(float("inf"))
    try:
        ddp.step()
    except NonFiniteGradientError:
        _same((weights(candidate), ddp.state_dict()), previous, "rejected_nonfinite")
    else:
        raise AssertionError("nonfinite gradients accepted")
    dist.barrier()
    if rank == 0:
        print(json.dumps({"status": "PASS", "device": device.type, "world": world,
                          "mode": "fsdp2" if fsdp else "ddp",
                          "scope": "synthetic vs native optimizer, in-memory owner reload only"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--fsdp", action="store_true")
    args = parser.parse_args()
    if args.fsdp and args.device != "cuda":
        parser.error("FSDP2 requires NCCL/CUDA")
    device = torch.device("cpu")
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        _run(device, args.fsdp)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
