"""Reduce training metrics only when ranks need to communicate."""

import torch
import torch.distributed as dist


def sum_cpu_counters(values, *, distributed, device):
    counters = [int(value) for value in values]
    if not distributed:
        return counters
    tensor = torch.tensor(counters, dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def max_across_ranks(values, *, distributed, device):
    """Use the slowest rank for timings and the largest memory footprint."""
    if not distributed:
        return values
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()
