"""Deterministic distributed index sharding helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence


class _PaddedShard(Sequence):
    def __init__(self, indices, dataset_size):
        self.indices = indices
        self.dataset_size = dataset_size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _PaddedShard(self.indices[index], self.dataset_size)
        return self.indices[index] % self.dataset_size


def padded_distributed_indices(dataset_size, world_size, rank):
    """Return an equal-length shard plus the global tail-padding count.

    The padding policy matches a conventional distributed sampler: every
    original index appears once, then at most ``world_size - 1`` leading
    indices are repeated so all ranks execute the same number of samples.
    """
    for name, value in (
        ("dataset_size", dataset_size),
        ("world_size", world_size),
        ("rank", rank),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if dataset_size < 1:
        raise ValueError("dataset_size must be positive")
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    if dataset_size < world_size:
        raise ValueError(
            "dataset_size must be at least world_size to avoid ranks that only "
            "train on duplicated padding examples"
        )

    samples_per_rank = math.ceil(dataset_size / world_size)
    total_size = samples_per_rank * world_size
    padding_count = total_size - dataset_size
    shard = _PaddedShard(range(rank, total_size, world_size), dataset_size)
    if len(shard) != samples_per_rank:
        raise RuntimeError("distributed shard construction produced an unequal shard")
    return shard, padding_count
