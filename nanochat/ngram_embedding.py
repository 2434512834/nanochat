"""Causal hashed bigram embedding. No lookup contribution at sequence boundaries."""
import torch
from torch import nn


class BigramEmbedding(nn.Embedding):
    def forward(self, ids, starts, previous):
        first = torch.zeros_like(ids[:, :1]) if previous is None else previous
        left = torch.cat((first, ids[:, :-1]), dim=1)
        buckets = (left.long() * 1000003 + ids.long()).remainder(self.num_embeddings)
        values = super().forward(buckets)
        if previous is None:
            values = torch.cat((values[:, :1] * 0, values[:, 1:]), dim=1)
        if starts is not None:
            values = values.masked_fill(starts.unsqueeze(-1), 0)
        return values


class MultiScaleNgramEmbedding(nn.Module):
    """Sum independent hashed tables for orders 2 through max_order.

    For chunked input prepend max_order - 1 context tokens and their starts.
    """

    def __init__(self, buckets, dim, max_order=3):
        super().__init__()
        if max_order < 2 or buckets < 1:
            raise ValueError("Expected positive buckets and max_order >= 2")
        self.tables = nn.ModuleList(nn.Embedding(buckets, dim) for _ in range(max_order - 1))

    def forward(self, ids, starts=None):
        valid = torch.ones_like(ids, dtype=torch.bool)
        boundary = torch.zeros_like(valid) if starts is None else starts.bool().clone()
        boundary[:, :1] = True
        left = hashes = ids.long()
        result = 0
        for table in self.tables:
            left = nn.functional.pad(left[:, :-1], (1, 0))
            hashes = (left * 1000003 + hashes * 9176).remainder(table.num_embeddings)
            valid = valid & ~boundary
            boundary = nn.functional.pad(boundary[:, :-1], (1, 0))
            result = result + table(hashes).masked_fill(~valid.unsqueeze(-1), 0)
        return result
