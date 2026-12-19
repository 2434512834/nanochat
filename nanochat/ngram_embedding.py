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
