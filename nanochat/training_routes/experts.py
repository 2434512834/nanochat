"""Single-device sparse dispatch. No token dropping or cross-rank routing."""
import torch
from torch import nn


class SparseExperts(nn.Module):
    def __init__(self, config, make_ffn):
        super().__init__()
        self.router = nn.Linear(config.n_embd, config.experts, bias=False)
        self.experts = nn.ModuleList(make_ffn(config) for _ in range(config.experts))
        self.shared = make_ffn(config) if config.shared_expert else None
        self.k = config.expert_top_k

    def forward(self, x, report=False):
        flat = x.flatten(0, -2)
        logits = self.router(flat.float())
        probabilities = logits.softmax(-1)
        weights, indices = probabilities.topk(self.k, dim=-1)
        # Keep the router derivative for top-1 dispatch.
        if self.k > 1:
            weights = weights / weights.sum(-1, keepdim=True)
        result = self.shared(flat) if self.shared is not None else torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == index)
            output = expert(flat.index_select(0, rows))
            weighted = output * weights[rows, slots, None].to(output.dtype)
            result = result.index_add(0, rows, weighted.to(result.dtype))
        if report:
            counts = torch.zeros_like(probabilities[0])
            counts.scatter_add_(0, indices.flatten(), torch.ones_like(weights).flatten())
            load = counts / indices.numel()
            balance = len(self.experts) * (load * probabilities.mean(0)).sum()
            z_loss = logits.logsumexp(-1).square().mean()
            return result.view_as(x), balance, z_loss
        return result.view_as(x)
