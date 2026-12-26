"""Reference sparse dispatch in a shared low-dimensional space."""
import torch
from torch import nn

from nanochat.training_routes.experts import weight_expert_output


class LatentMoE(nn.Module):
    def __init__(self, dim, latent_dim, experts=4, top_k=2):
        super().__init__()
        if not 1 <= top_k <= experts or not 0 < latent_dim < dim:
            raise ValueError("Invalid expert count, top_k or bottleneck width")
        self.top_k = top_k
        self.down = nn.Linear(dim, latent_dim)
        self.router = nn.Linear(latent_dim, experts)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU(),
                          nn.Linear(latent_dim, latent_dim)) for _ in range(experts)
        )
        self.up = nn.Linear(latent_dim, dim, bias=False)

    def forward(self, x):
        z = self.down(x.reshape(-1, x.size(-1)))
        # Keep full-softmax probabilities so top-1 routing still trains the gate.
        weights, routes = self.router(z).float().softmax(-1).topk(self.top_k)
        out = torch.zeros_like(z)
        for i, expert in enumerate(self.experts):
            rows, slots = torch.where(routes == i)
            if rows.numel():
                values = weight_expert_output(expert(z[rows]), weights[rows, slots, None])
                out.index_add_(0, rows, values)
        return self.up(out).reshape_as(x)
