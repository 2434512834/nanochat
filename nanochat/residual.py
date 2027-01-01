"""Four-stream residual operators for the Qwen4 profile."""
import torch
import torch.nn.functional as F
from torch import nn


class StreamGate(nn.Module):
    """Read four normalized streams and compute a token-dependent write gain."""

    def __init__(self, width, *, read_only=False, eps=1e-6):
        super().__init__()
        from nanochat.attention_common import Linear
        streams = 4
        rank = max(1, width // 8)
        self.scale = nn.Parameter(torch.ones(streams, width))
        self.down = Linear(streams * width, rank, bias=False)
        self.up = Linear(rank, streams * width, bias=False)
        self.inject = None if read_only else Linear(streams * width, streams, bias=False)
        self.eps = eps

    def forward(self, streams):
        normalized = F.rms_norm(streams.float(), (streams.size(-1),), eps=self.eps)
        normalized = (normalized * self.scale).to(streams.dtype)
        flat = normalized.flatten(-2)
        gates = self.up(F.silu(self.down(flat) / 4)).reshape_as(streams).sigmoid()
        read = (normalized * gates).mean(-2)
        if self.inject is None:
            return read
        return read, (2 * (self.inject(flat) / 4).sigmoid()).unsqueeze(-1)

    def reset_parameters(self):
        nn.init.ones_(self.scale)
        for projection in (self.down, self.up, self.inject):
            if projection is not None:
                # Qwen4 initializes ordinary linear projections with a normal
                # distribution; its zero-centered RMSNorm weight starts at zero,
                # which is equivalent to our multiplicative scale of one.
                nn.init.normal_(projection.weight, mean=0.0, std=0.02)
