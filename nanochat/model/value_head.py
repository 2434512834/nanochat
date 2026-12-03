"""Optional sequence-level critic helpers for the on-policy REINFORCE loop."""

import torch
import torch.nn as nn

from nanochat.model.gpt_components import Linear


def last_valid_indices(valid_mask):
    """Return the right-most valid position in each row of a boolean mask."""
    if valid_mask.ndim != 2 or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean with shape (batch, time)")
    if valid_mask.shape[1] < 1:
        raise ValueError("valid_mask must have a non-empty time dimension")
    if not torch.all(valid_mask.any(dim=-1)):
        raise ValueError("each row needs at least one valid position")
    positions = torch.arange(
        valid_mask.shape[1],
        device=valid_mask.device,
        dtype=torch.long,
    ).expand_as(valid_mask)
    return positions.masked_fill(~valid_mask, -1).amax(dim=-1)


class ValueHead(nn.Module):
    """Sequence-level critic on top of GPT hidden states."""

    def __init__(self, n_embd):
        super().__init__()
        self.proj = Linear(n_embd, 1, bias=True)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, hidden_states, valid_mask):
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape (batch, time, channels)")
        if valid_mask.shape != hidden_states.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean with shape (batch, time)")
        row_indices = last_valid_indices(valid_mask)
        rows = hidden_states[
            torch.arange(hidden_states.size(0), device=hidden_states.device),
            row_indices,
        ]
        return self.proj(rows).squeeze(-1)


__all__ = ["ValueHead", "last_valid_indices"]
