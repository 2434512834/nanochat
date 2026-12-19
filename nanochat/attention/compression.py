"""Causal block summaries of a single document per batch row."""
import torch


def compress_history(x, scales=(2, 4)):
    """Return [B, blocks, D] means and inclusive end positions.

    Mask ends > query position before attention. Incomplete blocks are omitted.
    """
    if not scales or any(s < 1 for s in scales):
        raise ValueError("Expected positive block sizes")
    batch, length, dim = x.shape
    summaries, ends = [], []
    for size in scales:
        n = length // size
        blocks = x[:, :n * size].reshape(batch, n, size, dim)
        summaries.append(blocks.mean(2))
        ends.append((torch.arange(n, device=x.device) + 1) * size - 1)
    return torch.cat(summaries, 1), torch.cat(ends)
