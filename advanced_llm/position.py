"""Position functions for the research model. Keep the stable split-half sign."""

import torch


def tables(position, length, dim, device, dtype):
    width = int(dim * position.fraction)
    channels = torch.arange(0, width, 2, device=device, dtype=torch.float32)
    inv = 1.0 / position.base ** (channels / width)
    phase = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    return tuple(z.to(dtype)[None, :, None, :] for z in (phase.cos(), phase.sin()))
