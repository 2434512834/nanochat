"""Shared document boundaries and affine scans for recurrent attention."""

import torch
import torch.nn.functional as F


def document_keep(document_mask):
    """Return whether each token can consume the preceding token's state."""
    if document_mask is None:
        return None
    if isinstance(document_mask, tuple):
        segments = document_mask[1]
        adjacent = segments[:, 1:] == segments[:, :-1]
    else:
        adjacent = document_mask[:, 0].diagonal(offset=-1, dim1=1, dim2=2)
    return F.pad(adjacent, (1, 0), value=True)


def document_prefix(rates, visible):
    """Inclusive local sum without ever adding a preceding document's gates."""
    prefix = rates
    stride = 1
    while stride < rates.size(-2):
        same_document = visible.diagonal(offset=-stride, dim1=-2, dim2=-1).unsqueeze(-1)
        previous = prefix[..., :-stride, :].masked_fill(~same_document, 0)
        tail = previous + prefix[..., stride:, :]
        prefix = torch.cat((prefix[..., :stride, :], tail), dim=-2)
        stride *= 2
    return prefix


def chunk_visibility(tokens, keep):
    """Return local causal visibility and visibility of incoming state."""
    positions = torch.arange(tokens.size(-2), device=tokens.device)
    causal = positions[:, None] >= positions[None, :]
    if keep is None:
        return causal, None
    segments = (~keep).cumsum(dim=1)
    causal = causal & (segments[:, :, None] == segments[:, None, :])
    return causal[:, None], (segments == 0)[:, None, :, None]


def causal_depthwise(tokens, history, taps, keep):
    width = taps.size(-1)
    windows = torch.cat((history, tokens), dim=1).unfold(1, width, 1)
    if keep is not None:
        segments = F.pad((~keep).long().cumsum(1), (width - 1, 0))
        valid = segments.unfold(1, width, 1) == segments[:, width - 1:, None]
        windows = windows.masked_fill(~valid.unsqueeze(2), 0)
    filtered = (windows * taps.to(tokens.dtype)).sum(-1)
    history = windows[:, -1, :, 1:].transpose(1, 2).clone(memory_format=torch.contiguous_format)
    return filtered, history


def affine_scan(decay, updates, incoming):
    """Inclusive parallel scan of the maps s -> decay * s + update."""
    stride = 1
    while stride < updates.size(1):
        carried = decay[:, stride:] * updates[:, :-stride] + updates[:, stride:]
        decay = torch.cat((decay[:, :stride], decay[:, stride:] * decay[:, :-stride]), dim=1)
        updates = torch.cat((updates[:, :stride], carried), dim=1)
        stride *= 2
    return updates + decay * incoming.unsqueeze(1)
