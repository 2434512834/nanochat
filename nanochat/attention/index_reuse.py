"""Reuse sparse attention selections within one append-only decode stream."""
import torch


@torch.no_grad()
def select_indices(query, length, select, state=None, threshold=0.98, max_age=4):
    """select(query, length) returns indices. Reset state on document/key changes."""
    if length < 1 or max_age < 0 or not -1 <= threshold <= 1:
        raise ValueError("Invalid history length or reuse settings")
    if state is not None:
        anchor, start, indices = state
        if anchor.shape == query.shape and 0 <= length - start <= max_age:
            similarity = torch.nn.functional.cosine_similarity(anchor.float(), query.float(), dim=-1)
            if (similarity >= threshold).all():
                return indices, state
    indices = select(query, length)
    if ((indices < 0) | (indices >= length)).any():
        raise ValueError("Selection outside visible history")
    return indices, (query.detach().clone(), length, indices.clone())
