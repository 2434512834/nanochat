"""Test-only helpers for inspecting paged KV cache contents."""

import torch


@torch.no_grad()
def materialize_paged_kv(handle, layer_idx):
    """Return committed K/V tokens in logical chronological order."""
    handle._ensure_open()
    handle.pool._validate_layer(layer_idx)
    if handle.length == 0:
        shape = (0, handle.pool.num_kv_heads, handle.pool.head_dim)
        empty = torch.empty(shape, device=handle.pool.device, dtype=handle.pool.dtype)
        return empty, empty.clone()

    k_parts = []
    v_parts = []
    remaining = handle.length
    for page_id in handle._page_ids:
        count = min(remaining, handle.pool.page_size)
        k_parts.append(handle.pool.k_blocks[layer_idx, page_id, :count])
        v_parts.append(handle.pool.v_blocks[layer_idx, page_id, :count])
        remaining -= count
        if remaining == 0:
            break
    return torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0)
