"""Tensor and scheduler metadata helpers used by GPT inference."""

import torch

from nanochat.model.gpt_loss import LossOptions

VALID_INDEX_DTYPES = frozenset({torch.int32, torch.int64})


def validate_forward_inputs(
    config,
    idx,
    targets,
    kv_cache,
    loss_options,
    logits_to_keep,
    logits_row_indices,
    position_ids,
    skip_logits,
):
    """Fail before any layer can mutate an inference cache."""
    if not isinstance(idx, torch.Tensor):
        raise TypeError("idx must be a tensor")
    if idx.ndim != 2:
        raise ValueError(f"idx must have shape (batch, tokens), got {tuple(idx.shape)}")
    if idx.dtype not in {torch.int32, torch.int64}:
        raise TypeError("idx must contain int32 or int64 token ids")
    batch_size, num_tokens = idx.shape
    if batch_size <= 0 or num_tokens <= 0:
        raise ValueError("idx batch and token dimensions must be positive")
    if num_tokens > config.sequence_len:
        raise ValueError(
            f"input has {num_tokens} tokens but configured context is "
            f"{config.sequence_len}; call set_context_length() before forwarding"
        )
    idx_in_bounds = torch.all((idx >= 0) & (idx < config.vocab_size))
    if idx.device.type == "cuda":
        torch._assert_async(
            idx_in_bounds,
            "idx token id is outside the configured vocabulary",
        )
    elif not bool(idx_in_bounds):
        min_idx = int(idx.min().item())
        max_idx = int(idx.max().item())
        raise ValueError(
            "idx token id is outside the configured vocabulary: "
            f"min={min_idx}, max={max_idx}, vocab={config.vocab_size}"
        )

    if position_ids is not None:
        if not isinstance(position_ids, torch.Tensor):
            raise TypeError("position_ids must be a tensor or None")
        if tuple(position_ids.shape) != (batch_size, num_tokens):
            raise ValueError(
                f"position_ids must have shape {(batch_size, num_tokens)}, "
                f"got {tuple(position_ids.shape)}"
            )
        if position_ids.dtype not in {torch.int32, torch.int64}:
            raise TypeError("position_ids must contain int32 or int64 positions")
        if position_ids.device != idx.device:
            raise ValueError("position_ids and idx must be on the same device")
        if kv_cache is not None:
            raise ValueError("explicit position_ids cannot be combined with kv_cache")

    if not isinstance(loss_options, LossOptions):
        raise TypeError("loss_options must be LossOptions")
    if logits_to_keep is not None:
        if isinstance(logits_to_keep, bool) or not isinstance(logits_to_keep, int):
            raise TypeError("logits_to_keep must be a non-negative integer or None")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a non-negative integer or None")
    if not isinstance(skip_logits, bool):
        raise TypeError("skip_logits must be a bool")

    if targets is not None:
        if not isinstance(targets, torch.Tensor):
            raise TypeError("targets must be a tensor or None")
        if targets.shape != idx.shape:
            raise ValueError(
                f"targets must have shape {tuple(idx.shape)}, got {tuple(targets.shape)}"
            )
        if targets.dtype != torch.long:
            raise TypeError("targets must contain int64 class indices")
        if targets.device != idx.device:
            raise ValueError("targets and idx must be on the same device")
        not_ignored = targets != loss_options.ignore_index
        invalid_targets = not_ignored & ((targets < 0) | (targets >= config.vocab_size))
        targets_in_bounds = ~torch.any(invalid_targets)
        if targets.device.type == "cuda":
            torch._assert_async(
                targets_in_bounds,
                "target token id is outside the configured vocabulary",
            )
        elif not bool(targets_in_bounds):
            bad_targets = targets[invalid_targets]
            min_target = int(bad_targets.min().item())
            max_target = int(bad_targets.max().item())
            raise ValueError(
                "target token id is outside the configured vocabulary: "
                f"min={min_target}, max={max_target}, vocab={config.vocab_size}, "
                f"ignore_index={loss_options.ignore_index}"
            )
        if logits_to_keep not in (None, 0):
            raise ValueError("logits_to_keep is only supported for inference")
        if logits_row_indices is not None:
            raise ValueError("logits_row_indices is only supported for inference")
        if skip_logits:
            raise ValueError("skip_logits is only supported for inference")
    elif logits_row_indices is not None and logits_to_keep not in (None, 1):
        raise ValueError("logits_row_indices can only be combined with logits_to_keep=None or 1")

    if kv_cache is None:
        return
    if kv_cache.n_layers != config.n_layer:
        raise ValueError(f"kv_cache.n_layers must equal model n_layer ({config.n_layer})")
    if kv_cache.batch_size != batch_size:
        raise ValueError(
            f"kv_cache batch size must equal idx batch size ({batch_size}), "
            f"got {kv_cache.batch_size!r}"
        )
    cache_seqlens = kv_cache.cache_seqlens
    if not isinstance(cache_seqlens, torch.Tensor):
        raise TypeError("kv_cache.cache_seqlens must be a tensor")
    if cache_seqlens.ndim != 1 or cache_seqlens.numel() != batch_size:
        raise ValueError(f"kv_cache.cache_seqlens must have shape ({batch_size},)")
    if cache_seqlens.dtype not in VALID_INDEX_DTYPES:
        raise TypeError("kv_cache.cache_seqlens must contain int32 or int64 positions")
    if cache_seqlens.device != idx.device:
        raise ValueError("kv_cache.cache_seqlens must be on the model device")


def cache_query_lengths(kv_cache, batch_size, padded_length, device):
    if kv_cache is None:
        return None
    trusted_lengths = kv_cache.active_query_lengths_tensor(
        batch_size=batch_size,
        padded_length=padded_length,
        device=device,
    )
    if trusted_lengths is not None:
        return trusted_lengths

    lengths = kv_cache.query_lengths
    if lengths is None:
        return None
    if isinstance(lengths, torch.Tensor):
        if lengths.device.type != "cpu":
            raise ValueError("kv_cache.query_lengths must be host metadata")
        if lengths.ndim != 1:
            raise ValueError("kv_cache.query_lengths must be one-dimensional")
        lengths = lengths.tolist()
    if not isinstance(lengths, (list, tuple)):
        raise TypeError("kv_cache.query_lengths must be a host sequence or CPU tensor")
    if len(lengths) != batch_size:
        raise ValueError(
            f"kv_cache.query_lengths must contain {batch_size} values, got {len(lengths)}"
        )
    for length in lengths:
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError("kv_cache.query_lengths values must be integers")
        if not 1 <= length <= padded_length:
            raise ValueError(f"kv_cache.query_lengths values must be in [1, {padded_length}]")

    device_lengths = kv_cache.query_lengths_tensor
    if device_lengths is None:
        return torch.tensor(lengths, dtype=torch.long, device=device)
    if not isinstance(device_lengths, torch.Tensor):
        raise TypeError("kv_cache.query_lengths_tensor must be a tensor or None")
    if device_lengths.ndim != 1 or device_lengths.numel() != batch_size:
        raise ValueError(f"kv_cache.query_lengths_tensor must have shape ({batch_size},)")
    if device_lengths.dtype not in VALID_INDEX_DTYPES:
        raise TypeError("kv_cache.query_lengths_tensor must contain int32 or int64 lengths")
    if device_lengths.device != device:
        raise ValueError("kv_cache.query_lengths_tensor must be on the model device")
    expected = torch.tensor(lengths, dtype=device_lengths.dtype, device=device)
    matches = torch.all(device_lengths == expected)
    if device.type == "cuda":
        torch._assert_async(matches)
    elif not bool(matches):
        raise ValueError("kv_cache.query_lengths_tensor does not match host query_lengths")
    return device_lengths.to(dtype=torch.long)


def normalize_row_indices(row_indices, batch_size, device):
    if row_indices is None:
        return None
    if isinstance(row_indices, torch.Tensor):
        if row_indices.ndim != 1:
            raise ValueError("logits_row_indices must be one-dimensional")
        if row_indices.dtype not in VALID_INDEX_DTYPES:
            raise TypeError("logits_row_indices must contain int32 or int64 indices")
        if row_indices.device.type != "cpu":
            if row_indices.device != device:
                raise ValueError("logits_row_indices must be on the model device or CPU")
            normalized = row_indices.to(dtype=torch.long)
            in_bounds = torch.all((normalized >= 0) & (normalized < batch_size))
            if device.type == "cuda":
                torch._assert_async(in_bounds)
            elif not bool(in_bounds):
                raise ValueError(f"logits_row_indices values must be in [0, {batch_size})")
            return normalized
        host_indices = row_indices.tolist()
    elif isinstance(row_indices, (list, tuple)):
        host_indices = row_indices
    else:
        raise TypeError("logits_row_indices must be a sequence or integer tensor")

    for row in host_indices:
        if isinstance(row, bool) or not isinstance(row, int):
            raise TypeError("logits_row_indices must contain integers")
        if not 0 <= row < batch_size:
            raise ValueError(f"logits_row_indices values must be in [0, {batch_size}), got {row}")
    return torch.tensor(host_indices, dtype=torch.long, device=device)


def gather_last_valid_rows(hidden, query_lengths, row_indices):
    if row_indices.numel() == 0:
        return hidden.new_empty((0, 1, hidden.size(-1)))
    selected = hidden.index_select(0, row_indices)
    positions = (
        torch.full_like(row_indices, hidden.size(1) - 1)
        if query_lengths is None
        else query_lengths.index_select(0, row_indices) - 1
    )
    gather_indices = positions.view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
    return selected.gather(1, gather_indices)
