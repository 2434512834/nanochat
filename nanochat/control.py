"""Request-scoped compression level for native SFT and decoding."""

import re

import torch
import torch.nn.functional as F


CONTROL_POLICY = "first-user-compression-v1"
_LEVEL = re.compile(r"^\s*精简等级\s*([0-3])(?=$|[\s（(，,。；;：:、！!])")


def control_level_for(conversation):
    """Read only the first user turn. No answer, task label or later correction is input."""
    for message in conversation["messages"]:
        if message["role"] == "user":
            text = message["content"]
            match = _LEVEL.match(text) if isinstance(text, str) else None
            return int(match[1]) if match else None
        if message["role"] != "system":
            break
    return None


def control_codes(dataset):
    """Freeze one byte per logical row before prefetch owns dataset readers."""
    codes = bytearray()
    for index in range(len(dataset)):
        row = dataset[index]
        level = None if row is None else control_level_for(row)
        codes.append(0 if level is None else level + 1)
    return bytes(codes)


def packed_control_levels(codes, exposures, document_ids):
    """Map logical packed examples to input positions. -1 means no injection."""
    if document_ids is None or document_ids.ndim != 2 or document_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Conditional SFT requires isolated packed document IDs")
    values = [-1]  # padding document -1
    values.extend(codes[index] - 1 for _, index, _ in exposures)
    # Avoid reading IDs back from the GPU. Padding and locally empty ranks use
    # the same gather and embedding graph as ranks containing controlled rows.
    cuda = document_ids.is_cuda
    levels = torch.tensor(values, dtype=torch.long, pin_memory=cuda)
    levels = levels.to(document_ids.device, non_blocking=cuda)
    return levels.index_select(0, document_ids.flatten() + 1).view_as(document_ids)


def validate_request_level(level, enabled):
    if level is None:
        return
    if not enabled:
        raise ValueError("control_level requires a conditional embedding checkpoint")
    if type(level) is not int or level not in range(4):
        raise ValueError("control_level must be an integer in 0..3")


def inject_control(x, table, level, *, cached):
    """The four columns share AdamW's width-wise parameter sharding."""
    if torch.is_tensor(level):
        if cached:
            raise ValueError("KV cache requires one scalar control_level per request")
        if level.shape != x.shape[:2] or level.device != x.device or level.dtype not in (torch.int32, torch.int64):
            raise ValueError("Packed control_level must be an integer tensor aligned with input IDs")
        # Build a constant neutral row, distinct from learned Normal (0).
        lookup = F.pad(table.T, (0, 0, 1, 0))
        delta = F.embedding(level + 1, lookup)
    else:
        validate_request_level(level, True)
        if level is None:
            return x
        delta = table[:, level]
    return x + delta.to(x.dtype)
