"""Validation shared by local and sharded optimizer restore paths."""

import torch


def validate_moment(moment, key, dtype):
    # PyTorch casts to the destination parameter dtype on restore except
    # for explicitly preserved FP32 moments. Test that actual representation.
    if (not isinstance(moment, torch.Tensor) or moment.layout != torch.strided
            or not moment.is_floating_point() or not torch.isfinite(moment.to(dtype=dtype)).all()
            or (key in ("exp_avg_sq", "second_momentum_buffer") and (moment < 0).any())):
        raise ValueError(f"Invalid or missing checkpoint {key} for AdamW/Muon")


def validate_master(slot):
    """Validate the optional low-precision AdamW extension, including its storage dtype."""
    if not any(key in slot for key in ("master_weight", "master_dtype", "master_version")):
        return None  # FP32 parameters use their model weights directly.
    master = slot.get("master_weight")
    dtype = slot.get("master_dtype")
    if (type(slot.get("master_version")) is not int or slot["master_version"] != 1
            or dtype not in (torch.float16, torch.bfloat16)
            or not isinstance(master, torch.Tensor) or master.dtype != torch.float32
            or master.layout != torch.strided
            or any(not isinstance(slot.get(k), torch.Tensor) or slot[k].shape != master.shape
                   for k in ("exp_avg", "exp_avg_sq"))):
        raise ValueError("Invalid AdamW master weight or format")
    return master


def check_independent_buffers(state):
    # Optimizer updates write to every moment and tensor step in place. A
    # same-device restore may reuse the original checkpoint storage directly.
    spans = []
    for row in state.values():
        for tensor in row.values():
            if not isinstance(tensor, torch.Tensor) or not tensor.numel():
                continue
            size = 1
            for stride, length in sorted(zip(tensor.stride(), tensor.shape)):
                if length > 1 and stride < size:
                    raise ValueError("AdamW/Muon checkpoint has overlapping buffer elements")
                size += (length - 1) * stride
            start = tensor.data_ptr()
            spans.append((str(tensor.device), start, start + size * tensor.element_size()))
    spans.sort()
    for (device, _, end), (other, start, _) in zip(spans, spans[1:]):
        if device == other and start < end:
            raise ValueError("AdamW/Muon checkpoint buffers overlap")


def validate_slot_layout(groups, state, *, require_initialized):
    """Check MuonAdamW's serialized ownership before loading a model.

    New groups and warm starts may have no slots yet. A supplied slot
    must always be complete, regardless of the age of adjacent groups.
    """
    seen, owners = set(), {}
    for group_id, group in enumerate(groups):
        if not isinstance(group, dict) or not isinstance(group.get("params"), list):
            raise ValueError("invalid optimizer group parameters")
        kind = group.get("kind")
        if kind not in ("adamw", "muon"):
            raise ValueError("invalid optimizer group kind")
        for pos, index in enumerate(group["params"]):
            if type(index) is not int or index < 0 or index in seen:
                raise ValueError("invalid or duplicate optimizer parameter ID")
            seen.add(index)
            if kind == "adamw" or pos == 0:
                owners[index] = group_id
    if (any(type(i) is not int or i not in owners for i in state)
            or require_initialized and state.keys() != owners.keys()):
        raise ValueError("optimizer state does not match its parameter owners")
    for index, slot in state.items():
        group_id = owners[index]
        group = groups[group_id]
        name = f"group {group_id}, parameter {index}"
        if not isinstance(slot, dict):
            raise ValueError(f"Invalid optimizer state in {name}")
        muon = group["kind"] == "muon"
        keys = ("momentum_buffer", "second_momentum_buffer") if muon else ("exp_avg", "exp_avg_sq")
        for key in keys:
            value = slot.get(key)
            if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.layout != torch.strided:
                raise ValueError(f"Invalid optimizer {key} in {name}")
        first, second = (slot[k] for k in keys)
        if muon:
            if first.ndim != 3:
                raise ValueError(f"Invalid Muon momentum_buffer in {name}")
            n, rows, cols = first.shape
            shape = (n, rows, 1) if rows >= cols else (n, 1, cols)
            if second.shape != shape:
                raise ValueError(f"Invalid Muon second_momentum_buffer in {name}")
        else:
            age = slot.get("step")
            if type(age) is not int or not 1 <= age < torch.finfo(torch.float32).max:
                raise ValueError(f"Invalid AdamW step in {name}")
            if first.shape != second.shape:
                raise ValueError(f"AdamW moment shape mismatch in {name}")
            policy = group.get("state_dtype", "param")
            if policy not in ("param", "float32") or (policy == "float32" and
                    (first.dtype != torch.float32 or second.dtype != torch.float32)):
                raise ValueError(f"Invalid AdamW state_dtype in {name}: {first.dtype}, {second.dtype} -> {policy}")
