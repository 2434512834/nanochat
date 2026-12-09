"""Rank-local RNG and AMP state for committed training checkpoints."""

import base64
import math
import random

import numpy as np
import torch
import torch.distributed as dist

from nanochat.fingerprints import canonical_json_sha256

TRAINING_RANDOM_STATE_KEY = "training_random_state"
_SCHEMA = "nanochat.training_random_state.v1"


def _encode_rng(state):
    return base64.b64encode(state.numpy().tobytes()).decode("ascii")


def _decode_rng(state):
    return torch.frombuffer(bytearray(base64.b64decode(state, validate=True)), dtype=torch.uint8)


def _gather_rank_entries(entry):
    if not dist.is_initialized():
        return [entry]
    entries = [None] * dist.get_world_size()
    dist.all_gather_object(entries, entry)
    return entries


def capture_training_random_state(*, step, device, scaler=None):
    """Freeze a JSON snapshot on every rank before checkpoint publication."""
    device = torch.device(device)
    state = None
    error = None
    try:
        numpy_state = np.random.get_state(legacy=False)
        # The NumPy singleton stores the MT19937 words as a uint32 array.
        if numpy_state["bit_generator"] == "MT19937":
            numpy_state["state"]["key"] = numpy_state["state"]["key"].tolist()
        device_rng = None
        if device.type == "cuda":
            device_rng = torch.cuda.get_rng_state(device)
        elif device.type == "mps":
            device_rng = torch.mps.get_rng_state()
        state = {
            "python": random.getstate(),
            "numpy": numpy_state,
            "torch_cpu": _encode_rng(torch.get_rng_state()),
            "torch_device": _encode_rng(device_rng) if device_rng is not None else None,
            "grad_scaler": scaler.state_dict() if scaler is not None else None,
        }
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    entries = _gather_rank_entries((state, error))
    for rank, (_, rank_error) in enumerate(entries):
        if rank_error is not None:
            raise RuntimeError(f"Cannot save training RNG/GradScaler state on rank {rank}: {rank_error}")
    snapshot = {
        "schema": _SCHEMA,
        "step": step,
        "device_type": device.type,
        "ranks": [rank_state for rank_state, _ in entries],
    }
    return {**snapshot, "sha256": canonical_json_sha256(snapshot)}


def _restore_scaler(state, scaler):
    if scaler is None:
        if state is not None:
            raise ValueError("checkpoint GradScaler state requires FP16 AMP")
        return
    if not isinstance(state, dict):
        raise ValueError("FP16 resume requires saved GradScaler state")
    for field in ("scale", "growth_factor", "backoff_factor"):
        value = state[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"GradScaler {field} must be positive and finite")
    for field, minimum in (("growth_interval", 1), ("_growth_tracker", 0)):
        if type(state[field]) is not int or state[field] < minimum:
            raise ValueError(f"GradScaler {field} must be an integer >= {minimum}")
    scaler.load_state_dict(state)


def restore_training_random_state(meta, *, device, scaler=None):
    """Restore after construction and data replay, immediately before training."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    device = torch.device(device)
    restored_digest = None
    error = None
    try:
        if TRAINING_RANDOM_STATE_KEY not in meta:
            if scaler is not None:
                raise ValueError("FP16 resume requires a checkpoint with saved RNG and GradScaler state")
        else:
            raw = meta[TRAINING_RANDOM_STATE_KEY]
            snapshot = {key: value for key, value in raw.items() if key != "sha256"}
            digest = canonical_json_sha256(snapshot)
            if raw["sha256"] != digest:
                raise ValueError("training random state checksum mismatch")
            if snapshot["schema"] != _SCHEMA or snapshot["step"] != meta["step"]:
                raise ValueError("training random state schema or checkpoint step mismatch")
            if snapshot["device_type"] != device.type or len(snapshot["ranks"]) != world_size:
                raise ValueError("training random state device type or world size mismatch")

            state = snapshot["ranks"][rank]
            _restore_scaler(state["grad_scaler"], scaler)
            torch.set_rng_state(_decode_rng(state["torch_cpu"]))
            if device.type == "cuda":
                torch.cuda.set_rng_state(_decode_rng(state["torch_device"]), device=device)
            elif device.type == "mps":
                torch.mps.set_rng_state(_decode_rng(state["torch_device"]))
            version, words, gauss = state["python"]
            random.setstate((version, tuple(words), gauss))
            np.random.set_state(state["numpy"])
            restored_digest = digest
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    entries = _gather_rank_entries((restored_digest, error))
    for failed_rank, (_, rank_error) in enumerate(entries):
        if rank_error is not None:
            raise ValueError(f"Cannot resume training RNG/GradScaler state on rank {failed_rank}: {rank_error}")
    if any(rank_digest != restored_digest for rank_digest, _ in entries):
        raise ValueError("Cannot resume training RNG/GradScaler state: ranks loaded different snapshots")
    return restored_digest is not None
