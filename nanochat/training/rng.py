"""JSON snapshots shared by BASE, SFT and RL at committed update boundaries."""

import random

import numpy as np
import torch


def capture_training_rng(device: str | torch.device) -> dict:
    """Capture the process RNGs at a committed update boundary as JSON data."""
    device_type = torch.device(device).type
    numpy_kind, numpy_keys, numpy_pos, numpy_has_gauss, numpy_cached_gaussian = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state().tolist(),
        "torch_cuda": torch.cuda.get_rng_state(device).tolist() if device_type == "cuda" else None,
        "python": random.getstate(),
        "numpy": {
            "kind": numpy_kind,
            "keys": numpy_keys.tolist(),
            "pos": numpy_pos,
            "has_gauss": numpy_has_gauss,
            "cached_gaussian": numpy_cached_gaussian,
        },
    }


def _rng_byte_tensor(value, name):
    if (
        not isinstance(value, list)
        or not value
        or any(type(byte) is not int or not 0 <= byte <= 255 for byte in value)
    ):
        raise ValueError(f"SFT RNG {name} must be a nonempty byte list")
    return torch.tensor(value, dtype=torch.uint8)


def decode_training_rng(state, device):
    """Validate a JSON-decoded snapshot without changing process RNGs."""
    if not isinstance(state, dict):
        raise ValueError("SFT RNG snapshot must be an object")
    device_type = torch.device(device).type
    cpu = _rng_byte_tensor(state.get("torch_cpu"), "torch_cpu")
    cuda_value = state.get("torch_cuda")
    if device_type == "cuda":
        cuda = _rng_byte_tensor(cuda_value, "torch_cuda")
    elif cuda_value is not None:
        raise ValueError("SFT RNG CUDA state disagrees with the current device")
    else:
        cuda = None

    python_value = state.get("python")
    if (
        not isinstance(python_value, (list, tuple))
        or len(python_value) != 3
        or not isinstance(python_value[1], (list, tuple))
    ):
        raise ValueError("SFT RNG Python state is malformed")
    python_state = (python_value[0], tuple(python_value[1]), python_value[2])
    numpy_value = state.get("numpy")
    if not isinstance(numpy_value, dict):
        raise ValueError("SFT RNG NumPy state is malformed")
    keys = numpy_value.get("keys")
    if (
        not isinstance(keys, list)
        or len(keys) != 624
        or any(type(key) is not int or not 0 <= key < 2**32 for key in keys)
    ):
        raise ValueError("SFT RNG NumPy keys must contain 624 uint32 values")
    numpy_state = (
        numpy_value.get("kind"),
        np.asarray(keys, dtype=np.uint32),
        numpy_value.get("pos"),
        numpy_value.get("has_gauss"),
        numpy_value.get("cached_gaussian"),
    )
    try:
        torch.Generator(device="cpu").set_state(cpu)
        if cuda is not None:
            torch.Generator(device=device).set_state(cuda)
        random.Random().setstate(python_state)
        np.random.RandomState().set_state(numpy_state)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"SFT RNG snapshot is invalid: {error}") from error
    return cpu, cuda, python_state, numpy_state


def validate_training_rng_snapshot(state: dict, *, requires_cuda: bool = False) -> None:
    """Check a saved SFT RNG snapshot on CPU, including CUDA bytes if present."""
    decode_training_rng({**state, "torch_cuda": None}, "cpu")
    if requires_cuda:
        _rng_byte_tensor(state.get("torch_cuda"), "torch_cuda")
    elif state.get("torch_cuda") is not None:
        raise ValueError("SFT RNG CUDA state disagrees with the saved device")


def restore_training_rng(state: dict, device: str | torch.device) -> None:
    """Restore the saved state immediately before the next real SFT window."""
    cpu, cuda, python_state, numpy_state = decode_training_rng(state, device)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)
    random.setstate(python_state)
    np.random.set_state(numpy_state)
