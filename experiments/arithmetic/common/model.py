"""Checkpoint mechanics for the small standalone GPT experiments."""

import os
from pathlib import Path
import tempfile

import torch

from nanochat.gpt import GPT, GPTConfig


def load_state(path, *, map_location="cpu"):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint {path} is unavailable; specify a saved arithmetic checkpoint")
    state = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError(f"Invalid arithmetic checkpoint: {path}")
    return state


def require_device(device):
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; explicitly request --device=cpu for a CPU experiment")
    return resolved


def build_model(config, *, device="cuda", weights=None):
    device = require_device(device)
    config = GPTConfig(**config) if isinstance(config, dict) else config
    if (device.type == "cuda" and config.compute_dtype == "bfloat16"
            and not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("This CUDA device cannot run the checkpoint's native BF16 policy")
    model = GPT(config).to(device)
    model.init_weights()
    if weights is not None:
        model.load_state_dict(weights)
    return model


def save_state(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
