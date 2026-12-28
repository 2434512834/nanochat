"""Checkpoint mechanics for the small standalone GPT experiments."""

import torch

from nanochat.gpt import GPT, GPTConfig


def load_state(path, *, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=True)


def build_model(config, *, device="cuda", weights=None):
    model = GPT(GPTConfig(**config) if isinstance(config, dict) else config).to(device)
    model.init_weights()
    if weights is not None:
        model.load_state_dict(weights)
    return model


def save_state(path, state):
    torch.save(state, path)
