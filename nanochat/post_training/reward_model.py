"""Reward model wrapper for preference-pair training."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import safe_torch_load
from nanochat.fingerprints import canonical_json_sha256, sha256_file
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.value_head import last_valid_indices

REWARD_MODEL_CHECKPOINT_SCHEMA = "nanochat.reward_model_checkpoint.v1"
REWARD_MODEL_REFERENCE_SCHEMA = "nanochat.reward_model_reference.v1"


@dataclass
class RewardLossResult:
    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    accuracy: torch.Tensor
    margin: torch.Tensor


class RewardModel(nn.Module):
    """GPT trunk plus a scalar reward head on the last supervised token."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt
        self.reward_head = nn.Linear(gpt.config.n_embd, 1, bias=True)
        nn.init.zeros_(self.reward_head.weight)
        nn.init.zeros_(self.reward_head.bias)

    @property
    def config(self):
        return self.gpt.config

    def get_device(self):
        return self.gpt.get_device()

    def hidden_states(self, inputs):
        return self.gpt.hidden_states(inputs)

    def forward(self, inputs, targets):
        valid = targets >= 0
        if valid.ndim != 2 or valid.shape != inputs.shape:
            raise ValueError("reward model targets must match inputs")
        last_indices = last_valid_indices(valid)
        hidden = self.hidden_states(inputs)
        batch_indices = torch.arange(inputs.size(0), device=inputs.device)
        pooled = hidden[batch_indices, last_indices]
        return self.reward_head(pooled.float()).squeeze(-1)


def reward_pair_loss(model, batch, *, margin=0.0):
    chosen_rewards = model(batch.chosen_inputs, batch.chosen_targets)
    rejected_rewards = model(batch.rejected_inputs, batch.rejected_targets)
    reward_margin = chosen_rewards - rejected_rewards
    losses = -F.logsigmoid(reward_margin - float(margin))
    accuracy = (reward_margin > float(margin)).float()
    return RewardLossResult(
        loss=losses.mean(),
        chosen_rewards=chosen_rewards.detach(),
        rejected_rewards=rejected_rewards.detach(),
        accuracy=accuracy.detach(),
        margin=reward_margin.detach(),
    )


def _file_signature(path):
    stat = os.stat(path)
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def build_reward_model_reference(path, payload):
    """Build a JSON-only, content-addressed identity for one RM checkpoint."""
    if not isinstance(payload, dict) or payload.get("schema") != REWARD_MODEL_CHECKPOINT_SCHEMA:
        raise ValueError(f"{path}: unsupported reward model checkpoint")
    model_config = payload.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError(f"{path}: reward checkpoint has no model_config")
    step = payload.get("step")
    if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0):
        raise ValueError(f"{path}: reward checkpoint step must be non-negative or null")

    resolved_path = Path(path).resolve(strict=True)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"reward model checkpoint not found: {resolved_path}")
    before = _file_signature(resolved_path)
    digest = sha256_file(resolved_path)
    after = _file_signature(resolved_path)
    if before != after:
        raise RuntimeError(f"reward model checkpoint changed while hashing: {resolved_path}")
    return {
        "schema": REWARD_MODEL_REFERENCE_SCHEMA,
        "path": str(resolved_path),
        "file_sha256": "sha256:" + digest,
        "file_bytes": after[2],
        "checkpoint_schema": payload["schema"],
        "checkpoint_step": step,
        "model_config_fingerprint": canonical_json_sha256(
            model_config,
            ensure_ascii=False,
        ),
    }


def load_reward_checkpoint_payload_cpu(path):
    """Safely load one RM checkpoint without materializing its payload on GPU."""
    resolved_path = Path(path).resolve(strict=True)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"reward model checkpoint not found: {resolved_path}")
    payload = safe_torch_load(resolved_path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("schema") != REWARD_MODEL_CHECKPOINT_SCHEMA:
        raise ValueError(f"{path}: unsupported reward model checkpoint")
    return payload


def _move_optimizer_state_value(value, device, *, move_scalars):
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 and not move_scalars:
            return value
        return value.to(device=device)
    if isinstance(value, dict):
        for key, child in value.items():
            value[key] = _move_optimizer_state_value(
                child,
                device,
                move_scalars=move_scalars,
            )
        return value
    if isinstance(value, list):
        for index, child in enumerate(value):
            value[index] = _move_optimizer_state_value(
                child,
                device,
                move_scalars=move_scalars,
            )
        return value
    if isinstance(value, tuple):
        return tuple(
            _move_optimizer_state_value(
                child,
                device,
                move_scalars=move_scalars,
            )
            for child in value
        )
    return value


def _iter_optimizer_state_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from _iter_optimizer_state_tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_optimizer_state_tensors(child)


def restore_reward_optimizer_state(optimizer, optimizer_state):
    """Restore RM optimizer state and place tensor state on parameter devices."""
    if not isinstance(optimizer_state, dict):
        raise ValueError("RM resume requires optimizer state")
    optimizer.load_state_dict(optimizer_state)
    for group in optimizer.param_groups:
        move_step_to_parameter = bool(group.get("capturable", False) or group.get("fused", False))
        for parameter in group["params"]:
            parameter_state = optimizer.state.get(parameter)
            if not isinstance(parameter_state, dict):
                continue
            for name, value in list(parameter_state.items()):
                move_scalars = name != "step" or move_step_to_parameter
                parameter_state[name] = _move_optimizer_state_value(
                    value,
                    parameter.device,
                    move_scalars=move_scalars,
                )
                for tensor in _iter_optimizer_state_tensors(parameter_state[name]):
                    if name == "step" and tensor.ndim == 0 and not move_step_to_parameter:
                        expected_device = torch.device("cpu")
                    else:
                        expected_device = parameter.device
                    if tensor.device != expected_device:
                        raise RuntimeError(
                            "RM optimizer state device mismatch after resume: "
                            f"state={name!r}, expected={expected_device}, "
                            f"actual={tensor.device}"
                        )


def restore_reward_training_checkpoint_states(model, optimizer, payload):
    """Restore and remove the large model/optimizer states from a CPU payload."""
    if not isinstance(payload, dict):
        raise ValueError("RM resume checkpoint payload must be a mapping")
    gpt_state = payload.get("gpt_state_dict")
    reward_head_state = payload.get("reward_head_state_dict")
    optimizer_state = payload.get("optimizer_state_dict")
    if not isinstance(gpt_state, Mapping):
        raise ValueError("RM resume checkpoint has no GPT state")
    if not isinstance(reward_head_state, Mapping):
        raise ValueError("RM resume checkpoint has no reward-head state")
    if not isinstance(optimizer_state, dict):
        raise ValueError("RM resume requires optimizer state")
    payload.pop("gpt_state_dict")
    payload.pop("reward_head_state_dict")
    payload.pop("optimizer_state_dict")
    try:
        model.gpt.load_state_dict(gpt_state, strict=True)
        model.reward_head.load_state_dict(reward_head_state, strict=True)
        restore_reward_optimizer_state(optimizer, optimizer_state)
    finally:
        del gpt_state
        del reward_head_state
        del optimizer_state


def load_reward_model_checkpoint(path, device, *, include_reference=False):
    resolved_path = Path(path).resolve(strict=True)
    before = _file_signature(resolved_path) if include_reference else None
    payload = load_reward_checkpoint_payload_cpu(resolved_path)
    config_payload = payload.get("model_config")
    if not isinstance(config_payload, dict):
        raise ValueError(f"{path}: reward checkpoint has no model_config")
    gpt_state = payload.get("gpt_state_dict")
    reward_head_state = payload.get("reward_head_state_dict")
    if not isinstance(gpt_state, Mapping):
        raise ValueError(f"{path}: reward checkpoint has no GPT state")
    if not isinstance(reward_head_state, Mapping):
        raise ValueError(f"{path}: reward checkpoint has no reward-head state")
    gpt = GPT(GPTConfig(**config_payload))
    gpt.load_state_dict(gpt_state, strict=True)
    model = RewardModel(gpt)
    model.reward_head.load_state_dict(reward_head_state, strict=True)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    if include_reference:
        reference = build_reward_model_reference(resolved_path, payload)
        if before != _file_signature(resolved_path):
            raise RuntimeError(f"reward model checkpoint changed while loading: {resolved_path}")
        return model, payload, reference
    return model, payload


__all__ = [
    "RewardLossResult",
    "RewardModel",
    "REWARD_MODEL_CHECKPOINT_SCHEMA",
    "REWARD_MODEL_REFERENCE_SCHEMA",
    "build_reward_model_reference",
    "load_reward_checkpoint_payload_cpu",
    "load_reward_model_checkpoint",
    "restore_reward_optimizer_state",
    "restore_reward_training_checkpoint_states",
    "reward_pair_loss",
]
