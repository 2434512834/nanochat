"""Pure validation and normalization of checkpoint metadata."""

from collections.abc import Mapping
from dataclasses import asdict, fields

from nanochat.fingerprints import require_sha256_fingerprint
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime.checkpoint_identity import (
    CHECKPOINT_SHA256_KEY,
    PARENT_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    validate_checkpoint_lineage,
)
from nanochat.runtime.training_contract import validate_training_contract_integrity

TRAINING_CONTRACT_PHASES = frozenset(
    {
        "base_train",
        "mid_train",
        "chat_sft",
        "chat_dpo",
        "chat_rl",
    }
)
_GPT_CONFIG_FIELD_NAMES = tuple(field.name for field in fields(GPTConfig))
_GPT_CONFIG_FIELD_SET = frozenset(_GPT_CONFIG_FIELD_NAMES)


def serialize_gpt_config(config):
    """Serialize a GPTConfig into a complete, JSON-safe dictionary."""
    if not isinstance(config, GPTConfig):
        raise TypeError(f"config must be GPTConfig, got {type(config).__name__}")
    serialized = asdict(config)
    return {name: serialized[name] for name in _GPT_CONFIG_FIELD_NAMES}


def normalize_gpt_config_dict(config_dict):
    """Validate and serialize one complete current GPT configuration."""
    if not isinstance(config_dict, Mapping):
        raise TypeError(f"config_dict must be a mapping, got {type(config_dict).__name__}")
    normalized = dict(config_dict)
    unknown = sorted(set(normalized) - _GPT_CONFIG_FIELD_SET)
    missing = sorted(_GPT_CONFIG_FIELD_SET - set(normalized))
    if unknown:
        raise ValueError(f"Unknown GPTConfig fields: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"Incomplete GPTConfig; missing fields: {', '.join(missing)}")
    return serialize_gpt_config(GPTConfig(**normalized).validate())


def _strict_model_config_dict(config_or_dict):
    if isinstance(config_or_dict, GPTConfig):
        return serialize_gpt_config(config_or_dict)
    if isinstance(config_or_dict, Mapping):
        return normalize_gpt_config_dict(config_or_dict)
    raise TypeError(
        f"config_or_dict must be GPTConfig or a mapping, got {type(config_or_dict).__name__}"
    )


def validate_model_config_compatibility(saved_config, runtime_config, source="<memory>"):
    """Reject any model config difference."""
    saved = _strict_model_config_dict(saved_config)
    runtime = _strict_model_config_dict(runtime_config)
    if saved != runtime:
        changed = sorted(
            key for key in set(saved) | set(runtime) if saved.get(key) != runtime.get(key)
        )
        raise ValueError(
            f"Model config mismatch for {source}: "
            + ", ".join(
                f"{key}: checkpoint={saved.get(key)!r}, runtime={runtime.get(key)!r}"
                for key in changed
            )
        )
    return runtime


def _serialize_complete_config_dict(config_dict):
    """Serialize a new-checkpoint config, rejecting incomplete architecture metadata."""
    if isinstance(config_dict, GPTConfig):
        return serialize_gpt_config(config_dict)
    if not isinstance(config_dict, Mapping):
        raise TypeError(
            "checkpoint model_config must be GPTConfig or a mapping, "
            f"got {type(config_dict).__name__}"
        )
    missing = sorted(_GPT_CONFIG_FIELD_SET - set(config_dict))
    if missing:
        raise ValueError(
            "New checkpoints require a complete GPTConfig; missing fields: " + ", ".join(missing)
        )
    return serialize_gpt_config(GPTConfig(**dict(config_dict)))


def _validate_optimizer_training_cursors(meta_data, *, source):
    """Bind optimizer-phase weights to one unambiguous update cursor."""
    if meta_data.get("phase") not in {"chat_dpo", "chat_rl"}:
        return
    loop_state = meta_data.get("loop_state")
    if not isinstance(loop_state, Mapping):
        raise ValueError(f"{source}.loop_state must be an object")
    cursors = {
        "step": meta_data.get("step"),
        "completed_updates": meta_data.get("completed_updates"),
        "loop_state.completed_updates": loop_state.get("completed_updates"),
    }
    for name, value in cursors.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{source}.{name} must be a non-negative integer")
    if len(set(cursors.values())) != 1:
        raise ValueError(f"{source} optimizer update cursors disagree: {cursors!r}")


def prepare_checkpoint_metadata(meta_data):
    if not isinstance(meta_data, Mapping):
        raise TypeError(f"meta_data must be a mapping, got {type(meta_data).__name__}")
    prepared = dict(meta_data)
    prepared.update(
        validate_checkpoint_lineage(
            prepared,
            source="checkpoint metadata while saving",
        )
    )
    phase = prepared.get("phase")
    _validate_optimizer_training_cursors(
        prepared,
        source="checkpoint metadata while saving",
    )
    if phase in TRAINING_CONTRACT_PHASES:
        training_contract = prepared.get("training_contract")
        if not isinstance(training_contract, Mapping):
            raise ValueError("checkpoint training_contract must be an object")
        validate_training_contract_integrity(training_contract)
        if training_contract["phase"] != phase:
            raise ValueError(
                "checkpoint training_contract phase differs from metadata phase: "
                f"contract={training_contract['phase']!r}, metadata={phase!r}"
            )
    if "model_config" not in prepared:
        if "architecture_fingerprint" in prepared:
            raise ValueError("checkpoint metadata field architecture_fingerprint is unsupported")
        return prepared
    model_config = _serialize_complete_config_dict(prepared["model_config"])
    prepared["model_config"] = model_config
    if TOKENIZER_FINGERPRINT_KEY in prepared:
        require_sha256_fingerprint(
            prepared[TOKENIZER_FINGERPRINT_KEY],
            f"checkpoint metadata {TOKENIZER_FINGERPRINT_KEY}",
        )
    if "architecture_fingerprint" in prepared:
        raise ValueError("checkpoint metadata field architecture_fingerprint is unsupported")
    return prepared


def normalize_checkpoint_metadata(meta_data, source="<memory>"):
    """Normalize checkpoint metadata and its complete model configuration."""
    if not isinstance(meta_data, Mapping):
        raise TypeError(f"Checkpoint metadata must be an object: {source}")
    normalized_meta = dict(meta_data)
    parent = normalized_meta.get(PARENT_CHECKPOINT_KEY)
    if isinstance(parent, Mapping) and "legacy_best_pointer" in parent:
        pointer = parent["legacy_best_pointer"]
        digest = parent.get(CHECKPOINT_SHA256_KEY)
        model = pointer.get("model") if isinstance(pointer, Mapping) else None
        if (
            not isinstance(model, Mapping)
            or pointer.get("schema") != "nanochat.best_legacy_checkpoint.v1"
            or type(pointer.get("step")) is not int
            or pointer["step"] != parent.get("step")
            or not isinstance(digest, str)
            or model.get("sha256") != digest
        ):
            raise ValueError(f"{source}: inconsistent legacy best parent pointer")
        # Old SFT embedded a duplicate of the parent's best selector. The
        # authenticated parent identity already holds its numeric step and digest.
        normalized_meta[PARENT_CHECKPOINT_KEY] = {
            key: value for key, value in parent.items() if key != "legacy_best_pointer"
        }
    _validate_optimizer_training_cursors(normalized_meta, source=source)
    normalized_meta.update(
        validate_checkpoint_lineage(
            normalized_meta,
            source=f"checkpoint metadata {source}",
        )
    )
    if "architecture_fingerprint" in normalized_meta:
        raise ValueError(
            f"checkpoint metadata field architecture_fingerprint is unsupported: {source}"
        )
    if "model_config" not in normalized_meta:
        return normalized_meta
    raw_model_config = normalized_meta["model_config"]
    model_config = normalize_gpt_config_dict(raw_model_config)
    normalized_meta["model_config"] = model_config
    return normalized_meta
