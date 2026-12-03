"""
Utilities for saving and loading model/optim/state checkpoints.
"""

import contextlib
import copy
import hashlib
import json
import logging
import math
import os
import re
import shutil
import stat
import tempfile
import uuid
from collections.abc import Mapping, MutableMapping
from dataclasses import asdict, fields

import torch

from nanochat.runtime.async_checkpoint import AsyncCheckpointManager
from nanochat.runtime.checkpoint_identity import (
    CHECKPOINT_ARTIFACTS_KEY,
    CHECKPOINT_SHA256_KEY,
    CONVERSION_METHOD_KEY,
    PARENT_CHECKPOINT_KEY,
    RESOLVED_BEST_VERSION_KEY,
    RESOLVED_CHECKPOINT_KEY,
    RESOLVED_CHECKPOINT_STEP_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    normalize_parent_checkpoint,
)
from nanochat.common import safe_torch_load, setup_default_logging
from nanochat.fingerprints import (
    canonical_json_bytes,
    file_stat_identity,
    is_sha256_fingerprint,
    require_sha256_fingerprint,
    strict_json_loads,
)
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig, resolve_padded_vocab_size
from nanochat.runtime.paths import get_base_dir
from nanochat.tokenizer.tokenizer import load_tokenizer_bundle
from nanochat.runtime.training_contract import validate_training_contract_integrity

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)
DISTRIBUTED_CHECKPOINT_SCHEMA = "nanochat.distributed_checkpoint.v2"
DISTRIBUTED_CHECKPOINT_FORMAT = "torch.distributed.checkpoint"
DISTRIBUTED_CHECKPOINT_META_FILENAME = "meta.json"
DISTRIBUTED_CHECKPOINT_ARTIFACTS_KEY = "distributed_checkpoint_artifacts"
DISTRIBUTED_CHECKPOINT_ARTIFACTS_SCHEMA = "nanochat.distributed_checkpoint_artifacts.v1"
BEST_DISTRIBUTED_POINTER_SCHEMA = "nanochat.best_distributed_checkpoint.v1"
BEST_DISTRIBUTED_POINTER_FILENAME = "best_checkpoint.json"
BEST_LEGACY_POINTER_SCHEMA = "nanochat.best_legacy_checkpoint.v1"
BEST_LEGACY_POINTER_FILENAME = "best_legacy_checkpoint.json"
BEST_LEGACY_VERSION_RE = re.compile(r"(?P<step>\d{6,})-[0-9a-f]{32}")
LEGACY_OPTIMIZER_SHARDS_SCHEMA = "nanochat.optimizer_shards.v1"
NUMERIC_CHECKPOINT_ARTIFACTS_SCHEMA = "nanochat.numeric_checkpoint_artifacts.v1"
CHECKPOINT_FAMILY_DIRECTORIES = {
    "base": "base_checkpoints",
    "mid": "mid_checkpoints",
    "sft": "chatsft_checkpoints",
    "dpo": "chatdpo_checkpoints",
    "rl": "chatrl_checkpoints",
}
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
def _validate_model_tag(model_tag, *, option="model tag"):
    if not isinstance(model_tag, str) or not model_tag:
        raise ValueError(f"{option} must be a non-empty string")
    if model_tag in {".", ".."} or "/" in model_tag or "\\" in model_tag:
        raise ValueError(f"{option} must be one checkpoint-directory name, got {model_tag!r}")
    return model_tag


def _lstat_checkpoint_file_identity(path, label):
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing {label}: {path}") from exc
    if not stat.S_ISREG(path_stat.st_mode):
        raise ValueError(f"{label} must be a regular file: {path}")
    return file_stat_identity(path_stat)


def _open_checkpoint_file(path):
    """Open one regular checkpoint leaf without following a symbolic link."""
    path = os.path.abspath(os.fspath(path))
    if os.path.islink(path):
        raise ValueError(f"checkpoint artifact must not be a symbolic link: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        if os.path.islink(path):
            raise ValueError(f"checkpoint artifact must not be a symbolic link: {path}") from exc
        raise
    handle = os.fdopen(descriptor, "rb")
    try:
        opened = os.fstat(handle.fileno())
        path_stat = os.lstat(path)
        if not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(path_stat.st_mode):
            raise ValueError(f"checkpoint artifact must be a regular file: {path}")
        if file_stat_identity(opened) != file_stat_identity(path_stat):
            raise RuntimeError(f"checkpoint changed while it was being opened: {path}")
    except BaseException:
        handle.close()
        raise
    return handle


def _hash_open_checkpoint_file(handle):
    digest = hashlib.sha256()
    total = 0
    handle.seek(0)
    while chunk := handle.read(1024 * 1024):
        digest.update(chunk)
        total += len(chunk)
    return "sha256:" + digest.hexdigest(), total


def _require_open_file_unchanged(path, handle, before, *, total=None):
    after = os.fstat(handle.fileno())
    try:
        path_after = os.lstat(path)
    except FileNotFoundError as exc:
        raise RuntimeError(f"checkpoint changed while it was being authenticated: {path}") from exc
    identity = file_stat_identity(before)
    if (
        identity != file_stat_identity(after)
        or identity != file_stat_identity(path_after)
        or not stat.S_ISREG(path_after.st_mode)
        or (total is not None and total != after.st_size)
    ):
        raise RuntimeError(f"checkpoint changed while it was being authenticated: {path}")


def _stable_file_sha256(path):
    """Hash one immutable regular checkpoint file and reject replacement."""
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        digest, total = _hash_open_checkpoint_file(handle)
        _require_open_file_unchanged(path, handle, before, total=total)
    return digest, file_stat_identity(before)


def _distributed_checkpoint_payload_digests(checkpoint_path):
    """Hash every immutable DCP payload leaf except the self-describing JSON."""
    root = os.path.realpath(os.path.abspath(os.fspath(checkpoint_path)))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"distributed checkpoint directory not found: {root}")

    digests = {}
    for directory, subdirectories, filenames in os.walk(
        root,
        topdown=True,
        followlinks=False,
    ):
        subdirectories.sort()
        filenames.sort()
        for subdirectory in subdirectories:
            subdirectory_path = os.path.join(directory, subdirectory)
            if os.path.islink(subdirectory_path):
                raise ValueError(
                    "distributed checkpoint payload must not contain symbolic "
                    f"link directories: {subdirectory_path}"
                )
        for filename in filenames:
            path = os.path.join(directory, filename)
            relative_path = os.path.relpath(path, root).replace(os.sep, "/")
            if relative_path == DISTRIBUTED_CHECKPOINT_META_FILENAME:
                continue
            digest, _identity = _stable_file_sha256(path)
            digests[relative_path] = digest
    if ".metadata" not in digests:
        raise FileNotFoundError(
            f"Missing distributed checkpoint index: {os.path.join(root, '.metadata')}"
        )
    return digests


def _distributed_checkpoint_artifact_contract(checkpoint_path):
    return {
        "schema": DISTRIBUTED_CHECKPOINT_ARTIFACTS_SCHEMA,
        "files": _distributed_checkpoint_payload_digests(checkpoint_path),
    }


def _validate_distributed_checkpoint_artifact_contract(contract, *, source):
    if not isinstance(contract, Mapping) or set(contract) != {"schema", "files"}:
        raise ValueError(f"distributed checkpoint artifact contract is invalid: {source}")
    if contract.get("schema") != DISTRIBUTED_CHECKPOINT_ARTIFACTS_SCHEMA:
        raise ValueError(f"unsupported distributed checkpoint artifact contract: {source}")
    files = contract.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"distributed checkpoint artifact file map is empty: {source}")
    normalized = {}
    for relative_path, digest in files.items():
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or relative_path == DISTRIBUTED_CHECKPOINT_META_FILENAME
            or relative_path.startswith("/")
            or "\\" in relative_path
            or any(part in {"", ".", ".."} for part in relative_path.split("/"))
        ):
            raise ValueError(
                "distributed checkpoint artifact path must be a normalized "
                f"relative path: {relative_path!r}"
            )
        require_sha256_fingerprint(
            digest,
            f"distributed checkpoint artifact {relative_path}",
        )
        normalized[relative_path] = digest
    if ".metadata" not in normalized:
        raise ValueError(f"distributed checkpoint artifact contract omits .metadata: {source}")
    return normalized


def _verify_distributed_checkpoint_artifacts(checkpoint_path, contract, *, source):
    expected = _validate_distributed_checkpoint_artifact_contract(
        contract,
        source=source,
    )
    actual = _distributed_checkpoint_payload_digests(checkpoint_path)
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))
        raise ValueError(
            "distributed checkpoint artifact set mismatch: "
            f"missing={missing}, unexpected={unexpected}: {source}"
        )
    mismatched = sorted(
        relative_path
        for relative_path, digest in actual.items()
        if digest != expected[relative_path]
    )
    if mismatched:
        raise ValueError(
            f"distributed checkpoint artifact digest mismatch: {', '.join(mismatched)}: {source}"
        )
    return expected


def _load_stable_torch_artifact(path, *, map_location, expected_sha256=None):
    """Load one stable regular file and return its payload plus observed digest."""
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str) or not is_sha256_fingerprint(expected_sha256)
    ):
        raise ValueError("checkpoint manifest SHA256 must be a prefixed digest")
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        digest, total = _hash_open_checkpoint_file(handle)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"checkpoint artifact digest mismatch: {path}")
        _require_open_file_unchanged(path, handle, before, total=total)
        handle.seek(0)
        payload = safe_torch_load(handle, map_location=map_location)
        # Loading stays bound to the authenticated open inode. Re-check its
        # identity after deserialization without a second full-file hash.
        _require_open_file_unchanged(
            path,
            handle,
            before,
            total=total,
        )
    return payload, digest


def _load_authenticated_torch_artifact(path, expected_sha256, *, map_location):
    """Load exactly the regular-file bytes authenticated by a manifest digest."""
    payload, _digest = _load_stable_torch_artifact(
        path,
        map_location=map_location,
        expected_sha256=expected_sha256,
    )
    return payload


def _load_authenticated_json_artifact(path, expected_sha256):
    """Parse exactly the regular-file JSON bytes authenticated by a digest."""
    if not isinstance(expected_sha256, str) or not is_sha256_fingerprint(expected_sha256):
        raise ValueError("checkpoint manifest SHA256 must be a prefixed digest")
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        payload = handle.read()
        total = len(payload)
        digest = "sha256:" + hashlib.sha256(payload).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"checkpoint artifact digest mismatch: {path}")
        _require_open_file_unchanged(path, handle, before, total=total)
    parsed = strict_json_loads(payload, source=path)
    if not isinstance(parsed, dict):
        raise ValueError(f"checkpoint JSON artifact must be an object: {path}")
    return parsed


def _load_strict_json_object(path, label):
    """Load one stable regular JSON object without duplicate-key last-wins."""
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        payload = handle.read()
        _require_open_file_unchanged(
            path,
            handle,
            before,
            total=len(payload),
        )
    parsed = strict_json_loads(payload, source=path)
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be an object: {path}")
    return parsed


def resolve_checkpoint_tag_directory(checkpoints_dir, model_tag, *, must_exist=True):
    """Resolve one real checkpoint tag without permitting path/symlink escape."""
    model_tag = _validate_model_tag(model_tag)
    root = os.path.realpath(os.path.abspath(os.fspath(checkpoints_dir)))
    lexical_path = os.path.join(root, model_tag)
    if os.path.islink(lexical_path):
        raise ValueError(f"checkpoint model tag must not be a symbolic link: {lexical_path}")
    resolved = os.path.realpath(lexical_path)
    try:
        contained = os.path.commonpath((root, resolved)) == root
    except ValueError:
        contained = False
    if not contained:
        raise ValueError(
            f"checkpoint model tag resolves outside its family directory: {model_tag!r}"
        )
    if must_exist and not os.path.isdir(resolved):
        raise FileNotFoundError(f"checkpoint model tag directory not found: {resolved}")
    return resolved


def resolve_training_output_model_tag(
    *,
    output_family,
    source_family,
    source_model_tag,
    requested_output_model_tag=None,
    resume=False,
):
    """Resolve a safe output tag for a derived training run.

    Cross-family transitions keep the resolved source tag by default because
    their checkpoint roots differ (for example ``base/d24 -> mid/d24``).
    Starting a fresh run from the same family derives a distinct continuation
    tag, while a true resume is required to write back to the exact tag it
    restored.
    """
    if output_family not in CHECKPOINT_FAMILY_DIRECTORIES:
        raise ValueError(f"unknown output checkpoint family: {output_family!r}")
    if source_family not in CHECKPOINT_FAMILY_DIRECTORIES:
        raise ValueError(f"unknown source checkpoint family: {source_family!r}")
    source_model_tag = _validate_model_tag(source_model_tag, option="source model tag")
    if requested_output_model_tag is not None:
        requested_output_model_tag = _validate_model_tag(
            requested_output_model_tag,
            option="--output-model-tag",
        )
    if not isinstance(resume, bool):
        raise TypeError(f"resume must be bool, got {type(resume).__name__}")

    if resume:
        if source_family != output_family:
            raise ValueError(
                f"resume requires source family {output_family!r}, got {source_family!r}"
            )
        if (
            requested_output_model_tag is not None
            and requested_output_model_tag != source_model_tag
        ):
            raise ValueError(
                "resume requires --output-model-tag to match the restored source tag: "
                f"source={source_model_tag!r}, output={requested_output_model_tag!r}"
            )
        return source_model_tag

    if source_family == output_family:
        output_model_tag = requested_output_model_tag or (
            f"{source_model_tag}-{output_family}-continued"
        )
        if output_model_tag == source_model_tag:
            raise ValueError(
                "a non-resume same-family run requires a distinct --output-model-tag: "
                f"family={output_family!r}, source={source_model_tag!r}"
            )
        return output_model_tag
    return requested_output_model_tag or source_model_tag


def checkpoint_family_directory(family, model_tag, *, base_dir=None):
    """Return the canonical checkpoint directory for one family/tag pair."""
    if family not in CHECKPOINT_FAMILY_DIRECTORIES:
        raise ValueError(f"unknown checkpoint family: {family!r}")
    root = get_base_dir() if base_dir is None else os.fspath(base_dir)
    checkpoints_dir = os.path.join(root, CHECKPOINT_FAMILY_DIRECTORIES[family])
    return resolve_checkpoint_tag_directory(checkpoints_dir, model_tag, must_exist=False)


def preflight_training_checkpoint_dir(checkpoint_dir, *, resume):
    """Fail before training if a new run would reuse a non-empty output tag."""
    if not isinstance(resume, bool):
        raise TypeError(f"resume must be bool, got {type(resume).__name__}")
    checkpoint_dir = os.path.abspath(os.fspath(checkpoint_dir))
    if resume:
        return checkpoint_dir
    if not os.path.lexists(checkpoint_dir):
        return checkpoint_dir
    if os.path.islink(checkpoint_dir) or not os.path.isdir(checkpoint_dir):
        raise FileExistsError(
            f"new training output must be a missing or empty real directory: {checkpoint_dir}"
        )
    entries = sorted(os.listdir(checkpoint_dir))
    if entries:
        preview = ", ".join(entries[:5])
        if len(entries) > 5:
            preview += f", ... (+{len(entries) - 5} more)"
        raise FileExistsError(
            "new training run refuses non-empty checkpoint tag directory "
            f"{checkpoint_dir}: {preview}"
        )
    return checkpoint_dir


def log0(message):
    if int(os.environ.get("RANK", "0")) == 0:
        logger.info(message)


def validate_tokenizer_fingerprint(
    stored_fingerprint,
    runtime_fingerprint,
    source="<memory>",
):
    """Reject a checkpoint whose token ids belong to another tokenizer."""
    if not is_sha256_fingerprint(runtime_fingerprint):
        raise ValueError(f"Invalid runtime tokenizer fingerprint: {runtime_fingerprint!r}")
    if stored_fingerprint is None:
        raise ValueError(
            f"Checkpoint {source} has no {TOKENIZER_FINGERPRINT_KEY}; vocab_size equality is "
            "insufficient to establish token-id compatibility. Retrain the checkpoint with "
            "the current tokenizer."
        )
    if not is_sha256_fingerprint(stored_fingerprint):
        raise ValueError(
            f"Checkpoint {source} has invalid tokenizer_fingerprint {stored_fingerprint!r}"
        )
    if stored_fingerprint != runtime_fingerprint:
        raise ValueError(
            f"Tokenizer fingerprint mismatch for checkpoint {source}: "
            f"checkpoint={stored_fingerprint}, runtime={runtime_fingerprint}. "
            "Do not reuse checkpoints across tokenizer builds."
        )
    return runtime_fingerprint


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


def make_checkpoint_reference(
    source,
    model_tag,
    step,
    checkpoint_sha256_value=None,
):
    """Build the canonical reference used for direct checkpoint parent lineage."""
    reference = {
        "source": source,
        "model_tag": model_tag,
        "step": step,
    }
    if checkpoint_sha256_value is not None:
        reference[CHECKPOINT_SHA256_KEY] = checkpoint_sha256_value
    return normalize_parent_checkpoint(reference, source="checkpoint reference")


def normalize_checkpoint_lineage(payload, source="<memory>"):
    """Return the required canonical checkpoint lineage fields."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"Checkpoint lineage payload must be an object: {source}")
    missing = [key for key in (PARENT_CHECKPOINT_KEY, CONVERSION_METHOD_KEY) if key not in payload]
    if missing:
        raise ValueError(
            f"New checkpoints require explicit lineage metadata; missing fields: {', '.join(missing)}"
        )
    parent_checkpoint = normalize_parent_checkpoint(
        payload.get(PARENT_CHECKPOINT_KEY),
        source=f"{source}.{PARENT_CHECKPOINT_KEY}",
    )
    conversion_method = payload[CONVERSION_METHOD_KEY]
    if not isinstance(conversion_method, str) or not conversion_method.strip():
        raise ValueError(f"{source}.{CONVERSION_METHOD_KEY} must be a non-empty string")
    return {
        PARENT_CHECKPOINT_KEY: parent_checkpoint,
        CONVERSION_METHOD_KEY: conversion_method.strip(),
    }


def validate_checkpoint_lineage(payload, expected=None, source="<memory>"):
    """Normalize lineage and reject disagreement with another artifact."""
    lineage = normalize_checkpoint_lineage(payload, source=source)
    if expected is not None:
        expected_lineage = normalize_checkpoint_lineage(
            expected,
            source=f"expected lineage for {source}",
        )
        if lineage != expected_lineage:
            raise ValueError(
                f"Checkpoint lineage mismatch for {source}: "
                f"stored={lineage!r}, expected={expected_lineage!r}"
            )
    return lineage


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


def _prepare_metadata_for_save(meta_data):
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


def _publish_temporary_file(tmp_path, path, *, allow_replace):
    if allow_replace:
        os.replace(tmp_path, path)
        return
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    except FileExistsError as exc:
        raise FileExistsError(f"immutable checkpoint artifact already exists: {path}") from exc
    else:
        os.close(descriptor)
    try:
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        raise


def _temporary_output_path(path):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    descriptor, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.tmp-",
        dir=directory,
    )
    os.close(descriptor)
    return tmp_path


def _atomic_torch_save(obj, path, *, allow_replace=True):
    tmp_path = _temporary_output_path(path)
    try:
        torch.save(obj, tmp_path)
        _publish_temporary_file(tmp_path, path, allow_replace=allow_replace)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)


def _atomic_json_dump(obj, path, *, allow_replace=True):
    tmp_path = _temporary_output_path(path)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        _publish_temporary_file(tmp_path, path, allow_replace=allow_replace)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)


def _checkpoint_suffix(step):
    if isinstance(step, bool):
        raise TypeError("checkpoint step must be an integer or name, not bool")
    if isinstance(step, int):
        if step < 0:
            raise ValueError(f"checkpoint step must be non-negative, got {step}")
        return f"{step:06d}"
    if isinstance(step, str):
        if not step:
            raise ValueError("checkpoint step/name cannot be empty")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", step):
            raise ValueError(f"Invalid checkpoint step/name: {step!r}")
        return step
    raise TypeError(f"checkpoint step must be int or str, got {type(step).__name__}")


def distributed_checkpoint_path(checkpoint_dir, step):
    """Return the directory for a torch.distributed.checkpoint artifact."""
    return os.path.join(checkpoint_dir, f"dcp_{_checkpoint_suffix(step)}")


def _validate_distributed_checkpoint_bundle(checkpoint_path):
    """Authenticate one DCP directory and return its exact JSON/index snapshots."""
    import torch.distributed.checkpoint as dcp

    root = os.path.realpath(os.path.abspath(os.fspath(checkpoint_path)))
    meta_path = os.path.join(root, DISTRIBUTED_CHECKPOINT_META_FILENAME)
    _require_file(meta_path, "distributed checkpoint metadata")
    raw_meta_data = _load_strict_json_object(
        meta_path,
        "distributed checkpoint metadata",
    )
    checkpoint_schema = raw_meta_data.get("checkpoint_schema")
    if checkpoint_schema != DISTRIBUTED_CHECKPOINT_SCHEMA:
        raise ValueError(f"Unsupported distributed checkpoint schema: {checkpoint_schema!r}")
    artifact_contract = raw_meta_data.get(DISTRIBUTED_CHECKPOINT_ARTIFACTS_KEY)
    if artifact_contract is None:
        raise ValueError(
            f"distributed checkpoint metadata lacks authenticated artifact digests: {meta_path}"
        )

    metadata_path = os.path.join(root, ".metadata")
    metadata_identity = _lstat_checkpoint_file_identity(
        metadata_path,
        "distributed checkpoint index",
    )
    metadata = dcp.FileSystemReader(root).read_metadata()
    if (
        _lstat_checkpoint_file_identity(
            metadata_path,
            "distributed checkpoint index",
        )
        != metadata_identity
    ):
        raise RuntimeError(
            f"distributed checkpoint index changed while it was being read: {metadata_path}"
        )
    _verify_distributed_checkpoint_artifacts(
        root,
        artifact_contract,
        source=meta_path,
    )
    if (
        _lstat_checkpoint_file_identity(
            metadata_path,
            "distributed checkpoint index",
        )
        != metadata_identity
    ):
        raise RuntimeError(
            "distributed checkpoint index changed between parsing and "
            f"artifact authentication: {metadata_path}"
        )
    storage_data = getattr(metadata, "storage_data", None)
    if not isinstance(storage_data, Mapping) or not storage_data:
        raise ValueError(f"distributed checkpoint index has no storage records: {root}")
    for info in storage_data.values():
        relative_path = getattr(info, "relative_path", None)
        offset = getattr(info, "offset", None)
        length = getattr(info, "length", None)
        if (
            not isinstance(relative_path, str)
            or isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
            or isinstance(length, bool)
            or not isinstance(length, int)
            or length < 0
        ):
            raise ValueError(f"distributed checkpoint has an invalid storage record: {info!r}")
        shard_path = os.path.realpath(os.path.join(root, relative_path))
        if os.path.commonpath((root, shard_path)) != root or os.path.islink(shard_path):
            raise ValueError(f"distributed checkpoint shard escapes its directory: {relative_path}")
        _require_file(shard_path, "distributed checkpoint shard")
        if os.path.getsize(shard_path) < offset + length:
            raise ValueError(
                f"distributed checkpoint shard is truncated: {shard_path} "
                f"size={os.path.getsize(shard_path)}, required={offset + length}"
            )
    return raw_meta_data, metadata


def validate_distributed_checkpoint_files(checkpoint_path):
    """Authenticate DCP payload bytes, then verify every referenced extent."""
    _raw_meta_data, metadata = _validate_distributed_checkpoint_bundle(checkpoint_path)
    return metadata


def write_best_distributed_pointer(checkpoint_dir, step, *, metric, value):
    """Atomically point at an immutable numeric DCP selected as best."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("best distributed checkpoint step must be non-negative")
    target = distributed_checkpoint_path(checkpoint_dir, step)
    if not os.path.isdir(target) or not os.path.isfile(
        os.path.join(target, DISTRIBUTED_CHECKPOINT_META_FILENAME)
    ):
        raise FileNotFoundError(f"complete distributed checkpoint not found: {target}")
    validate_distributed_checkpoint_files(target)
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("best distributed checkpoint metric must be non-empty")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("best distributed checkpoint metric value must be finite")
    payload = {
        "schema": BEST_DISTRIBUTED_POINTER_SCHEMA,
        "step": step,
        "checkpoint": os.path.basename(target),
        "metric": metric,
        "value": value,
    }
    os.makedirs(checkpoint_dir, exist_ok=True)
    _atomic_json_dump(payload, os.path.join(checkpoint_dir, BEST_DISTRIBUTED_POINTER_FILENAME))
    return payload


def load_best_distributed_pointer(checkpoint_dir):
    path = os.path.join(checkpoint_dir, BEST_DISTRIBUTED_POINTER_FILENAME)
    _require_file(path, "best distributed checkpoint pointer")
    payload = _load_strict_json_object(
        path,
        "best distributed checkpoint pointer",
    )
    if payload.get("schema") != BEST_DISTRIBUTED_POINTER_SCHEMA:
        raise ValueError(f"invalid best distributed checkpoint pointer: {path}")
    step = payload.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"invalid best distributed checkpoint step: {path}")
    metric = payload.get("metric")
    value = payload.get("value")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError(f"invalid best distributed checkpoint metric: {path}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid best distributed checkpoint metric value: {path}")
    target = distributed_checkpoint_path(checkpoint_dir, step)
    expected = os.path.basename(target)
    if payload.get("checkpoint") != expected:
        raise ValueError(f"best distributed checkpoint pointer target mismatch: {path}")
    if not os.path.isdir(target) or not os.path.isfile(
        os.path.join(target, DISTRIBUTED_CHECKPOINT_META_FILENAME)
    ):
        raise FileNotFoundError(f"complete distributed checkpoint not found: {target}")
    validate_distributed_checkpoint_files(target)
    return payload


def _runtime_model_config(model):
    runtime_model = getattr(model, "_orig_mod", model)
    config = getattr(runtime_model, "config", None)
    if not isinstance(config, GPTConfig):
        raise TypeError(
            "Distributed checkpoints require a runtime model with GPTConfig at model.config"
        )
    expected_shape = (
        resolve_padded_vocab_size(config.vocab_size, config.pad_vocab_size_to),
        config.n_embd,
    )
    vocab_parameters = {
        "transformer.wte.weight": getattr(
            getattr(getattr(runtime_model, "transformer", None), "wte", None),
            "weight",
            None,
        ),
        "lm_head.weight": getattr(getattr(runtime_model, "lm_head", None), "weight", None),
    }
    for name, parameter in vocab_parameters.items():
        if parameter is None:
            raise RuntimeError(f"Runtime model is missing required vocabulary tensor: {name}")
        actual_shape = tuple(int(dim) for dim in parameter.shape)
        if actual_shape != expected_shape:
            raise RuntimeError(
                f"Runtime {name} shape={actual_shape} disagrees with "
                f"GPTConfig shape={expected_shape}"
            )
    return config


def validate_fsdp2_optimizer(optimizer):
    """Reject optimizers whose own collectives conflict with FSDP2 semantics."""
    if optimizer is None:
        return
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError(
            "FSDP2 requires the standard torch.optim.AdamW optimizer; "
            f"got {type(optimizer).__module__}.{type(optimizer).__qualname__}. "
            "MuonAdamW performs its own reduce_scatter/all_gather and is not FSDP2-compatible."
        )


def _is_fsdp2_model(model):
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        return False
    return isinstance(getattr(model, "_orig_mod", model), FSDPModule)


def validate_fsdp2_model_optimizer(model, optimizer):
    validate_fsdp2_optimizer(optimizer)
    if not _is_fsdp2_model(model):
        raise TypeError(
            "distributed_backend='fsdp2' requires a model transformed by "
            "torch.distributed.fsdp.fully_shard"
        )


def _distributed_context(process_group=None):
    dist = torch.distributed
    initialized = dist.is_available() and dist.is_initialized()
    if process_group is not None and not initialized:
        raise RuntimeError("process_group requires an initialized torch.distributed process group")
    if not initialized:
        return False, 0, 1
    return True, dist.get_rank(process_group), dist.get_world_size(process_group)


def _distributed_barrier(enabled, process_group=None):
    if enabled:
        torch.distributed.barrier(group=process_group)


def _broadcast_rank0_object(value, distributed, rank, process_group=None):
    if not distributed:
        return value
    payload = [value if rank == 0 else None]
    torch.distributed.broadcast_object_list(payload, group=process_group, group_src=0)
    return payload[0]


def _optimizer_class_name(optimizer):
    if optimizer is None:
        return None
    return f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"


def _prepare_distributed_checkpoint_metadata(
    meta_data,
    model,
    optimizer,
    step,
    distributed_backend,
    world_size,
):
    if not isinstance(meta_data, Mapping) or meta_data.get("step") != step:
        raise ValueError(
            "Distributed checkpoint metadata step must exactly match the path selector: "
            f"metadata={getattr(meta_data, 'get', lambda *_: None)('step')!r}, path={step!r}"
        )
    prepared = _prepare_metadata_for_save(meta_data)
    if "model_config" not in prepared:
        raise ValueError("Distributed checkpoints require complete model_config metadata")
    runtime_config = serialize_gpt_config(_runtime_model_config(model))
    validate_model_config_compatibility(
        prepared["model_config"],
        runtime_config,
        source="distributed checkpoint metadata and runtime model",
    )
    prepared.update(
        {
            "checkpoint_schema": DISTRIBUTED_CHECKPOINT_SCHEMA,
            "checkpoint_format": DISTRIBUTED_CHECKPOINT_FORMAT,
            "checkpoint_step_selector": step,
            "distributed_backend": distributed_backend,
            "world_size": world_size,
            "has_optimizer": optimizer is not None,
            "optimizer_class": _optimizer_class_name(optimizer),
            "torch_version": torch.__version__,
        }
    )
    return prepared


def _validate_distributed_descriptor_consensus(descriptor, world_size, process_group=None):
    """Fail collectively before I/O when ranks disagree on checkpoint identity."""
    if world_size == 1:
        return
    gathered = [None] * world_size
    torch.distributed.all_gather_object(gathered, descriptor, group=process_group)
    canonical = canonical_json_bytes(descriptor)
    mismatched = [
        rank for rank, item in enumerate(gathered) if canonical_json_bytes(item) != canonical
    ]
    if mismatched:
        raise ValueError(
            "Distributed checkpoint descriptor mismatch across ranks; "
            f"local={descriptor!r}, mismatched_group_ranks={mismatched}"
        )


def _commit_distributed_checkpoint(
    prepared_meta,
    temporary_path,
    final_path,
    *,
    distributed,
    rank,
    process_group,
):
    """Publish a completed staging directory as one immutable checkpoint."""
    _distributed_barrier(distributed, process_group)
    artifact_contract = None
    artifact_error = None
    if rank == 0:
        try:
            artifact_contract = _distributed_checkpoint_artifact_contract(temporary_path)
        except BaseException as exc:
            artifact_error = (
                "Distributed checkpoint authentication failed before commit: "
                f"{type(exc).__name__}: {exc}"
            )
    artifact_result = _broadcast_rank0_object(
        (artifact_contract, artifact_error),
        distributed,
        rank,
        process_group,
    )
    if not isinstance(artifact_result, tuple) or len(artifact_result) != 2:
        raise RuntimeError("distributed checkpoint artifact broadcast returned an invalid result")
    artifact_contract, artifact_error = artifact_result
    if artifact_error is not None:
        raise OSError(artifact_error)
    if not isinstance(artifact_contract, Mapping):
        raise RuntimeError("distributed checkpoint artifact broadcast returned no contract")
    committed_meta = dict(prepared_meta)
    # The published directory is always the authenticated v2 format, including
    # when an internal caller supplies a reduced metadata fixture.
    committed_meta["checkpoint_schema"] = DISTRIBUTED_CHECKPOINT_SCHEMA
    committed_meta["checkpoint_format"] = DISTRIBUTED_CHECKPOINT_FORMAT
    committed_meta[DISTRIBUTED_CHECKPOINT_ARTIFACTS_KEY] = dict(artifact_contract)

    commit_error = None
    if rank == 0:
        try:
            _atomic_json_dump(
                committed_meta,
                os.path.join(temporary_path, DISTRIBUTED_CHECKPOINT_META_FILENAME),
            )
            os.rename(temporary_path, final_path)
        except BaseException as exc:
            commit_error = f"Distributed checkpoint commit failed: {type(exc).__name__}: {exc}"
    commit_error = _broadcast_rank0_object(
        commit_error,
        distributed,
        rank,
        process_group,
    )
    if commit_error is not None:
        raise OSError(commit_error)
    return committed_meta


def _settle_distributed_async_save(
    result,
    local_error,
    *,
    distributed,
    world_size,
    process_group,
):
    """Make every checkpoint rank agree on upload success before commit.

    Without this consensus, a rank whose upload succeeded can enter the commit
    barrier while another rank skips finalize after a local future failure.
    Every surviving rank instead raises the same pre-commit error.
    """
    local_failure = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    if distributed:
        failures = [None] * world_size
        torch.distributed.all_gather_object(
            failures,
            local_failure,
            group=process_group,
        )
    else:
        failures = [local_failure]
    failed_ranks = [
        f"rank {rank}: {failure}" for rank, failure in enumerate(failures) if failure is not None
    ]
    if failed_ranks:
        raise OSError(
            "asynchronous distributed-checkpoint upload failed before commit; "
            + "; ".join(failed_ranks)
        ) from local_error
    return result


def save_distributed_checkpoint(
    checkpoint_dir,
    step,
    model,
    optimizer,
    meta_data,
    *,
    distributed_backend="fsdp2",
    process_group=None,
    async_mode=False,
    async_manager=None,
):
    """Collectively save model/optimizer state with torch.distributed.checkpoint.

    This is an opt-in directory-based format. The legacy .pt checkpoint path is
    intentionally unchanged. A deterministic temporary directory is renamed
    only after DCP and metadata have completed, so the final path is a commit
    marker and existing artifacts are never overwritten. The default remains
    synchronous. ``async_mode=True`` requires an ``AsyncCheckpointManager``;
    DCP first makes a blocking CPU snapshot, then uploads that frozen state in
    the background. Calling the next save, ``join()``, or ``close()`` reports
    any deferred error before another checkpoint can start.
    """
    if not isinstance(async_mode, bool):
        raise TypeError("async_mode must be a bool")
    if async_mode:
        if not isinstance(async_manager, AsyncCheckpointManager):
            raise TypeError("async_mode=True requires an AsyncCheckpointManager instance")
        # Resolve the previous upload/commit before validation or snapshotting
        # any state for the next checkpoint.
        async_manager.prepare_next()
    elif async_manager is not None:
        raise ValueError("async_manager requires async_mode=True")
    if distributed_backend == "fsdp2":
        validate_fsdp2_model_optimizer(model, optimizer)
    elif distributed_backend != "single_process":
        raise ValueError(
            f"distributed_backend must be 'fsdp2' or 'single_process', got {distributed_backend!r}"
        )
    distributed, rank, world_size = _distributed_context(process_group)
    if distributed_backend == "fsdp2" and not distributed:
        raise RuntimeError("FSDP2 distributed checkpoints require initialized torch.distributed")
    descriptor = {
        "checkpoint_dir": os.path.abspath(os.fspath(checkpoint_dir)),
        "step": step,
        "distributed_backend": distributed_backend,
        "model_config": serialize_gpt_config(_runtime_model_config(model)),
        "optimizer_class": _optimizer_class_name(optimizer),
        "world_size": world_size,
    }
    if distributed:
        _validate_distributed_descriptor_consensus(descriptor, world_size, process_group)
    prepared_meta = None
    metadata_error = None
    if rank == 0:
        try:
            prepared_meta = _prepare_distributed_checkpoint_metadata(
                meta_data,
                model,
                optimizer,
                step,
                distributed_backend,
                world_size,
            )
            # Fail on non-JSON metadata before any rank enters DCP collectives.
            json.dumps(prepared_meta, allow_nan=False)
        except Exception as exc:
            if not distributed:
                raise
            metadata_error = f"{type(exc).__name__}: {exc}"
    if distributed:
        broadcast_result = _broadcast_rank0_object(
            (prepared_meta, metadata_error),
            distributed,
            rank,
            process_group,
        )
        if not isinstance(broadcast_result, tuple) or len(broadcast_result) != 2:
            raise RuntimeError(
                "distributed checkpoint metadata broadcast returned an invalid result"
            )
        prepared_meta, metadata_error = broadcast_result
        if metadata_error is not None:
            raise ValueError(
                "Distributed checkpoint metadata validation failed on rank 0: " + metadata_error
            )
    if not isinstance(prepared_meta, dict):
        raise RuntimeError("distributed checkpoint metadata broadcast returned no object")
    final_path = distributed_checkpoint_path(checkpoint_dir, step)
    temporary_path = f"{final_path}.tmp"
    preflight_error = None
    if rank == 0:
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            if os.path.exists(final_path):
                preflight_error = f"Distributed checkpoint already exists: {final_path}"
            elif os.path.exists(temporary_path):
                preflight_error = (
                    "Incomplete distributed checkpoint staging directory exists: " + temporary_path
                )
        except OSError as exc:
            preflight_error = f"Cannot prepare distributed checkpoint directory: {exc}"
    preflight_error = _broadcast_rank0_object(
        preflight_error,
        distributed,
        rank,
        process_group,
    )
    if preflight_error is not None:
        if "already exists" in preflight_error or "staging directory exists" in preflight_error:
            raise FileExistsError(preflight_error)
        raise OSError(preflight_error)

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    options = StateDictOptions(full_state_dict=False, cpu_offload=False, strict=True)
    model_state, optimizer_state = get_state_dict(
        model,
        optimizer if optimizer is not None else [],
        options=options,
    )
    state = {"model": model_state}
    if optimizer is not None:
        state["optimizer"] = optimizer_state

    if async_mode:
        from torch.distributed.checkpoint.staging import (
            DefaultStager,
            StagingOptions,
        )

        # DCP 2.9 requires a CPU-capable process group for async collectives.
        # Keep those collectives off the training NCCL group so an upload may
        # overlap later model updates without changing collective ordering.
        checkpoint_process_group = async_manager.process_group_for_async_save(process_group)
        # This explicit blocking stager is the snapshot boundary. It returns
        # only after every tensor leaf has been copied away from live model and
        # optimizer storage; only the frozen CPU state reaches the I/O thread.
        stager = DefaultStager(
            StagingOptions(
                use_pinned_memory=False,
                use_shared_memory=False,
                use_async_staging=False,
                use_non_blocking_copy=False,
            )
        )

        def start_async_save():
            return dcp.async_save(
                state,
                checkpoint_id=temporary_path,
                process_group=checkpoint_process_group,
                async_stager=stager,
                no_dist=not distributed,
            )

        def finalize_async_save(_dcp_metadata):
            return _commit_distributed_checkpoint(
                prepared_meta,
                temporary_path,
                final_path,
                distributed=distributed,
                rank=rank,
                process_group=checkpoint_process_group,
            )

        def settle_async_save(dcp_metadata, local_error):
            return _settle_distributed_async_save(
                dcp_metadata,
                local_error,
                distributed=distributed,
                world_size=world_size,
                process_group=checkpoint_process_group,
            )

        return async_manager.submit(
            start_async_save,
            finalize=finalize_async_save,
            settle=settle_async_save,
            cleanup=stager.close,
            label=final_path,
        )

    dcp.save(
        state,
        checkpoint_id=temporary_path,
        process_group=process_group,
        no_dist=not distributed,
    )
    return _commit_distributed_checkpoint(
        prepared_meta,
        temporary_path,
        final_path,
        distributed=distributed,
        rank=rank,
        process_group=process_group,
    )


def load_distributed_checkpoint(
    checkpoint_dir,
    step,
    model,
    optimizer=None,
    *,
    distributed_backend=None,
    process_group=None,
):
    """Collectively restore a DCP artifact into an already-constructed model."""
    distributed, _rank, world_size = _distributed_context(process_group)
    requested_backend = distributed_backend
    descriptor = {
        "checkpoint_dir": os.path.abspath(os.fspath(checkpoint_dir)),
        "step": step,
        "distributed_backend": requested_backend,
        "model_config": serialize_gpt_config(_runtime_model_config(model)),
        "optimizer_class": _optimizer_class_name(optimizer),
        "world_size": world_size,
    }
    if distributed:
        _validate_distributed_descriptor_consensus(descriptor, world_size, process_group)
    meta_data = load_distributed_checkpoint_metadata(
        checkpoint_dir,
        step,
        distributed_backend=distributed_backend,
    )
    checkpoint_path = distributed_checkpoint_path(checkpoint_dir, step)
    saved_backend = meta_data.get("distributed_backend")
    if saved_backend == "fsdp2":
        validate_fsdp2_model_optimizer(model, optimizer)
    elif saved_backend != "single_process":
        raise ValueError(f"Unsupported distributed checkpoint backend: {saved_backend!r}")
    if saved_backend == "fsdp2" and not distributed:
        raise RuntimeError("FSDP2 distributed checkpoints require initialized torch.distributed")

    validate_model_config_compatibility(
        meta_data["model_config"],
        _runtime_model_config(model),
        source="runtime model while loading distributed checkpoint",
    )
    if optimizer is not None and not meta_data.get("has_optimizer", False):
        raise ValueError("Distributed checkpoint has no optimizer state")
    saved_optimizer_class = meta_data.get("optimizer_class")
    if optimizer is not None and saved_optimizer_class != _optimizer_class_name(optimizer):
        raise ValueError(
            "Distributed checkpoint optimizer mismatch: "
            f"saved={saved_optimizer_class!r}, runtime={_optimizer_class_name(optimizer)!r}"
        )

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
        set_state_dict,
    )

    options = StateDictOptions(full_state_dict=False, cpu_offload=False, strict=True)
    model_state, optimizer_state = get_state_dict(
        model,
        optimizer if optimizer is not None else [],
        options=options,
    )
    state = {"model": model_state}
    if optimizer is not None:
        state["optimizer"] = optimizer_state
    # Load model and optimizer strictly in separate passes. get_state_dict()
    # materializes AdamW's lazy slot skeleton, so allowing a partial optimizer
    # load would silently turn an "exact" resume into fresh momentum slots.
    dcp.load(
        {"model": state["model"]},
        checkpoint_id=checkpoint_path,
        process_group=process_group,
        no_dist=not distributed,
    )
    if optimizer is not None:
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

        dcp.load(
            {"optimizer": state["optimizer"]},
            checkpoint_id=checkpoint_path,
            process_group=process_group,
            no_dist=not distributed,
            planner=DefaultLoadPlanner(allow_partial_load=False),
        )
    # Re-authenticate after DCP has finished reading but before the restored
    # state is applied. This catches replacement or in-place mutation during
    # either load pass.
    validate_distributed_checkpoint_files(checkpoint_path)
    set_state_dict(
        model,
        optimizer if optimizer is not None else [],
        model_state_dict=state["model"],
        optim_state_dict=state.get("optimizer", {}),
        options=options,
    )
    return meta_data


def _load_distributed_checkpoint_metadata_bundle(
    checkpoint_dir,
    step,
    *,
    distributed_backend=None,
):
    """Read one authenticated DCP metadata bundle without loading tensor shards."""
    checkpoint_path = distributed_checkpoint_path(checkpoint_dir, step)
    meta_path = os.path.join(checkpoint_path, DISTRIBUTED_CHECKPOINT_META_FILENAME)
    raw_meta_data, dcp_metadata = _validate_distributed_checkpoint_bundle(
        checkpoint_path,
    )
    meta_data = normalize_checkpoint_metadata(raw_meta_data, source=meta_path)
    if meta_data.get("checkpoint_format") != DISTRIBUTED_CHECKPOINT_FORMAT:
        raise ValueError(
            f"Unsupported distributed checkpoint format: {meta_data.get('checkpoint_format')!r}"
        )
    if meta_data.get("checkpoint_step_selector") != step:
        raise ValueError(
            "Distributed checkpoint step selector mismatch: "
            f"saved={meta_data.get('checkpoint_step_selector')!r}, requested={step!r}"
        )
    saved_backend = meta_data.get("distributed_backend")
    if distributed_backend is not None and saved_backend != distributed_backend:
        raise ValueError(
            "Distributed checkpoint backend mismatch: "
            f"saved={saved_backend!r}, requested={distributed_backend!r}"
        )
    raw_model_config = raw_meta_data.get("model_config")
    if isinstance(raw_model_config, Mapping):
        physical_rows = _distributed_checkpoint_vocab_rows(
            dcp_metadata,
            expected_width=meta_data["model_config"]["n_embd"],
        )
        resolved_model_config = normalize_gpt_config_for_vocab_rows(
            raw_model_config,
            physical_rows,
        )
        meta_data["model_config"] = resolved_model_config
    return meta_data, dcp_metadata


def load_distributed_checkpoint_metadata(
    checkpoint_dir,
    step,
    *,
    distributed_backend=None,
):
    """Read and validate DCP JSON metadata without loading tensor shards."""
    meta_data, _dcp_metadata = _load_distributed_checkpoint_metadata_bundle(
        checkpoint_dir,
        step,
        distributed_backend=distributed_backend,
    )
    return meta_data


def materialize_distributed_model_checkpoint(
    checkpoint_dir,
    step,
    *,
    repair_partial=False,
):
    """Publish a standard model/meta companion for DCP-only training output.

    DCP remains authoritative for exact distributed resume (including optimizer
    state).  The immutable model/meta companion makes the same numeric step
    consumable by base eval, MID/SFT, layout, conversion, export and serving.
    """
    checkpoint_path = distributed_checkpoint_path(checkpoint_dir, step)
    meta_data, dcp_metadata = _load_distributed_checkpoint_metadata_bundle(
        checkpoint_dir,
        step,
    )
    model_path = os.path.join(checkpoint_dir, f"model_{_checkpoint_suffix(step)}.pt")
    meta_path = os.path.join(checkpoint_dir, f"meta_{_checkpoint_suffix(step)}.json")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError(
            "DCP materialization is an offline single-process operation; run it after torchrun exits"
        )
    existing = [os.path.lexists(path) for path in (model_path, meta_path)]
    if all(existing):
        if os.path.islink(model_path) or os.path.islink(meta_path):
            raise ValueError("distributed model companions must not be symbolic links")
        existing_meta = _load_strict_json_object(
            meta_path,
            "materialized checkpoint metadata",
        )
        if existing_meta.get("materialized_from_distributed_checkpoint") != os.path.basename(
            checkpoint_path
        ):
            raise FileExistsError(
                "existing standard companion belongs to a different distributed checkpoint"
            )
        optimizer_contract = _validate_optimizer_shard_contract(
            existing_meta.get("optimizer_shards"),
            source=meta_path,
        )
        artifact_contract = _validate_numeric_checkpoint_artifacts(
            existing_meta.get(CHECKPOINT_ARTIFACTS_KEY),
            suffix=_checkpoint_suffix(step),
            optimizer_contract=optimizer_contract,
            source=meta_path,
        )
        expected_model_digest = artifact_contract["model"]["sha256"]
        actual_model_digest, _identity = _stable_file_sha256(model_path)
        if actual_model_digest != expected_model_digest:
            raise ValueError(f"materialized checkpoint artifact digest mismatch: {model_path}")
        return {"model_path": model_path, "meta_path": meta_path, "reused": True}
    if any(existing):
        partial_path = model_path if existing[0] else meta_path
        if not repair_partial:
            raise FileExistsError(
                "partial standard companion already exists; inspect it first, then rerun "
                f"with explicit repair enabled if it is disposable: {partial_path}"
            )
        if os.path.islink(partial_path) or not os.path.isfile(partial_path):
            raise ValueError(f"refusing to replace non-regular partial companion: {partial_path}")
        os.unlink(partial_path)

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    raw_model_state = {}
    for key, tensor_meta in dcp_metadata.state_dict_metadata.items():
        if not key.startswith("model.") or not isinstance(tensor_meta, TensorStorageMetadata):
            continue
        tensor = torch.empty(
            tuple(tensor_meta.size),
            dtype=tensor_meta.properties.dtype,
            device="cpu",
        )
        dcp.load({key: tensor}, checkpoint_id=checkpoint_path)
        model_key = key.removeprefix("model.")
        raw_model_state[model_key] = tensor
    validate_distributed_checkpoint_files(checkpoint_path)
    model_state = normalize_compiled_model_state_keys(
        raw_model_state,
        source=f"distributed checkpoint {checkpoint_path}",
    )
    if not model_state:
        raise ValueError("distributed checkpoint reconstructed no model tensor state")
    model_config = GPTConfig(**dict(meta_data["model_config"]))
    validate_checkpoint_model_structure(
        model_state,
        model_config,
        source=f"distributed checkpoint {checkpoint_path}",
    )
    if any(not torch.isfinite(tensor).all() for tensor in model_state.values()):
        raise ValueError("distributed checkpoint contains non-finite model tensors")
    companion_meta = dict(meta_data)
    companion_meta.update(
        {
            "checkpoint_format": "torch.state_dict",
            "materialized_from_distributed_checkpoint": os.path.basename(checkpoint_path),
            "has_optimizer": False,
        }
    )
    save_checkpoint(
        checkpoint_dir,
        step,
        model_state,
        None,
        companion_meta,
        rank=0,
    )
    return {"model_path": model_path, "meta_path": meta_path, "reused": False}


def find_last_distributed_step(checkpoint_dir):
    """Find the newest complete numeric DCP checkpoint."""
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"No distributed checkpoints found in {checkpoint_dir}")
    complete_steps = []
    for name in os.listdir(checkpoint_dir):
        match = re.fullmatch(r"dcp_(\d+)", name)
        if match is None:
            continue
        path = os.path.join(checkpoint_dir, name)
        try:
            if os.path.isfile(os.path.join(path, DISTRIBUTED_CHECKPOINT_META_FILENAME)):
                validate_distributed_checkpoint_files(path)
                complete_steps.append(int(match.group(1)))
        except (FileNotFoundError, ValueError):
            continue
    if not complete_steps:
        raise FileNotFoundError(f"No complete distributed checkpoints found in {checkpoint_dir}")
    return max(complete_steps)


def parse_checkpoint_step(raw):
    if raw in (None, ""):
        return None
    if isinstance(raw, int):
        return raw
    text = str(raw)
    if text == "best":
        return text
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError("checkpoint step must be an integer or 'best'") from exc


def _require_file(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {label}: {path}")


def _drop_removed_model_keys(model_data):
    """Reject parameters whose removal would silently change model semantics."""
    fixed_names = (
        "smear_gate.weight",
        "smear_lambda",
    )
    present = [name for name in fixed_names if name in model_data]
    if present:
        raise ValueError(
            "checkpoint contains unsupported SMear parameters: "
            + ", ".join(present)
            + "; use an explicit versioned converter"
        )


def normalize_compiled_model_state_keys(model_data, *, source="checkpoint model state"):
    """Remove torch.compile's wrapper prefix without silently replacing tensors."""
    if not isinstance(model_data, Mapping):
        raise TypeError(f"{source} must be a mapping, got {type(model_data).__name__}")
    normalized = {}
    original_names = {}
    for raw_name, value in model_data.items():
        if not isinstance(raw_name, str):
            raise TypeError(f"{source} tensor names must be strings, got {type(raw_name).__name__}")
        name = raw_name.removeprefix("_orig_mod.")
        if name in normalized:
            raise ValueError(
                f"{source} contains colliding tensor names after removing the "
                f"torch.compile prefix: {original_names[name]!r} and {raw_name!r} -> {name!r}"
            )
        normalized[name] = value
        original_names[name] = raw_name
    return normalized


def _checkpoint_vocab_rows(model_data, *, expected_width):
    """Return the physical embedding/LM-head row count recorded in a state dict."""
    if not isinstance(model_data, Mapping):
        raise TypeError(
            f"checkpoint model state must be a mapping, got {type(model_data).__name__}"
        )
    rows = {}
    target_names = {"transformer.wte.weight", "lm_head.weight"}
    for raw_name, value in model_data.items():
        name = raw_name
        stripping = True
        while stripping:
            stripping = False
            for prefix in ("_orig_mod.", "module."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    stripping = True
        if name not in target_names:
            continue
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            raise RuntimeError(f"Checkpoint {name} must be a rank-2 tensor")
        if int(value.shape[1]) != expected_width:
            raise RuntimeError(
                f"Checkpoint {name} width={int(value.shape[1])} "
                f"does not match n_embd={expected_width}"
            )
        if name in rows:
            raise RuntimeError(
                f"Checkpoint model state contains duplicate normalized tensor name: {name}"
            )
        rows[name] = int(value.shape[0])
    missing = sorted(target_names - set(rows))
    if missing:
        raise RuntimeError(
            "Checkpoint model state is missing required vocabulary tensors: " + ", ".join(missing)
        )
    unique_rows = set(rows.values())
    if len(unique_rows) != 1:
        raise RuntimeError(
            "Checkpoint vocabulary tensor row mismatch: "
            + ", ".join(f"{name}={count}" for name, count in sorted(rows.items()))
        )
    return next(iter(unique_rows))


def _distributed_checkpoint_vocab_rows(metadata, *, expected_width):
    """Read exact vocabulary tensor shapes from parsed DCP metadata."""
    shapes = {}
    target_names = {"transformer.wte.weight", "lm_head.weight"}
    for raw_name, storage_metadata in metadata.state_dict_metadata.items():
        name = raw_name.removeprefix("model.")
        stripping = True
        while stripping:
            stripping = False
            for prefix in ("_orig_mod.", "module."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    stripping = True
        if name not in target_names:
            continue
        size = getattr(storage_metadata, "size", None)
        if size is None:
            raise RuntimeError(f"Distributed checkpoint {name} has no tensor shape metadata")
        shape = tuple(int(dim) for dim in size)
        if len(shape) != 2:
            raise RuntimeError(f"Distributed checkpoint {name} must be rank-2, got {shape}")
        if shape[1] != expected_width:
            raise RuntimeError(
                f"Distributed checkpoint {name} width={shape[1]} "
                f"does not match n_embd={expected_width}"
            )
        if name in shapes:
            raise RuntimeError(
                f"Distributed checkpoint contains duplicate normalized tensor name: {name}"
            )
        shapes[name] = shape[0]
    missing = sorted(target_names - set(shapes))
    if missing:
        raise RuntimeError(
            "Distributed checkpoint is missing required vocabulary tensors: " + ", ".join(missing)
        )
    if len(set(shapes.values())) != 1:
        raise RuntimeError(
            "Distributed checkpoint vocabulary tensor row mismatch: "
            + ", ".join(f"{name}={rows}" for name, rows in sorted(shapes.items()))
        )
    return next(iter(shapes.values()))


def normalize_gpt_config_for_vocab_rows(config_dict, physical_rows):
    """Validate vocabulary padding metadata against exact physical row count."""
    if not isinstance(config_dict, Mapping):
        raise TypeError(f"config_dict must be a mapping, got {type(config_dict).__name__}")
    if isinstance(physical_rows, bool) or not isinstance(physical_rows, int):
        raise TypeError("physical vocabulary rows must be a positive integer")
    if physical_rows <= 0:
        raise ValueError("physical vocabulary rows must be a positive integer")
    normalized = normalize_gpt_config_dict(config_dict)

    vocab_size = normalized["vocab_size"]
    if physical_rows < vocab_size:
        raise RuntimeError(
            "Checkpoint vocabulary tensors are smaller than the real vocabulary: "
            f"rows={physical_rows}, vocab_size={vocab_size}"
        )
    expected_rows = resolve_padded_vocab_size(
        vocab_size,
        normalized["pad_vocab_size_to"],
    )
    if physical_rows != expected_rows:
        raise RuntimeError(
            "Checkpoint vocabulary padding metadata disagrees with tensor shapes: "
            f"vocab_size={vocab_size}, "
            f"pad_vocab_size_to={normalized['pad_vocab_size_to']}, "
            f"expected_rows={expected_rows}, checkpoint_rows={physical_rows}"
        )
    return normalized


def normalize_gpt_config_for_state_dict(config_dict, model_data, *, source="<memory>"):
    """Bind GPTConfig vocabulary padding metadata to physical state-dict rows."""
    try:
        normalized = normalize_gpt_config_dict(config_dict)
        physical_rows = _checkpoint_vocab_rows(
            model_data,
            expected_width=normalized["n_embd"],
        )
        return normalize_gpt_config_for_vocab_rows(config_dict, physical_rows)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise type(exc)(f"{source}: model_config conflicts with checkpoint tensors: {exc}") from exc


def normalize_checkpoint_metadata_for_state_dict(meta_data, model_data, source="<memory>"):
    """Authenticate checkpoint JSON and bind its architecture to physical tensors."""
    normalized_meta = normalize_checkpoint_metadata(meta_data, source=source)
    raw_model_config = meta_data.get("model_config") if isinstance(meta_data, Mapping) else None
    if isinstance(raw_model_config, Mapping):
        resolved_model_config = normalize_gpt_config_for_state_dict(
            raw_model_config,
            model_data,
            source=source,
        )
        normalized_meta["model_config"] = resolved_model_config
    return normalized_meta


def validate_checkpoint_model_structure(model_data, model_config, *, source="<memory>"):
    """Build a meta GPT and reject state-dict structure mismatches before allocation.

    Removed legacy parameters are discarded before comparison. The validated meta
    model is returned so callers can allocate it only after this check succeeds.
    """
    if not isinstance(model_data, MutableMapping):
        raise TypeError(
            f"checkpoint model state must be a mutable mapping, got {type(model_data).__name__}"
        )
    if not isinstance(model_config, GPTConfig):
        raise TypeError(f"model_config must be GPTConfig, got {type(model_config).__name__}")

    _drop_removed_model_keys(model_data)
    with torch.device("meta"):
        model = GPT(model_config)
    expected_state = model.state_dict()
    expected_keys = set(expected_state)
    checkpoint_keys = set(model_data)
    missing_keys = sorted(expected_keys - checkpoint_keys)
    unexpected_keys = sorted(checkpoint_keys - expected_keys)
    shape_mismatches = []
    for key in sorted(expected_keys & checkpoint_keys):
        checkpoint_value = model_data[key]
        expected_shape = tuple(expected_state[key].shape)
        if not isinstance(checkpoint_value, torch.Tensor):
            shape_mismatches.append(
                f"{key}: checkpoint type={type(checkpoint_value).__name__}, "
                f"expected tensor shape={expected_shape}"
            )
            continue
        checkpoint_shape = tuple(checkpoint_value.shape)
        if checkpoint_shape != expected_shape:
            shape_mismatches.append(
                f"{key}: checkpoint shape={checkpoint_shape}, expected shape={expected_shape}"
            )

    if missing_keys or unexpected_keys or shape_mismatches:
        details = []
        if missing_keys:
            details.append("missing keys: " + ", ".join(missing_keys))
        if unexpected_keys:
            details.append("unexpected keys: " + ", ".join(unexpected_keys))
        if shape_mismatches:
            details.append("shape mismatches: " + "; ".join(shape_mismatches))
        raise RuntimeError(
            f"Checkpoint structure mismatch for {source}:\n  - " + "\n  - ".join(details)
        )
    if model_config.tie_embedding:
        embedding_weight = model_data["transformer.wte.weight"]
        lm_head_weight = model_data["lm_head.weight"]
        if not torch.equal(embedding_weight, lm_head_weight):
            raise RuntimeError(
                f"Checkpoint tied-weight mismatch for {source}: "
                "model_config.tie_embedding=True requires "
                "transformer.wte.weight and lm_head.weight to be identical"
            )
    else:
        embedding_weight = model_data["transformer.wte.weight"]
        lm_head_weight = model_data["lm_head.weight"]
        if (
            embedding_weight.device.type != "meta"
            and lm_head_weight.device.type != "meta"
            and embedding_weight.numel() > 0
            and lm_head_weight.numel() > 0
            and embedding_weight.layout == torch.strided
            and lm_head_weight.layout == torch.strided
            and embedding_weight.device == lm_head_weight.device
            and embedding_weight.untyped_storage().data_ptr()
            == lm_head_weight.untyped_storage().data_ptr()
        ):
            raise RuntimeError(
                f"Checkpoint untied-weight storage alias for {source}: "
                "model_config.tie_embedding=False requires transformer.wte.weight "
                "and lm_head.weight to use independent storage"
            )
    return model


def _checkpoint_collective_context():
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    return (
        distributed,
        torch.distributed.get_world_size() if distributed else 1,
    )


def _checkpoint_rank(distributed):
    return torch.distributed.get_rank() if distributed else 0


def _collect_checkpoint_errors(local_error, *, distributed, world_size):
    errors = [local_error]
    if distributed:
        errors = [None] * world_size
        torch.distributed.all_gather_object(errors, local_error)
    return [error for error in errors if error is not None]


def _optimizer_shard_contract(*, required, world_size):
    return {
        "schema": LEGACY_OPTIMIZER_SHARDS_SCHEMA,
        "required": bool(required),
        "world_size": int(world_size),
    }


def _checkpoint_digest_record(filename, sha256, *, rank=None):
    if not isinstance(filename, str) or os.path.basename(filename) != filename:
        raise ValueError("checkpoint artifact filename must be one basename")
    if not isinstance(sha256, str) or not is_sha256_fingerprint(sha256):
        raise ValueError("checkpoint artifact SHA256 must be a prefixed digest")
    record: dict[str, object] = {"filename": filename, "sha256": sha256}
    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError("checkpoint optimizer artifact rank must be non-negative")
        record["rank"] = rank
    return record


def _validate_numeric_checkpoint_artifacts(
    contract,
    *,
    suffix,
    optimizer_contract,
    source,
):
    if not isinstance(contract, Mapping):
        raise ValueError(f"numeric checkpoint artifact contract must be an object: {source}")
    if set(contract) != {"schema", "model", "optimizers"}:
        raise ValueError(f"numeric checkpoint artifact contract has unexpected fields: {source}")
    if contract.get("schema") != NUMERIC_CHECKPOINT_ARTIFACTS_SCHEMA:
        raise ValueError(f"unsupported numeric checkpoint artifact contract: {source}")

    model = contract.get("model")
    if not isinstance(model, Mapping) or set(model) != {"filename", "sha256"}:
        raise ValueError(f"numeric checkpoint model artifact is invalid: {source}")
    model = _checkpoint_digest_record(model.get("filename"), model.get("sha256"))
    expected_model_filename = f"model_{suffix}.pt"
    if model["filename"] != expected_model_filename:
        raise ValueError(
            f"numeric checkpoint model artifact filename differs from its selector: {source}"
        )

    if optimizer_contract is None:
        raise ValueError(
            f"numeric checkpoint artifacts require an optimizer shard contract: {source}"
        )
    optimizers = contract.get("optimizers")
    if not isinstance(optimizers, list):
        raise ValueError(f"numeric checkpoint optimizer artifacts must be a list: {source}")
    expected_count = optimizer_contract["world_size"] if optimizer_contract["required"] else 0
    if len(optimizers) != expected_count:
        raise ValueError(
            f"numeric checkpoint optimizer artifact count differs from its contract: {source}"
        )
    normalized_optimizers = []
    seen_ranks = set()
    for raw_record in optimizers:
        if not isinstance(raw_record, Mapping) or set(raw_record) != {
            "rank",
            "filename",
            "sha256",
        }:
            raise ValueError(f"numeric checkpoint optimizer artifact is invalid: {source}")
        record = _checkpoint_digest_record(
            raw_record.get("filename"),
            raw_record.get("sha256"),
            rank=raw_record.get("rank"),
        )
        rank = record["rank"]
        if rank >= optimizer_contract["world_size"] or rank in seen_ranks:
            raise ValueError(
                f"numeric checkpoint optimizer artifact rank is invalid or duplicated: {source}"
            )
        expected_filename = f"optim_{suffix}_rank{rank}.pt"
        if record["filename"] != expected_filename:
            raise ValueError(
                "numeric checkpoint optimizer artifact filename differs from its selector: "
                f"{source}"
            )
        seen_ranks.add(rank)
        normalized_optimizers.append(record)
    if seen_ranks != set(range(expected_count)):
        raise ValueError(f"numeric checkpoint optimizer artifact ranks are incomplete: {source}")
    return {
        "schema": NUMERIC_CHECKPOINT_ARTIFACTS_SCHEMA,
        "model": model,
        "optimizers": sorted(normalized_optimizers, key=lambda item: item["rank"]),
    }


def _validate_optimizer_shard_contract(contract, *, source):
    if not isinstance(contract, Mapping):
        raise ValueError(f"optimizer shard contract must be an object: {source}")
    if set(contract) != {"schema", "required", "world_size"}:
        raise ValueError(f"optimizer shard contract has unexpected fields: {source}")
    if contract.get("schema") != LEGACY_OPTIMIZER_SHARDS_SCHEMA:
        raise ValueError(f"unsupported optimizer shard contract: {source}")
    required = contract.get("required")
    world_size = contract.get("world_size")
    if not isinstance(required, bool):
        raise ValueError(f"optimizer shard contract required must be boolean: {source}")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError(f"optimizer shard contract world_size must be positive: {source}")
    return dict(contract)


def _broadcast_checkpoint_object(value, *, distributed, src=0):
    if not distributed:
        return value
    payload = [value]
    torch.distributed.broadcast_object_list(payload, src=src)
    return payload[0]


def _versioned_best_member(checkpoint_dir, relative_path):
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("best checkpoint manifest member path must be non-empty text")
    root = os.path.realpath(os.path.abspath(os.fspath(checkpoint_dir)))
    if os.path.isabs(relative_path):
        raise ValueError("best checkpoint manifest member path must be relative")
    lexical_candidate = os.path.abspath(os.path.join(root, relative_path))
    try:
        lexically_contained = os.path.commonpath((root, lexical_candidate)) == root
    except ValueError:
        lexically_contained = False
    if not lexically_contained:
        raise ValueError("best checkpoint manifest member escapes checkpoint directory")
    # Check the lexical path before realpath: testing only the resolved target
    # misses a symlink at the manifest leaf. Reject intermediate symlinks too,
    # since immutable generations must be real directories and files.
    cursor = root
    for component in os.path.relpath(lexical_candidate, root).split(os.sep):
        if component in {"", "."}:
            continue
        cursor = os.path.join(cursor, component)
        if os.path.islink(cursor):
            raise ValueError(
                f"best checkpoint manifest member must not traverse a symlink: {cursor}"
            )
    candidate = os.path.realpath(lexical_candidate)
    try:
        resolved_contained = os.path.commonpath((root, candidate)) == root
    except ValueError:
        resolved_contained = False
    if not resolved_contained:
        raise ValueError("best checkpoint manifest member escapes checkpoint directory")
    return candidate


def _load_versioned_best_pointer(
    checkpoint_dir,
    *,
    optimizer_rank=None,
    authenticate_artifacts=False,
):
    pointer_path = os.path.abspath(os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME))
    _require_file(pointer_path, "versioned best checkpoint pointer")
    with _open_checkpoint_file(pointer_path) as handle:
        before = os.fstat(handle.fileno())
        pointer_bytes = handle.read()
        _require_open_file_unchanged(
            pointer_path,
            handle,
            before,
            total=len(pointer_bytes),
        )
    pointer = strict_json_loads(pointer_bytes, source=pointer_path)
    if not isinstance(pointer, dict) or pointer.get("schema") != BEST_LEGACY_POINTER_SCHEMA:
        raise ValueError(f"invalid versioned best checkpoint pointer: {pointer_path}")
    step = pointer.get("step")
    world_size = pointer.get("world_size")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"invalid best checkpoint step: {pointer_path}")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError(f"invalid best checkpoint world_size: {pointer_path}")
    version = pointer.get("version")
    version_match = BEST_LEGACY_VERSION_RE.fullmatch(version) if isinstance(version, str) else None
    if version_match is None or int(version_match.group("step")) != step:
        raise ValueError(f"invalid best checkpoint version/step binding: {pointer_path}")
    assert isinstance(version, str)

    resolved = {"step": step, "world_size": world_size, "pointer": pointer}
    for label in ("model", "meta"):
        record = pointer.get(label)
        if not isinstance(record, dict):
            raise ValueError(f"best checkpoint pointer lacks {label}: {pointer_path}")
        expected_path = os.path.join(
            "best_versions",
            version,
            "model.pt" if label == "model" else "meta.json",
        )
        if record.get("path") != expected_path:
            raise ValueError(
                f"best checkpoint {label} path differs from its version: {pointer_path}"
            )
        path = _versioned_best_member(checkpoint_dir, record.get("path"))
        expected_digest = record.get("sha256")
        require_sha256_fingerprint(
            expected_digest,
            f"best checkpoint {label} digest",
        )
        _require_file(path, f"best checkpoint {label}")
        if authenticate_artifacts and label == "model":
            digest, _stat = _stable_file_sha256(path)
            if digest != expected_digest:
                raise ValueError(f"best checkpoint {label} digest mismatch: {path}")
        resolved[f"{label}_path"] = path
        resolved[f"{label}_sha256"] = expected_digest
    raw_meta = _load_authenticated_json_artifact(
        resolved["meta_path"],
        resolved["meta_sha256"],
    )
    resolved["raw_meta"] = raw_meta
    optimizer_contract = _validate_optimizer_shard_contract(
        raw_meta.get("optimizer_shards"),
        source=resolved["meta_path"],
    )
    resolved["optimizer_contract"] = optimizer_contract
    if optimizer_contract["world_size"] != world_size:
        raise ValueError(f"best checkpoint optimizer world_size mismatch: {pointer_path}")
    optimizer_records = pointer.get("optimizers")
    if not isinstance(optimizer_records, list):
        raise ValueError(f"best checkpoint optimizers must be a list: {pointer_path}")
    expected_count = world_size if optimizer_contract["required"] else 0
    if len(optimizer_records) != expected_count:
        raise ValueError(f"best checkpoint optimizer shard count mismatch: {pointer_path}")
    optimizer_artifacts = {}
    for record in optimizer_records:
        rank = record.get("rank") if isinstance(record, dict) else None
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < world_size:
            raise ValueError(f"best checkpoint optimizer rank is invalid: {pointer_path}")
        if rank in optimizer_artifacts:
            raise ValueError(f"best checkpoint optimizer rank is duplicated: {pointer_path}")
        expected_path = os.path.join("best_versions", version, f"optim_rank{rank}.pt")
        if record.get("path") != expected_path:
            raise ValueError(
                f"best checkpoint optimizer path differs from its version: {pointer_path}"
            )
        expected_digest = record.get("sha256")
        if not isinstance(expected_digest, str) or not is_sha256_fingerprint(expected_digest):
            raise ValueError(f"best checkpoint optimizer SHA256 is invalid: {pointer_path}")
        path = _versioned_best_member(checkpoint_dir, record.get("path"))
        _require_file(path, "best checkpoint optimizer shard")
        optimizer_artifacts[rank] = {
            "path": path,
            "sha256": expected_digest,
        }
    resolved["optimizer_artifacts"] = optimizer_artifacts
    if optimizer_rank is not None:
        if (
            isinstance(optimizer_rank, bool)
            or not isinstance(optimizer_rank, int)
            or optimizer_rank not in optimizer_artifacts
        ):
            raise ValueError(
                f"best checkpoint has no unique optimizer shard for rank {optimizer_rank}"
            )
        artifact = optimizer_artifacts[optimizer_rank]
        if authenticate_artifacts:
            digest, _authenticated_stat = _stable_file_sha256(artifact["path"])
            if digest != artifact["sha256"]:
                raise ValueError(f"best checkpoint optimizer digest mismatch: {artifact['path']}")
        resolved["optimizer_path"] = artifact["path"]
        resolved["optimizer_sha256"] = artifact["sha256"]
    return resolved


def load_best_legacy_pointer(checkpoint_dir, *, optimizer_rank=None):
    """Resolve and authenticate the current immutable legacy best generation."""
    return _load_versioned_best_pointer(
        checkpoint_dir,
        optimizer_rank=optimizer_rank,
        authenticate_artifacts=True,
    )


def _save_versioned_best(checkpoint_dir, model_data, optimizer_data, meta_data, rank):
    """Publish immutable best artifacts, then atomically replace one pointer."""
    distributed, world_size = _checkpoint_collective_context()
    actual_rank = _checkpoint_rank(distributed)
    rank_error = None
    if rank != actual_rank:
        rank_error = f"rank argument {rank} does not match process-group rank {actual_rank}"
    rank_errors = _collect_checkpoint_errors(
        rank_error,
        distributed=distributed,
        world_size=world_size,
    )
    if rank_errors:
        raise ValueError("best checkpoint rank mismatch: " + "; ".join(rank_errors))
    if distributed:
        _validate_distributed_descriptor_consensus(
            {
                "checkpoint_dir": os.path.abspath(os.fspath(checkpoint_dir)),
                "step": meta_data.get("step") if isinstance(meta_data, Mapping) else None,
                "optimizer_required": optimizer_data is not None,
                "world_size": world_size,
            },
            world_size,
        )
    stage = None
    stage_error = None
    if rank == 0:
        try:
            pointer_path = os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME)
            if os.path.isfile(pointer_path):
                old_pointer = _load_versioned_best_pointer(checkpoint_dir)["pointer"]
                old_version = old_pointer.get("version")
                if not isinstance(old_version, str) or not BEST_LEGACY_VERSION_RE.fullmatch(
                    old_version
                ):
                    raise ValueError("existing best checkpoint version is invalid")
                _versioned_best_member(
                    checkpoint_dir,
                    os.path.join("best_versions", old_version),
                )
            prepared = _prepare_metadata_for_save(meta_data)
            prepared["optimizer_shards"] = _optimizer_shard_contract(
                required=optimizer_data is not None,
                world_size=world_size,
            )
            if "model_config" in prepared:
                prepared["model_config"] = normalize_gpt_config_for_state_dict(
                    prepared["model_config"],
                    model_data,
                    source=f"best checkpoint save in {checkpoint_dir}",
                )
            selected_step = prepared.get("step")
            if (
                isinstance(selected_step, bool)
                or not isinstance(selected_step, int)
                or selected_step < 0
            ):
                raise ValueError("best checkpoint metadata step must be a non-negative integer")
            version = f"{selected_step:06d}-{uuid.uuid4().hex}"
            version_dir = os.path.join(checkpoint_dir, "best_versions", version)
            os.makedirs(version_dir, exist_ok=False)
            model_path = os.path.join(version_dir, "model.pt")
            meta_path = os.path.join(version_dir, "meta.json")
            _atomic_torch_save(model_data, model_path, allow_replace=False)
            _atomic_json_dump(prepared, meta_path, allow_replace=False)
            stage = {
                "step": selected_step,
                "version": version,
                "version_dir": version_dir,
                "model_path": model_path,
                "meta_path": meta_path,
            }
        except Exception as exc:
            stage_error = f"{type(exc).__name__}: {exc}"
    stage, stage_error = _broadcast_checkpoint_object((stage, stage_error), distributed=distributed)
    if stage_error is not None:
        raise RuntimeError("best checkpoint staging failed on rank 0: " + stage_error)
    if not isinstance(stage, dict):
        raise RuntimeError("best checkpoint staging returned no descriptor")

    if distributed:
        torch.distributed.barrier()
    local_error = None
    if optimizer_data is not None:
        try:
            optimizer_path = os.path.join(stage["version_dir"], f"optim_rank{rank}.pt")
            _atomic_torch_save(optimizer_data, optimizer_path, allow_replace=False)
        except Exception as exc:
            local_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = [local_error]
    if distributed:
        errors = [None] * world_size
        torch.distributed.all_gather_object(errors, local_error)
    errors = [error for error in errors if error is not None]
    if errors:
        if rank == 0:
            shutil.rmtree(stage["version_dir"], ignore_errors=True)
        raise RuntimeError("best checkpoint optimizer staging failed: " + "; ".join(errors))

    publish_error = None
    if rank == 0:
        try:

            def record(path):
                digest, _stat = _stable_file_sha256(path)
                return {
                    "path": os.path.relpath(path, checkpoint_dir),
                    "sha256": digest,
                }

            optimizers = []
            if optimizer_data is not None:
                for shard_rank in range(world_size):
                    optimizer_path = os.path.join(
                        stage["version_dir"], f"optim_rank{shard_rank}.pt"
                    )
                    optimizers.append({"rank": shard_rank, **record(optimizer_path)})
            pointer = {
                "schema": BEST_LEGACY_POINTER_SCHEMA,
                "step": stage["step"],
                "version": stage["version"],
                "world_size": world_size,
                "model": record(stage["model_path"]),
                "meta": record(stage["meta_path"]),
                "optimizers": optimizers,
            }
            _atomic_json_dump(
                pointer,
                os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME),
                allow_replace=True,
            )
        except Exception as exc:
            publish_error = f"{type(exc).__name__}: {exc}"
    publish_error = _broadcast_checkpoint_object(publish_error, distributed=distributed)
    if publish_error is not None:
        raise RuntimeError("best checkpoint pointer publication failed: " + publish_error)
    if distributed:
        torch.distributed.barrier()
    return stage


def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    if step == "best":
        return _save_versioned_best(checkpoint_dir, model_data, optimizer_data, meta_data, rank)
    if not isinstance(meta_data, Mapping) or meta_data.get("step") != step:
        raise ValueError(
            "numeric checkpoint metadata step must exactly match the path selector: "
            f"metadata={getattr(meta_data, 'get', lambda *_: None)('step')!r}, path={step!r}"
        )
    suffix = _checkpoint_suffix(step)
    distributed, world_size = _checkpoint_collective_context()
    actual_rank = _checkpoint_rank(distributed)
    rank_error = None
    if rank != actual_rank:
        rank_error = f"rank argument {rank} does not match process-group rank {actual_rank}"
    rank_errors = _collect_checkpoint_errors(
        rank_error,
        distributed=distributed,
        world_size=world_size,
    )
    if rank_errors:
        raise ValueError("checkpoint rank mismatch: " + "; ".join(rank_errors))
    if distributed:
        _validate_distributed_descriptor_consensus(
            {
                "checkpoint_dir": os.path.abspath(os.fspath(checkpoint_dir)),
                "step": step,
                "optimizer_required": optimizer_data is not None,
                "world_size": world_size,
            },
            world_size,
        )

    prepared_meta = None
    prepare_error = None
    if rank == 0:
        try:
            prepared_meta = _prepare_metadata_for_save(meta_data)
            prepared_meta["optimizer_shards"] = _optimizer_shard_contract(
                required=optimizer_data is not None,
                world_size=world_size,
            )
            if "model_config" in prepared_meta:
                prepared_meta["model_config"] = normalize_gpt_config_for_state_dict(
                    prepared_meta["model_config"],
                    model_data,
                    source=f"distributed checkpoint save in {checkpoint_dir}",
                )
            json.dumps(prepared_meta, allow_nan=False)
        except BaseException as exc:
            prepare_error = f"{type(exc).__name__}: {exc}"
    prepared_meta, prepare_error = _broadcast_checkpoint_object(
        (prepared_meta, prepare_error),
        distributed=distributed,
    )
    if prepare_error is not None:
        raise ValueError("checkpoint metadata preparation failed on rank 0: " + prepare_error)
    if not isinstance(prepared_meta, dict):
        raise RuntimeError("checkpoint metadata broadcast returned no object")

    target_paths = []
    if rank == 0:
        target_paths.extend(
            (
                os.path.join(checkpoint_dir, f"model_{suffix}.pt"),
                os.path.join(checkpoint_dir, f"meta_{suffix}.json"),
            )
        )
    if optimizer_data is not None:
        target_paths.append(os.path.join(checkpoint_dir, f"optim_{suffix}_rank{rank:d}.pt"))
    existing = [path for path in target_paths if os.path.lexists(path)]
    preflight_error = None
    if existing:
        preflight_error = f"rank {rank}: " + ", ".join(existing)
    preflight_errors = _collect_checkpoint_errors(
        preflight_error,
        distributed=distributed,
        world_size=world_size,
    )
    if preflight_errors:
        raise FileExistsError(
            "immutable checkpoint selector already has target artifact(s): "
            + "; ".join(preflight_errors)
        )

    model_path = None
    model_error = None
    if rank == 0:
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            model_path = os.path.join(checkpoint_dir, f"model_{suffix}.pt")
            _atomic_torch_save(model_data, model_path, allow_replace=False)
            logger.info(f"Saved model parameters to: {model_path}")
        except BaseException as exc:
            model_error = f"{type(exc).__name__}: {exc}"
    model_error = _broadcast_checkpoint_object(model_error, distributed=distributed)
    if model_error is not None:
        raise RuntimeError("checkpoint model save failed on rank 0: " + model_error)
    if rank == 0 and model_path is None:
        raise RuntimeError("checkpoint model save completed without a model path")

    optimizer_path = None
    optimizer_error = None
    if optimizer_data is not None:
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            optimizer_path = os.path.join(checkpoint_dir, f"optim_{suffix}_rank{rank:d}.pt")
            _atomic_torch_save(optimizer_data, optimizer_path, allow_replace=False)
            logger.info(f"Saved optimizer state to: {optimizer_path}")
        except BaseException as exc:
            optimizer_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    optimizer_errors = _collect_checkpoint_errors(
        optimizer_error,
        distributed=distributed,
        world_size=world_size,
    )
    if optimizer_errors:
        raise RuntimeError(
            "checkpoint optimizer shard save failed before metadata commit: "
            + "; ".join(optimizer_errors)
        )
    if optimizer_data is not None and optimizer_path is None:
        raise RuntimeError("checkpoint optimizer save completed without an optimizer path")

    # Authenticate every immutable tensor artifact before publishing the JSON
    # metadata commit marker. Numeric checkpoints previously re-hashed the file
    # at load time and compared it with itself, which could not detect a later
    # replacement by another valid torch artifact.
    model_artifact = None
    optimizer_artifact = None
    artifact_error = None
    try:
        if rank == 0:
            assert model_path is not None
            model_digest, _model_identity = _stable_file_sha256(model_path)
            model_artifact = _checkpoint_digest_record(
                os.path.basename(model_path),
                model_digest,
            )
        if optimizer_data is not None:
            assert optimizer_path is not None
            optimizer_digest, _optimizer_identity = _stable_file_sha256(optimizer_path)
            optimizer_artifact = _checkpoint_digest_record(
                os.path.basename(optimizer_path),
                optimizer_digest,
                rank=rank,
            )
    except BaseException as exc:
        artifact_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    artifact_errors = _collect_checkpoint_errors(
        artifact_error,
        distributed=distributed,
        world_size=world_size,
    )
    if artifact_errors:
        raise RuntimeError(
            "checkpoint artifact authentication failed before metadata commit: "
            + "; ".join(artifact_errors)
        )

    optimizer_artifacts = [optimizer_artifact]
    if distributed:
        optimizer_artifacts = [None] * world_size
        torch.distributed.all_gather_object(optimizer_artifacts, optimizer_artifact)

    artifact_contract_error = None
    if rank == 0:
        try:
            optimizer_artifacts = [
                record for record in optimizer_artifacts if isinstance(record, dict)
            ]

            def optimizer_artifact_rank(item: dict[str, object]) -> int:
                rank_value = item.get("rank")
                if isinstance(rank_value, bool) or not isinstance(rank_value, int):
                    raise ValueError("optimizer artifact rank must be an integer")
                return rank_value

            artifact_contract = {
                "schema": NUMERIC_CHECKPOINT_ARTIFACTS_SCHEMA,
                "model": model_artifact,
                "optimizers": sorted(
                    optimizer_artifacts,
                    key=optimizer_artifact_rank,
                ),
            }
            artifact_contract = _validate_numeric_checkpoint_artifacts(
                artifact_contract,
                suffix=suffix,
                optimizer_contract=prepared_meta["optimizer_shards"],
                source=f"numeric checkpoint {suffix}",
            )
            prepared_meta[CHECKPOINT_ARTIFACTS_KEY] = artifact_contract
            prepared_meta[CHECKPOINT_SHA256_KEY] = artifact_contract["model"]["sha256"]
            json.dumps(prepared_meta, allow_nan=False)
        except BaseException as exc:
            artifact_contract_error = f"{type(exc).__name__}: {exc}"
    prepared_meta, artifact_contract_error = _broadcast_checkpoint_object(
        (prepared_meta, artifact_contract_error),
        distributed=distributed,
    )
    if artifact_contract_error is not None:
        raise RuntimeError(
            "checkpoint artifact contract preparation failed on rank 0: " + artifact_contract_error
        )

    metadata_error = None
    if rank == 0:
        try:
            meta_path = os.path.join(checkpoint_dir, f"meta_{suffix}.json")
            _atomic_json_dump(prepared_meta, meta_path, allow_replace=False)
            logger.info(f"Saved metadata commit marker to: {meta_path}")
        except BaseException as exc:
            metadata_error = f"{type(exc).__name__}: {exc}"
    metadata_error = _broadcast_checkpoint_object(metadata_error, distributed=distributed)
    if metadata_error is not None:
        raise RuntimeError("checkpoint metadata commit failed on rank 0: " + metadata_error)
    return prepared_meta


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0):
    suffix = _checkpoint_suffix(step)
    versioned_best = None
    if step == "best" and os.path.isfile(
        os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME)
    ):
        versioned_best = _load_versioned_best_pointer(checkpoint_dir)
    # Validate architecture metadata before loading potentially large tensor files.
    meta_path = (
        versioned_best["meta_path"]
        if versioned_best is not None
        else os.path.join(checkpoint_dir, f"meta_{suffix}.json")
    )
    _require_file(meta_path, "checkpoint metadata")
    if versioned_best is not None:
        raw_meta_data = versioned_best["raw_meta"]
    else:
        raw_meta_data = _load_strict_json_object(
            meta_path,
            "checkpoint metadata",
        )
    meta_data = normalize_checkpoint_metadata(raw_meta_data, source=meta_path)
    if versioned_best is None and isinstance(step, int) and meta_data.get("step") != step:
        raise ValueError(
            "numeric checkpoint metadata step differs from its filename selector: "
            f"metadata={meta_data.get('step')!r}, path={step!r}: {meta_path}"
        )
    optimizer_contract = raw_meta_data.get("optimizer_shards")
    if optimizer_contract is not None:
        optimizer_contract = _validate_optimizer_shard_contract(
            optimizer_contract,
            source=meta_path,
        )
    artifact_contract = (
        raw_meta_data.get(CHECKPOINT_ARTIFACTS_KEY) if versioned_best is None else None
    )
    if artifact_contract is not None:
        artifact_contract = _validate_numeric_checkpoint_artifacts(
            artifact_contract,
            suffix=suffix,
            optimizer_contract=optimizer_contract,
            source=meta_path,
        )
        stored_checkpoint_digest = raw_meta_data.get(CHECKPOINT_SHA256_KEY)
        if stored_checkpoint_digest != artifact_contract["model"]["sha256"]:
            raise ValueError(
                f"numeric checkpoint model digest disagrees with metadata: {meta_path}"
            )
    # Load the model state
    model_path = (
        versioned_best["model_path"]
        if versioned_best is not None
        else os.path.join(checkpoint_dir, f"model_{suffix}.pt")
    )
    _require_file(model_path, "model checkpoint")
    if versioned_best is not None:
        expected_model_sha256 = versioned_best["model_sha256"]
    elif artifact_contract is not None:
        expected_model_sha256 = artifact_contract["model"]["sha256"]
    else:
        logger.warning(
            "Loading legacy numeric checkpoint without persisted artifact digests: %s",
            meta_path,
        )
    if versioned_best is None and artifact_contract is None:
        model_data, checkpoint_sha256 = _load_stable_torch_artifact(
            model_path,
            map_location=device,
        )
    else:
        model_data = _load_authenticated_torch_artifact(
            model_path,
            expected_model_sha256,
            map_location=device,
        )
        checkpoint_sha256 = expected_model_sha256
    _drop_removed_model_keys(model_data)
    meta_data = normalize_checkpoint_metadata_for_state_dict(
        raw_meta_data,
        model_data,
        source=meta_path,
    )
    meta_data[CHECKPOINT_SHA256_KEY] = checkpoint_sha256
    if versioned_best is not None:
        meta_data[RESOLVED_BEST_VERSION_KEY] = versioned_best["pointer"]["version"]
        meta_data[RESOLVED_CHECKPOINT_STEP_KEY] = versioned_best["step"]
    # Load the optimizer state if requested
    optimizer_data = None
    if load_optimizer:
        if optimizer_contract is None:
            raise ValueError(
                f"optimizer checkpoint metadata lacks optimizer_shards contract: {meta_path}"
            )
        if optimizer_contract is not None:
            if not optimizer_contract["required"]:
                raise ValueError(f"checkpoint metadata declares no optimizer state: {meta_path}")
            _distributed, runtime_world_size = _checkpoint_collective_context()
            if optimizer_contract["world_size"] != runtime_world_size:
                raise ValueError(
                    "optimizer checkpoint world_size differs from runtime: "
                    f"saved={optimizer_contract['world_size']}, "
                    f"runtime={runtime_world_size}: {meta_path}"
                )
            if rank >= optimizer_contract["world_size"]:
                raise ValueError(
                    f"optimizer rank {rank} is outside checkpoint world_size "
                    f"{optimizer_contract['world_size']}: {meta_path}"
                )
        if versioned_best is not None:
            artifact = versioned_best["optimizer_artifacts"].get(rank)
            if artifact is None:
                raise ValueError(f"best checkpoint has no unique optimizer shard for rank {rank}")
            optimizer_data = _load_authenticated_torch_artifact(
                artifact["path"],
                artifact["sha256"],
                map_location=device,
            )
            current_best = _load_versioned_best_pointer(checkpoint_dir)
            if current_best["pointer"] != versioned_best["pointer"]:
                raise RuntimeError(
                    "versioned best checkpoint pointer changed while optimizer state "
                    "was being loaded"
                )
        else:
            optimizer_path = os.path.join(
                checkpoint_dir,
                f"optim_{suffix}_rank{rank:d}.pt",
            )
            _require_file(optimizer_path, "optimizer checkpoint")
            if artifact_contract is None:
                optimizer_data = safe_torch_load(optimizer_path, map_location=device)
            else:
                optimizer_artifacts = {
                    record["rank"]: record for record in artifact_contract["optimizers"]
                }
                artifact = optimizer_artifacts.get(rank)
                if artifact is None:
                    raise ValueError(
                        f"numeric checkpoint has no optimizer digest for rank {rank}: {meta_path}"
                    )
                optimizer_data = _load_authenticated_torch_artifact(
                    optimizer_path,
                    artifact["sha256"],
                    map_location=device,
                )
    return model_data, optimizer_data, meta_data


def _legacy_optimizer_shards_complete(checkpoint_dir, suffix, raw_meta):
    contract = raw_meta.get("optimizer_shards") if isinstance(raw_meta, Mapping) else None
    if contract is None:
        return True
    contract = _validate_optimizer_shard_contract(
        contract,
        source=os.path.join(checkpoint_dir, f"meta_{suffix}.json"),
    )
    if not contract["required"]:
        return True
    return all(
        os.path.isfile(os.path.join(checkpoint_dir, f"optim_{suffix}_rank{rank}.pt"))
        for rank in range(contract["world_size"])
    )


def _legacy_numeric_checkpoint_complete(checkpoint_dir, step):
    suffix = _checkpoint_suffix(step)
    model_path = os.path.join(checkpoint_dir, f"model_{suffix}.pt")
    meta_path = os.path.join(checkpoint_dir, f"meta_{suffix}.json")
    if not os.path.isfile(model_path) or not os.path.isfile(meta_path):
        return False
    try:
        raw_meta = _load_strict_json_object(
            meta_path,
            "checkpoint metadata",
        )
        return _legacy_optimizer_shards_complete(checkpoint_dir, suffix, raw_meta)
    except (OSError, ValueError, TypeError) as exc:
        log0(f"Ignoring incomplete checkpoint {meta_path}: {exc}")
        return False


def build_model(
    checkpoint_dir,
    step,
    device,
    phase,
    *,
    optimize_for_inference=False,
):
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    if phase not in {"train", "eval"}:
        raise ValueError(f"invalid checkpoint phase: {phase}")
    if not isinstance(optimize_for_inference, bool):
        raise TypeError("optimize_for_inference must be a bool")
    if optimize_for_inference and phase != "eval":
        raise ValueError("optimize_for_inference requires phase='eval'")
    model_data, _optimizer_data, meta_data = load_checkpoint(
        checkpoint_dir, step, device, load_optimizer=False
    )
    # Normalize state-dict keys emitted by torch.compile's OptimizedModule wrapper.
    model_data = normalize_compiled_model_state_keys(
        model_data,
        source=f"checkpoint {checkpoint_dir} step {step}",
    )
    model_config_kwargs = dict(meta_data["model_config"])
    log0(f"Building model with config: {model_config_kwargs}")
    model_config = GPTConfig(**model_config_kwargs)
    model = validate_checkpoint_model_structure(
        model_data,
        model_config,
        source=f"checkpoint {checkpoint_dir} step {step}",
    )
    if device.type in {"cpu", "mps"}:
        # Convert bfloat16 tensors only after structure validation, so a bad
        # checkpoint cannot trigger a full-size float32 allocation first.
        model_data = {
            key: value.float() if value.dtype == torch.bfloat16 else value
            for key, value in model_data.items()
        }
    # ``model`` is still on meta. assign=True materializes checkpoint-backed
    # parameters directly, avoiding a full random initialization that would be
    # immediately overwritten and would also consume RNG state. Only the two
    # non-persistent RoPE buffers need explicit runtime construction.
    model.load_state_dict(model_data, strict=True, assign=True)
    model.retie_embeddings()
    # Drop checkpoint tensor references before an optional one-time dtype
    # conversion, otherwise peak memory contains both full state dictionaries.
    del model_data
    head_dim = model.config.n_embd // model.config.n_head
    cos, sin = model._precompute_rotary_embeddings(
        model.rotary_seq_len,
        head_dim,
        device=device,
    )
    model.cos, model.sin = cos, sin
    # Put the model in the right training phase / mode
    if optimize_for_inference:
        model.optimize_for_inference()
    elif phase == "eval":
        model.eval()
    else:
        model.train()
    # Load the Tokenizer
    tokenizer, _token_bytes, _runtime_tokenizer_dir = load_tokenizer_bundle()
    runtime_tokenizer_fingerprint = tokenizer.semantic_fingerprint
    if not isinstance(runtime_tokenizer_fingerprint, str):
        raise RuntimeError("loaded tokenizer has no authenticated semantic fingerprint")
    stored_tokenizer_fingerprint = meta_data.get(TOKENIZER_FINGERPRINT_KEY)
    validate_tokenizer_fingerprint(
        stored_tokenizer_fingerprint,
        runtime_tokenizer_fingerprint,
        source=f"{checkpoint_dir} step {step}",
    )
    # Derived checkpoints bind themselves to the tokenizer that was validated.
    meta_data[TOKENIZER_FINGERPRINT_KEY] = runtime_tokenizer_fingerprint
    # Sanity check: compatibility between model and tokenizer
    if tokenizer.get_vocab_size() != model_config_kwargs["vocab_size"]:
        raise ValueError(
            f"tokenizer vocab size {tokenizer.get_vocab_size()} does not match "
            f"model config vocab size {model_config_kwargs['vocab_size']}"
        )
    return model, tokenizer, meta_data


def find_last_step(checkpoint_dir):
    """Return the newest numeric selector with both model and metadata files."""
    complete_steps = []
    for filename in os.listdir(checkpoint_dir):
        match = re.fullmatch(r"model_(\d+)\.pt", filename)
        if match is None:
            continue
        model_path = os.path.join(checkpoint_dir, filename)
        if not os.path.isfile(model_path):
            continue
        step = int(match.group(1))
        if _legacy_numeric_checkpoint_complete(checkpoint_dir, step):
            complete_steps.append(step)
        else:
            log0(f"Ignoring incomplete checkpoint selector {step}: {model_path}")
    if not complete_steps:
        raise FileNotFoundError(f"No complete checkpoints found in {checkpoint_dir}")
    return max(complete_steps)


def _latest_complete_resume_commit(checkpoint_dir):
    """Return the highest committed training step across every checkpoint format.

    Exact resume writes back into the same immutable model-tag directory.  A
    format-local lookup is therefore insufficient: a legacy numeric checkpoint
    may be older than a DCP commit, while a versioned legacy best generation may
    exist between periodic numeric saves.  Only the currently published best
    generations count; retained superseded generations are GC history, not
    selectable commits.
    """
    checkpoint_dir = os.path.realpath(os.path.abspath(os.fspath(checkpoint_dir)))
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"checkpoint tag directory not found: {checkpoint_dir}")

    commits = {}

    def record(step, checkpoint_format):
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(
                f"invalid {checkpoint_format} checkpoint step {step!r}: {checkpoint_dir}"
            )
        commits.setdefault(step, set()).add(checkpoint_format)

    with contextlib.suppress(FileNotFoundError):
        record(find_last_step(checkpoint_dir), "legacy_numeric")
    with contextlib.suppress(FileNotFoundError):
        record(find_last_distributed_step(checkpoint_dir), "distributed_numeric")

    legacy_best_path = os.path.join(
        checkpoint_dir,
        BEST_LEGACY_POINTER_FILENAME,
    )
    if os.path.lexists(legacy_best_path):
        record(
            _load_versioned_best_pointer(checkpoint_dir)["step"],
            "legacy_versioned_best",
        )

    distributed_best_path = os.path.join(
        checkpoint_dir,
        BEST_DISTRIBUTED_POINTER_FILENAME,
    )
    if os.path.lexists(distributed_best_path):
        record(
            load_best_distributed_pointer(checkpoint_dir)["step"],
            "distributed_best",
        )

    if not commits:
        raise FileNotFoundError(f"no complete resume checkpoints found in {checkpoint_dir}")
    latest_step = max(commits)
    return {
        "step": latest_step,
        "formats": tuple(sorted(commits[latest_step])),
        "checkpoint_dir": checkpoint_dir,
    }


def require_latest_resume_checkpoint(checkpoint_dir, resolved_step):
    """Fail collectively unless exact resume selected the tag's latest commit.

    Numeric files and DCP directories are immutable.  Continuing an older
    selector in the same tag would eventually collide with a newer committed
    artifact, often only after expensive training.  Best selectors are compared
    by their resolved integer step so legacy versioned-best and distributed-best
    pointers participate in the same rule.
    """
    if isinstance(resolved_step, bool) or not isinstance(resolved_step, int) or resolved_step < 0:
        raise ValueError(
            f"resolved resume step must be a non-negative integer, got {resolved_step!r}"
        )
    checkpoint_dir = os.path.realpath(os.path.abspath(os.fspath(checkpoint_dir)))
    distributed, world_size = _checkpoint_collective_context()
    if distributed:
        _validate_distributed_descriptor_consensus(
            {
                "checkpoint_dir": checkpoint_dir,
                "resolved_step": resolved_step,
            },
            world_size,
        )

    rank = _checkpoint_rank(distributed)
    result = None
    if rank == 0:
        try:
            result = {
                "commit": _latest_complete_resume_commit(checkpoint_dir),
                "error": None,
            }
        except Exception as exc:
            result = {
                "commit": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    result = _broadcast_checkpoint_object(result, distributed=distributed)
    if not isinstance(result, dict):
        raise RuntimeError("latest checkpoint preflight returned no result object")
    if result["error"] is not None:
        raise ValueError("latest resume checkpoint preflight failed: " + result["error"])

    latest = result["commit"]
    if resolved_step != latest["step"]:
        formats = ", ".join(latest["formats"])
        raise ValueError(
            "exact resume requires the newest complete checkpoint committed under "
            "the same model tag: "
            f"requested_step={resolved_step}, latest_step={latest['step']}, "
            f"latest_formats={formats}, checkpoint_dir={checkpoint_dir}. "
            "Resume the latest commit or start a new lineage/output tag; immutable "
            "future artifacts will not be overwritten."
        )
    return latest


def _has_complete_checkpoint(checkpoint_dir, step):
    if step == "best" and os.path.isfile(
        os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME)
    ):
        try:
            _load_versioned_best_pointer(checkpoint_dir)
            return True
        except (FileNotFoundError, ValueError):
            return False
    if step == "best" and os.path.isfile(
        os.path.join(checkpoint_dir, BEST_DISTRIBUTED_POINTER_FILENAME)
    ):
        try:
            resolved_step = load_best_distributed_pointer(checkpoint_dir)["step"]
            return _legacy_numeric_checkpoint_complete(checkpoint_dir, resolved_step)
        except (FileNotFoundError, ValueError):
            return False
    suffix = _checkpoint_suffix(step)
    if isinstance(step, int):
        return _legacy_numeric_checkpoint_complete(checkpoint_dir, step)
    return os.path.isfile(os.path.join(checkpoint_dir, f"model_{suffix}.pt")) and os.path.isfile(
        os.path.join(checkpoint_dir, f"meta_{suffix}.json")
    )


def find_largest_model(checkpoints_dir, step=None):
    """Select the deepest tag containing the checkpoint selector to be loaded."""
    selector = "latest numeric checkpoint" if step is None else f"checkpoint selector {step!r}"
    complete_model_tags = []
    for model_tag in os.listdir(checkpoints_dir):
        try:
            tag_dir = resolve_checkpoint_tag_directory(checkpoints_dir, model_tag)
        except (FileNotFoundError, ValueError):
            continue
        if step is None:
            try:
                find_last_step(tag_dir)
            except FileNotFoundError:
                continue
        elif not _has_complete_checkpoint(tag_dir, step):
            continue
        complete_model_tags.append(model_tag)
    if not complete_model_tags:
        raise FileNotFoundError(f"No complete {selector} found in {checkpoints_dir}")

    depth_candidates = []
    for model_tag in complete_model_tags:
        # Derived runs intentionally retain their architecture prefix (for
        # example ``d24-sft-continued``).  Treat those as depth-bearing tags
        # too; otherwise one old plain ``dN`` directory can silently shadow a
        # newer, deeper derived model.
        match = re.match(r"d(\d+)(?=$|[-_.])", model_tag)
        if match is not None:
            depth_candidates.append((int(match.group(1)), model_tag))
    if depth_candidates:
        max_depth = max(depth for depth, _model_tag in depth_candidates)
        deepest_tags = sorted(
            model_tag for depth, model_tag in depth_candidates if depth == max_depth
        )
        if len(deepest_tags) != 1:
            raise ValueError(
                f"Multiple complete depth-d{max_depth} checkpoint tags found in "
                f"{checkpoints_dir} for {selector}: {', '.join(deepest_tags)}; "
                "specify --model-tag"
            )
        return deepest_tags[0]
    return max(
        complete_model_tags,
        key=lambda model_tag: os.path.getmtime(os.path.join(checkpoints_dir, model_tag)),
    )


def find_best_step(checkpoint_dir):
    if os.path.isfile(os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME)):
        return _load_versioned_best_pointer(checkpoint_dir)["step"]
    meta_path = os.path.join(checkpoint_dir, "meta_best.json")
    _require_file(meta_path, "best checkpoint metadata")
    meta_data = _load_strict_json_object(
        meta_path,
        "best checkpoint metadata",
    )
    if "step" not in meta_data:
        raise KeyError(f"Best checkpoint metadata does not contain step: {meta_path}")
    return int(meta_data["step"])


def resolve_checkpoint_artifact_paths(checkpoint_dir, step):
    """Resolve a selector (including best) to immutable model/meta artifacts."""
    if step == "best" and os.path.isfile(
        os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME)
    ):
        resolved = _load_versioned_best_pointer(checkpoint_dir)
        return resolved["model_path"], resolved["meta_path"], resolved["step"]
    if step == "best" and os.path.isfile(
        os.path.join(checkpoint_dir, BEST_DISTRIBUTED_POINTER_FILENAME)
    ):
        step = load_best_distributed_pointer(checkpoint_dir)["step"]
    suffix = _checkpoint_suffix(step)
    model_path = os.path.join(checkpoint_dir, f"model_{suffix}.pt")
    meta_path = os.path.join(checkpoint_dir, f"meta_{suffix}.json")
    _require_file(model_path, "model checkpoint")
    _require_file(meta_path, "checkpoint metadata")
    return model_path, meta_path, step


# -----------------------------------------------------------------------------
# convenience functions that take into account nanochat's directory structure


def load_model_from_dir(
    checkpoints_dir,
    device,
    phase,
    model_tag=None,
    step=None,
    source=None,
    *,
    optimize_for_inference=False,
):
    if model_tag is None:
        # guess the model tag by defaulting to the largest model
        model_tag = find_largest_model(checkpoints_dir, step=step)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = resolve_checkpoint_tag_directory(checkpoints_dir, model_tag)
    if step is None:
        # guess the step by defaulting to the last step
        step = find_last_step(checkpoint_dir)
    elif (
        step == "best"
        and not os.path.isfile(os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME))
        and os.path.isfile(os.path.join(checkpoint_dir, BEST_DISTRIBUTED_POINTER_FILENAME))
    ):
        distributed_best = load_best_distributed_pointer(checkpoint_dir)
        step = distributed_best["step"]
        if not _legacy_numeric_checkpoint_complete(checkpoint_dir, step):
            raise FileNotFoundError(
                "The distributed best checkpoint has no standard model companion. "
                "Run scripts.checkpoint.checkpoint_materialize offline for "
                f"step {step} before eval, MID/SFT, quantization, export, or serving."
            )
        log0(f"Resolved distributed best pointer to materialized step {step}")
    if step is None:
        raise FileNotFoundError(f"no checkpoints found in {checkpoint_dir}")
    # build the model
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(
        checkpoint_dir,
        step,
        device,
        phase,
        optimize_for_inference=optimize_for_inference,
    )
    if source is not None:
        resolved_step = meta_data.get(RESOLVED_CHECKPOINT_STEP_KEY, step)
        meta_data[RESOLVED_CHECKPOINT_KEY] = make_checkpoint_reference(
            source,
            model_tag,
            resolved_step,
            meta_data.get(CHECKPOINT_SHA256_KEY),
        )
    return model, tokenizer, meta_data


def load_model(source, *args, **kwargs):
    model_dir = {
        "base": "base_checkpoints",
        "mid": "mid_checkpoints",
        "sft": "chatsft_checkpoints",
        "dpo": "chatdpo_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, source=source, **kwargs)


def load_optimizer_state(
    source,
    device,
    rank,
    model_tag=None,
    step=None,
    *,
    resolved_best_version=None,
    require_contract=False,
    expected_checkpoint_sha256=None,
):
    """Load just the optimizer shard for a given rank, without re-loading the model."""
    if expected_checkpoint_sha256 is not None and (
        not isinstance(expected_checkpoint_sha256, str)
        or not is_sha256_fingerprint(expected_checkpoint_sha256)
    ):
        raise ValueError("expected_checkpoint_sha256 must be a prefixed SHA-256 digest")
    model_dir = {
        "base": "base_checkpoints",
        "mid": "mid_checkpoints",
        "sft": "chatsft_checkpoints",
        "dpo": "chatdpo_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir, step=step)
    checkpoint_dir = resolve_checkpoint_tag_directory(checkpoints_dir, model_tag)
    if step is None:
        step = find_last_step(checkpoint_dir)
    suffix = _checkpoint_suffix(step)
    meta_path = None
    optimizer_path = None
    versioned_best = None
    if resolved_best_version is not None:
        if not isinstance(resolved_best_version, str) or not BEST_LEGACY_VERSION_RE.fullmatch(
            resolved_best_version
        ):
            raise ValueError("resolved_best_version is invalid")
        versioned_best = _load_versioned_best_pointer(checkpoint_dir)
        current_version = versioned_best["pointer"].get("version")
        if current_version != resolved_best_version:
            raise RuntimeError(
                "versioned best checkpoint pointer changed after model resolution: "
                f"model_version={resolved_best_version!r}, "
                f"current_version={current_version!r}"
            )
        if step != "best" and versioned_best["step"] != step:
            raise ValueError(
                "immutable best optimizer step differs from resolved model step: "
                f"model={step!r}, optimizer={versioned_best['step']!r}"
            )
    elif step == "best" and os.path.isfile(
        os.path.join(checkpoint_dir, BEST_LEGACY_POINTER_FILENAME)
    ):
        versioned_best = _load_versioned_best_pointer(checkpoint_dir)

    if versioned_best is not None:
        if (
            expected_checkpoint_sha256 is not None
            and versioned_best["model_sha256"] != expected_checkpoint_sha256
        ):
            raise RuntimeError(
                "optimizer checkpoint model digest differs from the model already loaded"
            )
        contract = versioned_best["optimizer_contract"]
        _distributed, runtime_world_size = _checkpoint_collective_context()
        if (
            not contract["required"]
            or rank >= contract["world_size"]
            or contract["world_size"] != runtime_world_size
        ):
            message = (
                "immutable best optimizer contract is incompatible with the runtime: "
                f"saved_world_size={contract['world_size']}, runtime_world_size={runtime_world_size}, "
                f"rank={rank}"
            )
            if require_contract:
                raise ValueError(message)
            log0("WARNING: " + message + "; using a fresh optimizer")
            return None
        artifact = versioned_best["optimizer_artifacts"].get(rank)
        if artifact is None:
            raise ValueError(f"best checkpoint has no unique optimizer shard for rank {rank}")
        optimizer_data = _load_authenticated_torch_artifact(
            artifact["path"],
            artifact["sha256"],
            map_location=device,
        )
        current_best = _load_versioned_best_pointer(checkpoint_dir)
        if current_best["pointer"] != versioned_best["pointer"]:
            raise RuntimeError(
                "versioned best checkpoint pointer changed while optimizer state was being loaded"
            )
        log0(f"Loaded authenticated optimizer state from {artifact['path']}")
        return optimizer_data

    artifact_contract = None
    if versioned_best is None:
        meta_path = os.path.join(checkpoint_dir, f"meta_{suffix}.json")
        if os.path.isfile(meta_path):
            optimizer_meta = _load_strict_json_object(
                meta_path,
                "optimizer checkpoint metadata",
            )
            contract = optimizer_meta.get("optimizer_shards")
            if contract is None:
                if require_contract:
                    raise ValueError(
                        f"optimizer checkpoint metadata lacks optimizer_shards contract: {meta_path}"
                    )
                log0(
                    "WARNING: legacy optimizer metadata has no shard contract; "
                    "warm-starting this rank only"
                )
            if contract is not None:
                contract = _validate_optimizer_shard_contract(
                    contract,
                    source=meta_path,
                )
                if not contract["required"]:
                    log0(f"Checkpoint declares no optimizer state: {meta_path}")
                    return None
                _distributed, runtime_world_size = _checkpoint_collective_context()
                if contract["world_size"] != runtime_world_size:
                    message = (
                        "optimizer checkpoint world_size differs from runtime: "
                        f"saved={contract['world_size']}, runtime={runtime_world_size}: {meta_path}"
                    )
                    if require_contract:
                        raise ValueError(message)
                    log0("WARNING: " + message + "; using a fresh optimizer")
                    return None
                if rank >= contract["world_size"]:
                    message = (
                        f"optimizer rank {rank} is outside checkpoint world_size "
                        f"{contract['world_size']}: {meta_path}"
                    )
                    if require_contract:
                        raise ValueError(message)
                    log0("WARNING: " + message + "; using a fresh optimizer")
                    return None
            raw_artifact_contract = optimizer_meta.get(CHECKPOINT_ARTIFACTS_KEY)
            if raw_artifact_contract is not None:
                artifact_contract = _validate_numeric_checkpoint_artifacts(
                    raw_artifact_contract,
                    suffix=suffix,
                    optimizer_contract=contract,
                    source=meta_path,
                )
                stored_checkpoint_digest = optimizer_meta.get(CHECKPOINT_SHA256_KEY)
                if stored_checkpoint_digest != artifact_contract["model"]["sha256"]:
                    raise ValueError(
                        f"numeric checkpoint model digest disagrees with metadata: {meta_path}"
                    )
                if (
                    expected_checkpoint_sha256 is not None
                    and stored_checkpoint_digest != expected_checkpoint_sha256
                ):
                    raise RuntimeError(
                        "optimizer checkpoint model digest differs from the model "
                        f"already loaded: {meta_path}"
                    )
        optimizer_path = os.path.join(
            checkpoint_dir,
            f"optim_{suffix}_rank{rank:d}.pt",
        )
    if optimizer_path is None:
        raise RuntimeError("optimizer checkpoint resolution produced no artifact path")
    if not os.path.exists(optimizer_path):
        log0(f"Optimizer checkpoint not found: {optimizer_path}")
        return None
    if artifact_contract is None:
        log0(f"Loading legacy unauthenticated optimizer state from {optimizer_path}")
        optimizer_data = safe_torch_load(optimizer_path, map_location=device)
    else:
        optimizer_artifacts = {record["rank"]: record for record in artifact_contract["optimizers"]}
        artifact = optimizer_artifacts.get(rank)
        if artifact is None:
            assert meta_path is not None
            raise ValueError(
                f"numeric checkpoint has no optimizer digest for rank {rank}: {meta_path}"
            )
        log0(f"Loading authenticated optimizer state from {optimizer_path}")
        optimizer_data = _load_authenticated_torch_artifact(
            optimizer_path,
            artifact["sha256"],
            map_location=device,
        )
    return optimizer_data


def restore_optimizer_state(optimizer, optimizer_data):
    """Restore optimizer state, falling back only for retired parameter groups."""
    try:
        optimizer.load_state_dict(optimizer_data)
    except ValueError as exc:
        if "different number of parameter groups" not in str(exc):
            raise
        log0(
            "Optimizer checkpoint uses a retired model parameter group; "
            "continuing with a fresh optimizer state"
        )
        return False
    return True


def capture_optimizer_group_options(optimizer):
    """Snapshot fresh non-parameter group options before a warm-start load."""
    return [
        copy.deepcopy({key: value for key, value in group.items() if key != "params"})
        for group in optimizer.param_groups
    ]


def restore_optimizer_group_options(optimizer, group_options):
    """Restore the runtime phase's group hyperparameters after loading moments."""
    if len(optimizer.param_groups) != len(group_options):
        raise ValueError("optimizer parameter-group count changed while restoring fresh options")
    for group, options in zip(optimizer.param_groups, group_options, strict=False):
        params = group["params"]
        group.clear()
        group["params"] = params
        group.update(copy.deepcopy(options))
