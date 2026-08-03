"""Canonical, fail-closed contracts for deterministic state/cursor resume.

The contract authenticates training configuration and persisted state. It does
not claim bitwise-identical CUDA results across different software, driver, or
hardware environments.
"""

import math

from nanochat.fingerprints import canonical_json_sha256

TRAINING_CONTRACT_SCHEMA = "nanochat.training_contract.v1"


def _normalize(value, path="contract"):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain non-finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize(item, f"{path}[]") for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{path} keys must be strings")
        normalized = {}
        for key in sorted(value):
            normalized[key] = _normalize(value[key], f"{path}.{key}")
        return normalized
    raise TypeError(f"{path} contains unsupported {type(value).__name__}")


def build_training_contract(phase, configuration, *, runtime=None, mutable_fields=()):
    """Freeze every training-affecting setting except an explicit operational allowlist."""
    if not isinstance(phase, str) or not phase:
        raise ValueError("training contract phase must be a non-empty string")
    if not isinstance(configuration, dict):
        raise TypeError("training contract configuration must be a mapping")
    mutable = set(mutable_fields)
    unknown = mutable.difference(configuration)
    if unknown:
        raise ValueError(f"unknown mutable training-contract fields: {sorted(unknown)}")
    payload = {
        "schema": TRAINING_CONTRACT_SCHEMA,
        "phase": phase,
        "configuration": _normalize(
            {key: value for key, value in configuration.items() if key not in mutable},
            "configuration",
        ),
        "runtime": _normalize({} if runtime is None else runtime, "runtime"),
        "mutable_fields": sorted(mutable),
    }
    return {
        **payload,
        "fingerprint": canonical_json_sha256(payload, ensure_ascii=False),
    }


def _changed_keys(saved, current, prefix=""):
    if isinstance(saved, dict) and isinstance(current, dict):
        changes = []
        for key in sorted(set(saved) | set(current)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in saved or key not in current:
                changes.append(path)
            else:
                changes.extend(_changed_keys(saved[key], current[key], path))
        return changes
    return [] if saved == current else [prefix or "contract"]


def validate_training_contract_integrity(contract):
    """Authenticate one standalone contract before it is persisted or trusted."""
    if not isinstance(contract, dict):
        raise ValueError("training_contract must be a versioned object")
    payload = {key: value for key, value in contract.items() if key != "fingerprint"}
    if payload.get("schema") != TRAINING_CONTRACT_SCHEMA:
        raise ValueError("training_contract has an unsupported schema")
    if not isinstance(payload.get("phase"), str) or not payload["phase"]:
        raise ValueError("training_contract phase must be non-empty text")
    if not isinstance(payload.get("configuration"), dict):
        raise ValueError("training_contract configuration must be an object")
    if not isinstance(payload.get("runtime"), dict):
        raise ValueError("training_contract runtime must be an object")
    mutable_fields = payload.get("mutable_fields")
    if (
        not isinstance(mutable_fields, list)
        or not all(isinstance(field, str) for field in mutable_fields)
        or mutable_fields != sorted(set(mutable_fields))
    ):
        raise ValueError("training_contract mutable_fields must be sorted unique text")
    if contract.get("fingerprint") != canonical_json_sha256(payload, ensure_ascii=False):
        raise ValueError("training_contract fingerprint is invalid")
    return contract


def _without_paths(payload, ignored_paths):
    normalized = _normalize(payload)
    for path in ignored_paths:
        if not isinstance(path, str) or not path or path.startswith(".") or path.endswith("."):
            raise ValueError("ignored training-contract paths must be non-empty dotted strings")
        parts = path.split(".")
        if any(not part for part in parts):
            raise ValueError("ignored training-contract paths must not contain empty components")
        cursor = normalized
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                cursor = None
                break
            cursor = cursor[part]
        if isinstance(cursor, dict):
            cursor.pop(parts[-1], None)
    return normalized


def validate_training_contract(saved, current, *, ignored_paths=()):
    """Reject changed resume contracts except authenticated operational paths."""
    if not isinstance(saved, dict):
        raise ValueError("resume checkpoint has no versioned training_contract")
    if isinstance(ignored_paths, str):
        raise TypeError("ignored_paths must be an iterable of dotted paths, not a string")
    ignored_paths = tuple(ignored_paths)
    if not all(isinstance(path, str) for path in ignored_paths):
        raise TypeError("ignored training-contract paths must be strings")
    if len(set(ignored_paths)) != len(ignored_paths):
        raise ValueError("ignored training-contract paths must be unique")
    validate_training_contract_integrity(saved)
    validate_training_contract_integrity(current)
    saved_payload = _without_paths(
        {key: value for key, value in saved.items() if key != "fingerprint"},
        ignored_paths,
    )
    current_payload = _without_paths(
        {key: value for key, value in current.items() if key != "fingerprint"},
        ignored_paths,
    )
    if saved_payload != current_payload:
        changed = _changed_keys(saved_payload, current_payload)
        preview = ", ".join(changed[:12])
        suffix = " ..." if len(changed) > 12 else ""
        raise ValueError(
            f"state/cursor resume training contract differs from the checkpoint: {preview}{suffix}"
        )
