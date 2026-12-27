"""Collective checks for the effective training policy of every rank."""

from __future__ import annotations

import json

import torch.distributed as dist


_FIELDS = (
    "compute_dtype", "strict_fp32", "tf32_enabled", "attention_backend", "fp8_recipe",
)


class RuntimeSignatureError(RuntimeError):
    """Training ranks disagree about a policy that changes model execution."""


def _checked_signature(signature: dict) -> tuple[dict | None, str | None]:
    if not isinstance(signature, dict):
        return None, "signature must be a dict"
    missing = set(_FIELDS) - set(signature)
    fields = _FIELDS
    if "qsa_model_sha256" in signature:
        digest = signature["qsa_model_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            return None, "invalid qsa_model_sha256"
        fields += ("qsa_model_sha256",)
    if "conditional_embedding" in signature:
        if type(signature["conditional_embedding"]) is not bool:
            return None, "conditional_embedding must be a bool"
        fields += ("conditional_embedding",)
    execution = ("fa2_mode", "fa2_chunk_size", "full_sequence_backend")
    if "fa2_deterministic" in signature:
        if type(signature["fa2_deterministic"]) is not bool:
            return None, "fa2_deterministic must be a bool"
        execution += ("fa2_deterministic",)
    if set(execution).intersection(signature):
        fields += execution
        missing.update(set(execution) - set(signature))
    if "matrix_optimizer" in signature:
        if signature["matrix_optimizer"] not in ("muon", "adamw"):
            return None, "matrix_optimizer must be muon or adamw"
        fields += ("matrix_optimizer",)
    extra = set(signature) - set(fields)
    if missing or extra:
        return None, (f"signature fields differ from the required policy fields "
                      f"(missing={sorted(map(str, missing))}, extra={sorted(map(str, extra))})")
    normalized = {field: signature[field] for field in fields}
    for field in ("compute_dtype", "attention_backend"):
        value = normalized[field]
        if not isinstance(value, str) or not value:
            return None, f"{field} must be a nonempty string"
    if normalized["attention_backend"] == "auto":
        return None, "attention_backend must be the resolved backend, not auto"
    for field in ("strict_fp32", "tf32_enabled"):
        if type(normalized[field]) is not bool:
            return None, f"{field} must be a bool"
    recipe = normalized["fp8_recipe"]
    if recipe is not None and (not isinstance(recipe, str) or not recipe):
        return None, "fp8_recipe must be a nonempty string or None"
    try:
        json.dumps(normalized, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        return None, f"signature must be JSON serializable: {error}"
    return normalized, None


def validate_runtime_signature(signature: dict, *, world_size: int, label: str) -> dict:
    """Require all ranks to use the same *effective* precision and backend.

    Call after device binding, precision restoration and attention preflight,
    but before the first training gradient collective. Every rank participates
    even when one rank has a malformed local signature or world-size argument.
    The returned signature is a validated, JSON-serializable copy.
    """
    checked, error = _checked_signature(signature)
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size < 1:
        error = error or "world_size must be a positive integer"
    actual_world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if world_size != actual_world_size:
        error = error or (f"world_size={world_size!r} differs from the process group "
                          f"world size {actual_world_size}")
    name = label if isinstance(label, str) and label else "runtime"
    if not isinstance(label, str) or not label:
        error = error or "label must be a nonempty string"

    if actual_world_size == 1:
        if error is not None:
            raise RuntimeSignatureError(f"{name} runtime signature: {error}")
        return checked

    gathered = [None] * actual_world_size
    dist.all_gather_object(gathered, {"signature": checked, "error": error})
    failures = [f"rank {rank}: {item['error']}" for rank, item in enumerate(gathered)
                if item["error"] is not None]
    if failures:
        raise RuntimeSignatureError(f"{name} runtime signature invalid: {'; '.join(failures)}")
    differences = []
    if any(set(item["signature"]) != set(checked) for item in gathered):
        raise RuntimeSignatureError(f"{name} runtime signature fields differ across ranks")
    for field in checked:
        values = [item["signature"][field] for item in gathered]
        if any(value != values[0] for value in values[1:]):
            differences.append(f"{field}: " + ", ".join(
                f"rank {rank}={value!r}" for rank, value in enumerate(values)
            ))
    if differences:
        raise RuntimeSignatureError(
            f"{name} runtime signature differs across ranks: {'; '.join(differences)}"
        )
    return checked
