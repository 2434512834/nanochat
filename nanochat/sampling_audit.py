"""Reproducible sampling identity records for serving and eval reports."""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence

import torch

from nanochat.fingerprints import canonical_json_sha256

SAMPLING_IDENTITY_SCHEMA = "nanochat.sampling_identity.v1"


def prompt_tokens_identity(tokens):
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise TypeError("tokens must be a sequence of integers")
    normalized = []
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError("tokens must contain non-negative integers")
        normalized.append(int(token))
    return {
        "count": len(normalized),
        "sha256": canonical_json_sha256(normalized),
    }


def build_sampling_identity(
    *,
    checkpoint_sha256,
    tokenizer_fingerprint,
    prompt_tokens,
    sampling,
    max_tokens,
    max_context_tokens,
    device_type,
    attention_backend=None,
    kv_cache=None,
    adapter=None,
    policy_version=None,
    request_id=None,
):
    if not isinstance(sampling, Mapping):
        raise TypeError("sampling must be a mapping")
    identity = {
        "schema": SAMPLING_IDENTITY_SCHEMA,
        "request_id": request_id,
        "checkpoint_sha256": checkpoint_sha256,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "prompt": prompt_tokens_identity(prompt_tokens),
        "sampling": dict(sampling),
        "max_tokens": int(max_tokens),
        "max_context_tokens": int(max_context_tokens),
        "device_type": str(device_type),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python": platform.python_version(),
        "attention_backend": attention_backend,
        "kv_cache": kv_cache,
        "adapter": adapter,
        "policy_version": policy_version,
    }
    identity["fingerprint"] = canonical_json_sha256(identity, ensure_ascii=False)
    return identity


__all__ = [
    "SAMPLING_IDENTITY_SCHEMA",
    "build_sampling_identity",
    "prompt_tokens_identity",
]
