"""Authenticated DPO reference-logprob cache helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from nanochat.eval_artifacts import load_json_object

SCHEMA = "nanochat.dpo_reference_logprobs.v1"


@dataclass(frozen=True)
class ReferenceLogprobCache:
    path: str
    manifest: dict
    rows: dict[int, dict]

    def get_many(self, indices, fingerprints, *, device):
        if len(indices) != len(fingerprints):
            raise ValueError("indices and fingerprints must have the same length")
        chosen = []
        rejected = []
        for index, fingerprint in zip(indices, fingerprints, strict=False):
            row = self.rows.get(int(index))
            if row is None:
                raise KeyError(f"reference cache {self.path} has no row for index {index}")
            if row.get("fingerprint") != fingerprint:
                raise ValueError(
                    f"reference cache {self.path} row {index} fingerprint mismatch: "
                    f"{row.get('fingerprint')!r} != {fingerprint!r}"
                )
            chosen.append(float(row["chosen_logp"]))
            rejected.append(float(row["rejected_logp"]))
        return (
            torch.tensor(chosen, dtype=torch.float32, device=device),
            torch.tensor(rejected, dtype=torch.float32, device=device),
        )


def _require_int(value, label, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _require_bool(value, label):
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _require_float(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    return float(value)


def build_cache_payload(
    *,
    reference_checkpoint: Mapping,
    tokenizer_fingerprint: str,
    preference_data_identity: Mapping,
    preference_format: str,
    max_seq_len: int,
    allow_response_truncation: bool,
    length_normalize: bool,
    loss_impl: str,
    loss_chunk_size: int,
    rows: list[Mapping],
) -> dict:
    return {
        "schema": SCHEMA,
        "reference_checkpoint": dict(reference_checkpoint),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "preference_data_identity": dict(preference_data_identity),
        "preference_format": preference_format,
        "max_seq_len": int(max_seq_len),
        "allow_response_truncation": bool(allow_response_truncation),
        "length_normalize": bool(length_normalize),
        "loss_impl": loss_impl,
        "loss_chunk_size": int(loss_chunk_size),
        "num_examples": len(rows),
        "rows": [dict(row) for row in rows],
    }


def load_reference_logprob_cache(
    path: str | Path,
    *,
    reference_checkpoint: Mapping,
    tokenizer_fingerprint: str,
    preference_data_identity: Mapping,
    preference_format: str,
    max_seq_len: int,
    allow_response_truncation: bool,
    length_normalize: bool,
    expected_num_examples: int,
) -> ReferenceLogprobCache:
    payload = load_json_object(path, label="DPO reference logprob cache")
    if payload.get("schema") != SCHEMA:
        raise ValueError(
            f"{path}: unsupported DPO reference cache schema {payload.get('schema')!r}"
        )
    expected = {
        "reference_checkpoint": dict(reference_checkpoint),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "preference_data_identity": dict(preference_data_identity),
        "preference_format": preference_format,
        "max_seq_len": int(max_seq_len),
        "allow_response_truncation": bool(allow_response_truncation),
        "length_normalize": bool(length_normalize),
        "num_examples": int(expected_num_examples),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"{path}: DPO reference cache {key} mismatch: "
                f"cache={payload.get(key)!r} runtime={value!r}"
            )
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_num_examples:
        raise ValueError(f"{path}: DPO reference cache rows must match num_examples")
    by_index = {}
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: cache row {position} must be an object")
        index = _require_int(row.get("index"), f"{path}: cache row index")
        if index in by_index:
            raise ValueError(f"{path}: duplicate cache row index {index}")
        fingerprint = row.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.startswith("sha256:"):
            raise ValueError(f"{path}: cache row {index} has invalid fingerprint")
        _require_float(row.get("chosen_logp"), f"{path}: row {index}.chosen_logp")
        _require_float(row.get("rejected_logp"), f"{path}: row {index}.rejected_logp")
        _require_int(
            row.get("chosen_token_count"), f"{path}: row {index}.chosen_token_count", minimum=1
        )
        _require_int(
            row.get("rejected_token_count"), f"{path}: row {index}.rejected_token_count", minimum=1
        )
        _require_int(
            row.get("truncated_response_count"), f"{path}: row {index}.truncated_response_count"
        )
        by_index[index] = row
    if set(by_index) != set(range(expected_num_examples)):
        raise ValueError(f"{path}: DPO reference cache indices must be exactly [0, num_examples)")
    _require_bool(payload.get("allow_response_truncation"), f"{path}: allow_response_truncation")
    _require_bool(payload.get("length_normalize"), f"{path}: length_normalize")
    return ReferenceLogprobCache(
        path=str(Path(path).expanduser().resolve(strict=False)),
        manifest={key: value for key, value in payload.items() if key != "rows"},
        rows=by_index,
    )
