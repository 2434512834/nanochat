"""Small shared artifact helpers retained for core training/eval scripts."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

from nanochat.runtime.checkpoint_identity import (
    RESOLVED_CHECKPOINT_KEY, RESOLVED_CHECKPOINT_PATH_KEY, TOKENIZER_FINGERPRINT_KEY,
    normalize_parent_checkpoint,
)
from nanochat.fingerprints import canonical_json_sha256, is_sha256_fingerprint
from nanochat.fingerprints import (
    require_unchanged_file_snapshot as require_unchanged_file_snapshot,
)
from nanochat.fingerprints import stable_file_snapshot as stable_file_snapshot
from nanochat.fingerprints import stable_file_snapshot_details, strict_json_loads
from nanochat.report_artifacts import atomic_write_bytes as atomic_write_bytes
from nanochat.report_artifacts import atomic_write_json as atomic_write_json
from nanochat.report_artifacts import atomic_write_text as atomic_write_text
from nanochat.report_artifacts import ensure_distinct_paths as ensure_distinct_paths
from nanochat.report_artifacts import validate_output_target as validate_output_target


def resolved_checkpoint_from_meta(meta: Mapping) -> dict:
    reference = normalize_parent_checkpoint(meta.get(RESOLVED_CHECKPOINT_KEY))
    if reference is None:
        raise ValueError("checkpoint metadata is missing its resolved checkpoint identity")
    return reference


def checkpoint_report_filename(prefix: str, resolved_checkpoint: Mapping) -> str:
    reference = resolved_checkpoint_from_meta({RESOLVED_CHECKPOINT_KEY: resolved_checkpoint})
    parts = (prefix, reference["source"], reference["model_tag"], str(reference["step"]))
    if any(re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None for part in parts):
        raise ValueError("checkpoint report filename contains an unsafe component")
    return "_".join(parts) + ".json"


def report_identity_fields(
    meta: Mapping,
    *,
    seed: int,
    suite_config: dict,
    inference_config: dict,
    eval_suite_fingerprint: str | None = None,
    eval_code_files=(),
) -> dict:
    fields = {
        RESOLVED_CHECKPOINT_KEY: resolved_checkpoint_from_meta(meta),
        "seed": seed,
        "suite_config": suite_config,
        "eval_suite_fingerprint": (
            eval_suite_fingerprint or canonical_json_sha256(suite_config)
        ),
        "inference_config": inference_config,
    }
    if eval_code_files:
        root = Path(__file__).resolve().parents[1]
        config = meta.get("model_config")
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL,
                text=True, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            revision = None
        files = [Path(path).resolve() for path in eval_code_files]
        fields.update(
            checkpoint_path=meta.get(RESOLVED_CHECKPOINT_PATH_KEY),
            model_config_fingerprint=canonical_json_sha256(config) if config is not None else None,
            tokenizer_fingerprint=meta.get(TOKENIZER_FINGERPRINT_KEY),
            eval_code_version=canonical_json_sha256({path.relative_to(root).as_posix(): file_sha256(path) for path in files}),
            git_commit=revision,
        )
    return fields


def load_report_with_attestation(path: str | Path) -> tuple[dict, dict]:
    path = Path(path)
    data, digest, _stat = stable_file_snapshot_details(path)
    report = strict_json_loads(data, source=path)
    if not isinstance(report, dict):
        raise ValueError(f"{path}: evaluation report must be an object")
    seed = report.get("seed")
    suite_fingerprint = report.get("eval_suite_fingerprint")
    inference_config = report.get("inference_config")
    if type(seed) is not int:
        raise ValueError(f"{path}: evaluation seed must be an integer")
    if not is_sha256_fingerprint(suite_fingerprint):
        raise ValueError(f"{path}: evaluation suite must have a SHA-256 fingerprint")
    if not isinstance(inference_config, dict):
        raise ValueError(f"{path}: evaluation inference config must be an object")
    return report, {
        RESOLVED_CHECKPOINT_KEY: resolved_checkpoint_from_meta(report),
        "seed": seed,
        "eval_suite_fingerprint": suite_fingerprint,
        "inference_config": inference_config,
        "report_file_sha256": "sha256:" + digest,
    }


def create_report_attestation(path: str | Path) -> dict:
    return load_report_with_attestation(path)[1]


def verify_report_attestation(path: str | Path, attestation: Mapping) -> None:
    if create_report_attestation(path) != attestation:
        raise ValueError(f"{path}: evaluation report attestation mismatch")


def file_sha256(path: str | Path) -> str:
    _data, digest, _stat = stable_file_snapshot_details(path)
    return "sha256:" + digest


def parse_jsonl_bytes(data: bytes, *, source: str | Path) -> list[tuple[int, object]]:
    if not isinstance(data, bytes):
        raise TypeError("JSONL snapshot must be bytes")
    rows = []
    line_number = 1
    start = 0
    while start < len(data):
        stop = data.find(b"\n", start)
        if stop < 0:
            stop = len(data)
        raw_line = data[start:stop]
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        if raw_line.strip():
            rows.append((line_number, strict_json_loads(raw_line, source=f"{source}:{line_number}")))
        start = stop + 1
        line_number += 1
    return rows


def load_json_object(path: str | Path, *, label: str = "JSON artifact") -> dict:
    path = Path(path)
    data, _digest, _stat = stable_file_snapshot_details(path)
    payload = strict_json_loads(data, source=path)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: {label} must be a JSON object")
    return payload
