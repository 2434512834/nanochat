"""Small shared artifact helpers retained for core training/eval scripts."""

from __future__ import annotations

from pathlib import Path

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
