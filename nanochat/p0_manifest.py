"""Immutable manifests for the P0 evaluation suite.

An evaluation score is only comparable when the exact input files are known.
This module freezes file hashes, validates them before a run, and provides one
content-only fingerprint for the run contract. Paths deliberately do not enter
that fingerprint, so the same frozen suite can be copied to another machine.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path

from nanochat.fingerprints import (
    canonical_json_sha256,
    require_unchanged_file_snapshot,
    stable_file_snapshot,
    strict_json_loads,
)

P0_MANIFEST_SCHEMA = "nanochat.p0_eval_manifest.v1"
P0_EVAL_SUITES = (
    "base_validation",
    "core",
    "chatcore",
    "ceval",
    "ceval_hard",
    "cmmlu",
    "code_execution",
    "instruction_following",
    "long_context_retrieval",
    "safety",
    "sycophancy",
    "over_refusal",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def count_records(path: str | Path) -> int | None:
    """Return line count for JSONL, otherwise leave record count unspecified."""
    path = Path(path)
    if path.suffix.lower() != ".jsonl":
        return None
    with open(path, "rb") as handle:
        return sum(1 for line in handle if line.strip())


def _suite_fingerprint(suites: Mapping[str, Mapping[str, object]]) -> str:
    portable = {}
    for name in sorted(suites):
        files = suites[name].get("files", [])
        if not isinstance(files, list) or not all(isinstance(entry, Mapping) for entry in files):
            raise ValueError(f"P0 manifest suite {name!r} files must be an object list")
        portable[name] = [
            {
                "sha256": entry["sha256"],
                "bytes": entry["bytes"],
                "records": entry.get("records"),
            }
            for entry in files
        ]
    return canonical_json_sha256(portable)


def build_manifest(suite_files: Mapping[str, Iterable[str | Path]]) -> dict:
    """Build a portable manifest from ``suite -> one or more local files``."""
    suites = {}
    for name, paths in sorted(suite_files.items()):
        if name not in P0_EVAL_SUITES:
            raise ValueError(f"unknown P0 suite: {name}")
        entries = []
        for raw_path in paths:
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(path)
            entry = {
                "path": str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            records = count_records(path)
            if records is not None:
                entry["records"] = records
            entries.append(entry)
        if not entries:
            raise ValueError(f"P0 suite {name} has no files")
        suites[name] = {"files": entries}
    manifest = {"schema": P0_MANIFEST_SCHEMA, "suites": suites}
    manifest["eval_suite_fingerprint"] = _suite_fingerprint(suites)
    return manifest


def load_manifest(path: str | Path) -> tuple[dict, Path]:
    path = Path(path)
    manifest_bytes, identity = stable_file_snapshot(path)
    payload = strict_json_loads(manifest_bytes, source=path)
    if not isinstance(payload, dict) or payload.get("schema") != P0_MANIFEST_SCHEMA:
        raise ValueError(f"{path}: expected schema {P0_MANIFEST_SCHEMA}")
    if not isinstance(payload.get("suites"), dict):
        raise ValueError(f"{path}: suites must be an object")
    require_unchanged_file_snapshot(path, identity)
    return payload, path.parent


def _resolve_manifest_path(raw_path: str, root: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else root / path


def verify_manifest(path: str | Path, *, require_p0_coverage: bool = False) -> dict:
    """Validate recorded hashes and return a compact, JSON-safe summary.

    Raises ``ValueError`` instead of returning a partial success. This keeps
    callers fail-closed before an expensive training or evaluation run.
    """
    manifest, root = load_manifest(path)
    suites = manifest["suites"]
    unknown = sorted(set(suites) - set(P0_EVAL_SUITES))
    if unknown:
        raise ValueError(f"manifest has unknown suites: {', '.join(unknown)}")
    if require_p0_coverage:
        missing = [name for name in P0_EVAL_SUITES if name not in suites]
        if missing:
            raise ValueError("manifest misses required P0 suites: " + ", ".join(missing))

    verified_files = 0
    for suite_name, suite in suites.items():
        if (
            not isinstance(suite, dict)
            or not isinstance(suite.get("files"), list)
            or not suite["files"]
        ):
            raise ValueError(f"manifest suite {suite_name} must have non-empty files")
        for entry in suite["files"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise ValueError(f"manifest suite {suite_name} has invalid file entry")
            actual_path = _resolve_manifest_path(entry["path"], root)
            if not actual_path.is_file():
                raise FileNotFoundError(f"manifest file not found: {actual_path}")
            if actual_path.stat().st_size <= 0:
                raise ValueError(f"manifest evaluation file is empty: {actual_path}")
            if sha256_file(actual_path) != entry.get("sha256"):
                raise ValueError(f"manifest hash mismatch: {actual_path}")
            if actual_path.stat().st_size != entry.get("bytes"):
                raise ValueError(f"manifest byte size mismatch: {actual_path}")
            expected_records = entry.get("records")
            if expected_records is not None and count_records(actual_path) != expected_records:
                raise ValueError(f"manifest record count mismatch: {actual_path}")
            if expected_records == 0:
                raise ValueError(f"manifest JSONL evaluation file has no records: {actual_path}")
            verified_files += 1

    expected_fingerprint = _suite_fingerprint(suites)
    if manifest.get("eval_suite_fingerprint") != expected_fingerprint:
        raise ValueError("manifest eval_suite_fingerprint does not match its suite entries")
    return {
        "schema": P0_MANIFEST_SCHEMA,
        "path": str(Path(path)),
        "eval_suite_fingerprint": expected_fingerprint,
        "suite_count": len(suites),
        "verified_file_count": verified_files,
        "p0_coverage": all(name in suites for name in P0_EVAL_SUITES),
    }
