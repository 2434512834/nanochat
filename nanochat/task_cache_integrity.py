"""Integrity metadata for task Parquet caches (legacy manifests may omit it)."""

import hashlib
import re
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_issue(directory, name, metadata):
    """Return an integrity error for a manifest-backed shard, if any."""
    path = Path(directory) / name
    if not path.is_file() or path.stat().st_size == 0:
        return f"missing or empty {path}"
    if metadata is None:  # Version 1 manifests had no per-file integrity metadata.
        return None
    record = metadata.get(name) if isinstance(metadata, dict) else None
    if (not isinstance(record, dict) or type(record.get("size")) is not int
            or record["size"] <= 0 or not isinstance(record.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None):
        return f"invalid integrity metadata for {path}"
    if path.stat().st_size != record["size"] or file_sha256(path) != record["sha256"]:
        return f"size or SHA256 mismatch for {path}"
    return None
