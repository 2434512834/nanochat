"""Dependency-light canonical JSON hashing helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
SHA256_FINGERPRINT_RE = re.compile(r"sha256:[0-9a-f]{64}")
TOKEN_BYTES_FILE = "token_bytes.i32le"
TRAINING_DATA_STREAM_SCHEMA = "nanochat.training_data_stream.v1"
MAX_INT32_TOKEN_ID = (1 << 31) - 1
MAX_INT32_VOCAB_SIZE = MAX_INT32_TOKEN_ID + 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHARD_RE = re.compile(r"^shard_(\d{5})\.parquet$")
_VAL_SHARD = "shard_06542.parquet"
WORD_VOCAB_FILES = ("character_vocab.json", "word_vocab.json")
TOKENIZER_SIDECAR_IDENTITY_SCHEMA = "nanochat.tokenizer_sidecar_identity.v1"
TOKENIZER_GENERATION_SCHEMA = "nanochat.tokenizer_generation.v1"
TOKENIZER_CURRENT_POINTER = ".tokenizer-current.json"
TOKENIZER_GENERATIONS_DIRECTORY = ".tokenizer-versions"
_SEMANTIC_TOKENIZER_META_FIELDS = (
    "schema",
    "tokenizer_type",
    "vocab_source",
    "official_vocab_imported",
    "training_backend",
    "runtime_backend",
    "merge_ranks_frozen",
    "runtime_frequency_updates",
    "vocab_size",
    "split_pattern",
    "pretokenizer",
    "pretokenizer_contract",
    "added_tokens",
    "special_tokens",
    "ordinary_added_tokens",
    "add_bos_token",
    "bos_token",
    "model_bos_token",
    "eos_token",
    "pad_token",
    "chat_template",
    "roundtrip_contract",
    "token_bytes_file",
    "token_bytes_format",
)


def is_sha256_fingerprint(value: object) -> bool:
    """Return whether value is a lowercase, prefixed SHA-256 digest."""
    return isinstance(value, str) and SHA256_FINGERPRINT_RE.fullmatch(value) is not None


def require_sha256_fingerprint(value: object, name: str) -> str:
    """Return a validated prefixed SHA-256 digest."""
    if not is_sha256_fingerprint(value):
        raise ValueError(f"{name} must be a lowercase, prefixed SHA-256 digest")
    assert isinstance(value, str)
    return value


def canonical_json_bytes(payload: object, *, ensure_ascii: bool = True) -> bytes:
    """Serialize JSON with the stable representation used by content fingerprints."""
    return json.dumps(
        payload,
        ensure_ascii=ensure_ascii,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(payload: object, *, ensure_ascii: bool = True) -> str:
    """Return a prefixed SHA-256 digest of canonical JSON bytes."""
    digest = hashlib.sha256(canonical_json_bytes(payload, ensure_ascii=ensure_ascii)).hexdigest()
    return "sha256:" + digest


def _reject_duplicate_keys(pairs):
    payload = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"JSON object contains duplicate key {key!r}")
        payload[key] = value
    return payload


def _reject_nonfinite(value):
    raise ValueError(f"JSON contains non-finite number {value!r}")


def _parse_finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"JSON contains non-finite number {value!r}")
    return parsed


def strict_json_loads(value: str | bytes, *, source: object = "JSON") -> object:
    """Parse UTF-8 JSON while rejecting duplicate keys and non-finite numbers."""
    try:
        text = value.decode("utf-8") if isinstance(value, bytes) else value
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
            parse_float=_parse_finite_float,
        )
        pending = [parsed]
        while pending:
            item = pending.pop()
            if isinstance(item, str) and _SURROGATE_RE.search(item):
                raise ValueError("string contains an isolated Unicode surrogate")
            if isinstance(item, dict):
                pending.extend(item)
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        return parsed
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc


def canonical_report_fingerprint(payload: dict[str, Any]) -> str:
    """Return a self-excluding canonical SHA-256 for a JSON report object."""
    if not isinstance(payload, dict):
        raise ValueError("report payload must be an object")
    canonical_payload = dict(payload)
    canonical_payload.pop("report_fingerprint", None)
    return canonical_json_sha256(canonical_payload, ensure_ascii=False)


def validate_report_fingerprint(payload: dict[str, Any]) -> str:
    """Validate and return a canonical report fingerprint."""
    if not isinstance(payload, dict):
        raise ValueError("report payload must be an object")
    expected = payload.get("report_fingerprint")
    if not is_sha256_fingerprint(expected):
        raise ValueError("report_fingerprint must be a sha256: fingerprint")
    actual = canonical_report_fingerprint(payload)
    if actual != expected:
        raise ValueError(f"report_fingerprint mismatch: expected={expected}, actual={actual}")
    return actual


def _semantic_tokenizer_fingerprint(
    mergeable_ranks: object,
    special_tokens: object,
    metadata: object,
    *,
    source: str | Path,
) -> str:
    """Hash already-authenticated sidecar values without rereading their files."""
    if not isinstance(mergeable_ranks, list):
        raise ValueError(f"{source}/mergeable_ranks.json must contain a list")
    if not isinstance(special_tokens, dict):
        raise ValueError(f"{source}/special_tokens.json must contain an object")
    if not isinstance(metadata, dict):
        raise ValueError(f"{source}/tokenizer_meta.json must contain an object")
    semantic_metadata = {
        key: metadata[key] for key in _SEMANTIC_TOKENIZER_META_FIELDS if key in metadata
    }
    payload = {
        "schema": "nanochat.semantic_tokenizer_identity.v3",
        "mergeable_ranks": mergeable_ranks,
        "special_tokens": special_tokens,
        "metadata": semantic_metadata,
    }
    return hashlib.sha256(canonical_json_bytes(payload, ensure_ascii=False)).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_stat_identity(stat_result: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    )


def _read_stable_file(path, *, collect):
    path = Path(path).expanduser()
    if path.is_symlink():
        raise FileNotFoundError(f"required regular non-symlink file not found: {path}")
    try:
        path_before = os.stat(path, follow_symlinks=False)
        with open(path, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise FileNotFoundError(f"required regular file not found: {path}")
            digest = hashlib.sha256()
            if collect:
                data = handle.read()
                size = len(data)
                digest.update(data)
            else:
                data = None
                size = 0
                while chunk := handle.read(1024 * 1024):
                    size += len(chunk)
                    digest.update(chunk)
            after = os.fstat(handle.fileno())
    except FileNotFoundError:
        raise FileNotFoundError(f"required regular file not found: {path}") from None
    try:
        path_after = os.stat(path, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{path}: file changed while it was being authenticated") from exc
    if (
        not stat.S_ISREG(path_after.st_mode)
        or file_stat_identity(path_before) != file_stat_identity(path_after)
        or file_stat_identity(before) != file_stat_identity(after)
        # Windows fstat and stat can report different ctime values for the
        # same file. Both same-API comparisons above still check ctime.
        or (file_stat_identity(after)[:4] != file_stat_identity(path_after)[:4])
        or (os.name != "nt" and after.st_ctime_ns != path_after.st_ctime_ns)
        or size != after.st_size
    ):
        raise RuntimeError(f"{path}: file changed while it was being authenticated")
    return data, digest.hexdigest(), after


def stable_file_snapshot_details(
    path: str | Path,
) -> tuple[bytes, str, os.stat_result]:
    """Read one regular file through a stable descriptor and authenticate its bytes."""
    return _read_stable_file(path, collect=True)


def stable_file_snapshot(
    path: str | Path,
) -> tuple[bytes, dict[str, object]]:
    """Return one stable byte snapshot and its reusable content identity."""
    expanded = Path(path).expanduser()
    data, digest, _stat_result = stable_file_snapshot_details(expanded)
    return data, {
        "path": str(expanded.resolve(strict=False)),
        "bytes": len(data),
        "sha256": "sha256:" + digest,
    }


def file_snapshot_identity(path: str | Path) -> dict[str, object]:
    """Authenticate a regular file without retaining its bytes in memory."""
    expanded = Path(path).expanduser()
    _, digest, stat_result = _read_stable_file(expanded, collect=False)
    return {
        "path": str(expanded.resolve(strict=False)),
        "bytes": stat_result.st_size,
        "sha256": "sha256:" + digest,
    }


def require_unchanged_file_snapshot(
    path: str | Path,
    expected_identity: Mapping[str, object],
) -> None:
    """Reject a file whose final authenticated bytes differ from an earlier read."""
    current_identity = file_snapshot_identity(path)
    expected = {
        "path": expected_identity.get("path"),
        "bytes": expected_identity.get("bytes"),
        "sha256": expected_identity.get("sha256"),
    }
    if current_identity != expected:
        raise RuntimeError(f"{path}: input changed after it was authenticated")


def _stable_file_snapshot(path: Path) -> tuple[int, int, int, int, int, str]:
    """Compatibility record used by content-file fingerprint construction."""
    _, digest, stat_result = _read_stable_file(path, collect=False)
    return (*file_stat_identity(stat_result), digest)


def resolve_tokenizer_generation(tokenizer_dir: str | Path) -> Path:
    """Pin the active generation, or use the original flat artifact directory."""
    root = Path(os.path.realpath(os.fspath(tokenizer_dir)))
    pointer = root / TOKENIZER_CURRENT_POINTER
    try:
        # The writer replaces this file atomically. An open handle can read its
        # generation even if another writer publishes before this read ends.
        data = pointer.read_bytes()
    except FileNotFoundError:
        return root
    record = strict_json_loads(data, source=pointer)
    if not isinstance(record, dict) or record.keys() != {"schema", "generation"}:
        raise ValueError(f"Invalid tokenizer generation pointer: {pointer}")
    generation = record["generation"]
    if (record["schema"] != TOKENIZER_GENERATION_SCHEMA or not isinstance(generation, str)
            or not re.fullmatch(r"[0-9a-f]{32}", generation)):
        raise ValueError(f"Invalid tokenizer generation pointer: {pointer}")
    versions = root / TOKENIZER_GENERATIONS_DIRECTORY
    selected = versions / generation
    if versions.is_symlink() or selected.is_symlink() or not selected.is_dir():
        raise ValueError(f"Tokenizer generation directory is unavailable: {selected}")
    return selected


def snapshot_tokenizer_sidecars(
    tokenizer_dir: str | Path,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Strictly parse one stable JSON sidecar set and derive its semantic identity."""
    root = resolve_tokenizer_generation(tokenizer_dir)
    values: dict[str, Any] = {}
    identities: dict[str, dict[str, object]] = {}
    def read_sidecar(filename):
        path = root / filename
        data, identity = stable_file_snapshot(path)
        values[filename] = strict_json_loads(data, source=path)
        identities[filename] = identity

    read_sidecar("tokenizer_meta.json")
    read_sidecar("special_tokens.json")
    metadata = values["tokenizer_meta.json"]
    if not isinstance(metadata, dict):
        raise ValueError(f"{root}/tokenizer_meta.json must contain an object")
    if metadata.get("tokenizer_type") == "word":
        for filename in WORD_VOCAB_FILES:
            read_sidecar(filename)
        vocabulary = [{"file": name, "entries": values[name]} for name in WORD_VOCAB_FILES]
    else:
        read_sidecar("mergeable_ranks.json")
        vocabulary = values["mergeable_ranks.json"]

    semantic_digest = _semantic_tokenizer_fingerprint(
        vocabulary, values["special_tokens.json"], metadata, source=root
    )
    for filename, identity in identities.items():
        require_unchanged_file_snapshot(root / filename, identity)
    sidecar_identity = {
        "schema": TOKENIZER_SIDECAR_IDENTITY_SCHEMA,
        "root": str(root),
        "semantic_fingerprint": "sha256:" + semantic_digest,
        "files": identities,
    }
    return values, semantic_digest, sidecar_identity


def tokenizer_fingerprint(tokenizer_dir: str | Path) -> str:
    """Return the semantic identity derived from one authenticated sidecar set."""
    _values, semantic_digest, _sidecar_identity = snapshot_tokenizer_sidecars(tokenizer_dir)
    return semantic_digest


def tokenizer_artifact_fingerprint(tokenizer_dir: str | Path) -> str:
    """Hash the JSON sidecars and token-byte table used at runtime."""
    digest = hashlib.sha256()
    identities: dict[str, dict[str, object]] = {}
    payloads: dict[str, bytes] = {}
    values, _semantic_digest, snapshot = snapshot_tokenizer_sidecars(tokenizer_dir)
    root = Path(snapshot["root"])
    vocabulary_files = WORD_VOCAB_FILES if "mergeable_ranks.json" not in values else ("mergeable_ranks.json",)
    for filename in (*vocabulary_files, "special_tokens.json", "tokenizer_meta.json"):
        path = root / filename
        data, identity = stable_file_snapshot(path)
        if identity != snapshot["files"][filename]:
            raise RuntimeError(f"{path}: tokenizer sidecar changed during hashing")
        identities[filename] = identity
        payloads[filename] = data

    token_bytes_path = root / TOKEN_BYTES_FILE
    token_bytes_payload, token_bytes_identity = stable_file_snapshot(token_bytes_path)
    payloads[TOKEN_BYTES_FILE] = token_bytes_payload
    identities[TOKEN_BYTES_FILE] = token_bytes_identity

    for filename, data in payloads.items():
        digest.update(filename.encode("utf-8"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    for filename, identity in identities.items():
        require_unchanged_file_snapshot(root / filename, identity)
    return digest.hexdigest()


def _resolve_fingerprint_root(paths: list[Path], root: str | Path | None) -> Path:
    if root is not None:
        return Path(root).resolve()
    if not paths:
        return Path(".").resolve()
    return Path(os.path.commonpath([str(path.resolve().parent) for path in paths]))


def content_file_entries(
    paths: Iterable[str | Path],
    *,
    root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return canonical path/split-aware content records for parquet shards."""
    resolved_paths = [Path(path).resolve() for path in paths]
    resolved_root = _resolve_fingerprint_root(resolved_paths, root)
    entries = []
    for path in resolved_paths:
        try:
            relative_path = path.relative_to(resolved_root).as_posix()
        except ValueError as exc:
            raise ValueError(f"fingerprinted file {path} is outside root {resolved_root}") from exc
        match = _SHARD_RE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"invalid parquet shard filename for fingerprint: {path.name!r}")
        snapshot = _stable_file_snapshot(path)
        entries.append(
            {
                "relative_path": relative_path,
                "split": "val" if path.name == _VAL_SHARD else "train",
                "bytes": snapshot[2],
                "sha256": snapshot[-1],
            }
        )
    entries.sort(key=lambda item: item["relative_path"])
    if len({entry["relative_path"] for entry in entries}) != len(entries):
        raise ValueError("duplicate relative paths in content fingerprint")
    return entries


def content_file_set_fingerprint(
    paths: Iterable[str | Path],
    *,
    root: str | Path | None = None,
) -> str:
    """Portable SHA-256 bound to shard path, split, bytes, and content."""
    entries = content_file_entries(paths, root=root)
    return content_file_set_fingerprint_from_entries(entries)


def content_file_set_fingerprint_from_entries(entries: Iterable[dict[str, Any]]) -> str:
    """Fingerprint already-hashed files after strict canonical validation."""
    normalized_entries = []
    required_keys = {"relative_path", "split", "bytes", "sha256"}
    for index, raw_entry in enumerate(entries):
        if not isinstance(raw_entry, dict) or set(raw_entry) != required_keys:
            raise ValueError(
                f"content fingerprint entry {index} must contain exactly {sorted(required_keys)}"
            )
        relative_path = raw_entry["relative_path"]
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(f"content fingerprint entry {index} has invalid relative_path")
        parsed_path = PurePosixPath(relative_path)
        if parsed_path.is_absolute() or ".." in parsed_path.parts or "." in parsed_path.parts:
            raise ValueError(
                f"content fingerprint path must be canonical and relative: {relative_path!r}"
            )
        if parsed_path.as_posix() != relative_path or _SHARD_RE.fullmatch(parsed_path.name) is None:
            raise ValueError(
                f"content fingerprint path is not a canonical shard path: {relative_path!r}"
            )
        expected_split = "val" if parsed_path.name == _VAL_SHARD else "train"
        if raw_entry["split"] != expected_split:
            raise ValueError(
                f"content fingerprint split mismatch for {relative_path}: "
                f"expected {expected_split!r}, got {raw_entry['split']!r}"
            )
        byte_count = raw_entry["bytes"]
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
            raise ValueError(f"content fingerprint entry {relative_path} has invalid bytes")
        digest = raw_entry["sha256"]
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise ValueError(f"content fingerprint entry {relative_path} has invalid sha256")
        normalized_entries.append(dict(raw_entry))
    normalized_entries.sort(key=lambda item: item["relative_path"])
    relative_paths = [entry["relative_path"] for entry in normalized_entries]
    if len(set(relative_paths)) != len(relative_paths):
        raise ValueError("duplicate relative paths in content fingerprint entries")
    payload = {
        "schema": "nanochat.parquet_file_set.v2",
        "files": normalized_entries,
    }
    return "sha256:" + hashlib.sha256(canonical_json_bytes(payload, ensure_ascii=False)).hexdigest()


def benchmark_file_set_fingerprint_from_entries(
    entries: Iterable[dict[str, Any]],
) -> str:
    """Fingerprint strict path/content records for benchmark source files."""
    required_keys = {"relative_path", "bytes", "sha256"}
    normalized_entries = []
    for index, raw_entry in enumerate(entries):
        if not isinstance(raw_entry, dict) or set(raw_entry) != required_keys:
            raise ValueError(
                f"benchmark fingerprint entry {index} must contain exactly {sorted(required_keys)}"
            )
        relative_path = raw_entry["relative_path"]
        parsed_path = PurePosixPath(relative_path) if isinstance(relative_path, str) else None
        if (
            parsed_path is None
            or not relative_path
            or parsed_path.is_absolute()
            or ".." in parsed_path.parts
            or "." in parsed_path.parts
            or parsed_path.as_posix() != relative_path
        ):
            raise ValueError(f"invalid benchmark relative_path: {relative_path!r}")
        byte_count = raw_entry["bytes"]
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
            raise ValueError(f"invalid benchmark byte count for {relative_path}")
        digest = raw_entry["sha256"]
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise ValueError(f"invalid benchmark sha256 for {relative_path}")
        normalized_entries.append(dict(raw_entry))
    normalized_entries.sort(key=lambda item: item["relative_path"])
    if len({entry["relative_path"] for entry in normalized_entries}) != len(normalized_entries):
        raise ValueError("benchmark fingerprint entries contain duplicate relative paths")
    payload = {
        "schema": "nanochat.benchmark_file_set.v1",
        "files": normalized_entries,
    }
    return "sha256:" + hashlib.sha256(canonical_json_bytes(payload, ensure_ascii=False)).hexdigest()


def build_training_data_stream_identity(data_fingerprint: str) -> dict[str, Any]:
    """Return the checkpoint identity for raw-text parquet training input."""
    if not is_sha256_fingerprint(data_fingerprint):
        raise ValueError("training data_fingerprint must be a sha256: fingerprint")
    return {
        "schema": TRAINING_DATA_STREAM_SCHEMA,
        "input_format": "raw_text_parquet",
        "source_data_fingerprint": data_fingerprint,
    }


def validate_training_data_stream_identity(
    checkpoint_identity: object,
    runtime_identity: dict[str, Any],
    *,
    source: str = "checkpoint",
) -> None:
    """Reject physically different stream resumes."""
    if not isinstance(checkpoint_identity, dict):
        raise ValueError(
            f"{source} has no authenticated training_data_stream identity; "
            "start a new run instead of guessing resume order"
        )
    if checkpoint_identity != runtime_identity:
        raise ValueError(
            "Cannot resume with a different training input stream: "
            f"checkpoint={checkpoint_identity!r}, runtime={runtime_identity!r}"
        )
