"""Shared integrity contracts for immutable raw-text Parquet snapshots."""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.data_quality.article_lineage import article_isolation, article_keys, record_metadata
from nanochat.data_quality.data_catalog import governance_catalog_binding
from nanochat.data_quality.unicode_controls import UNICODE_POLICY_VERSION
from nanochat.data_loaders.dataset import list_parquet_files, load_parquet_split_paths
from nanochat.fingerprints import (
    canonical_json_sha256,
    content_file_entries,
    content_file_set_fingerprint_from_entries,
    sha256_file,
    strict_json_loads,
    validate_report_fingerprint,
)

LOCAL_DATA_CONTENT_SCHEMA = "nanochat.local_data_content.v1"
PRETRAIN_TEXT_PARQUET_SCHEMA = "nanochat.pretrain_text_parquet.v1"
PRETRAIN_TEXT_PARQUET_MANIFEST = "manifest.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PRETRAIN_MANIFEST_FIELDS = {
    "schema",
    "source_files",
    "source_documents",
    "text_field",
    "txt_mode",
    "normalization",
    "replacement_characters_rejected",
    "control_characters_rejected",
    "deduplicate",
    "duplicates_removed",
    "split",
    "train_documents",
    "validation_documents",
    "train_characters",
    "validation_characters",
    "row_group_size",
    "target_characters_per_train_shard",
    "compression",
    "compression_level",
    "data_fingerprint_algorithm",
    "data_fingerprint_files",
    "data_fingerprint",
    "shards",
    "report_fingerprint",
    "unicode_format_control_policy",
    "reserved_token_strings_removed",
    "reserved_token_strings_policy",
}
_PRETRAIN_OPTIONAL_MANIFEST_FIELDS = {
    "article_isolation",
    "fim",
    "governance_catalog",
    "txt_chunk_chars",
}


def _manifest_int(payload: dict[str, Any], key: str, *, minimum: int = 0) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"custom pretrain manifest {key} must be an integer >= {minimum}")
    return value


def _manifest_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def is_absolute_provenance_path(value: object) -> bool:
    """Recognize absolute POSIX or Windows provenance without host dependence."""
    return bool(
        isinstance(value, str)
        and value
        and (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute())
    )


def validate_pretrain_text_parquet_manifest(
    data_dir: str | os.PathLike[str],
    *,
    parquet_paths=None,
    fingerprint_entries=None,
) -> dict[str, Any] | None:
    """Authenticate a converter-produced custom pretraining corpus.

    Raw corpora declare their paths separately in ``splits.json``. A present
    converter manifest must authenticate both the shard bytes and assignments.
    """
    data_root = Path(data_dir).resolve()
    manifest_path = data_root / PRETRAIN_TEXT_PARQUET_MANIFEST
    if not manifest_path.exists():
        return None
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"custom pretrain manifest must be a regular file: {manifest_path}")
    before = stat_signature(os.stat(manifest_path))
    manifest_bytes = manifest_path.read_bytes()
    if stat_signature(os.stat(manifest_path)) != before:
        raise RuntimeError(f"custom pretrain manifest changed while reading: {manifest_path}")
    manifest = strict_json_loads(manifest_bytes, source=manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError(f"custom pretrain manifest must be a JSON object: {manifest_path}")
    manifest_fields = set(manifest)
    missing_fields = _PRETRAIN_MANIFEST_FIELDS - manifest_fields
    unknown_fields = (
        manifest_fields - _PRETRAIN_MANIFEST_FIELDS - _PRETRAIN_OPTIONAL_MANIFEST_FIELDS
    )
    if missing_fields or unknown_fields:
        raise ValueError(
            "custom pretrain manifest fields are invalid; "
            f"missing={sorted(missing_fields)}, unknown={sorted(unknown_fields)}"
        )
    if manifest.get("schema") != PRETRAIN_TEXT_PARQUET_SCHEMA:
        raise ValueError(f"unsupported custom pretrain manifest schema: {manifest.get('schema')!r}")
    validate_report_fingerprint(manifest)
    unicode_policy = manifest["unicode_format_control_policy"]
    raw_conversion = manifest.get("normalization") == "none"
    if raw_conversion and unicode_policy is not None:
        raise ValueError("raw conversion cannot attest to a Unicode cleaning policy")
    if not raw_conversion and (
        not isinstance(unicode_policy, dict)
        or set(unicode_policy) != {"version", "blocked_documents"}
        or unicode_policy["version"] != UNICODE_POLICY_VERSION
        or type(unicode_policy["blocked_documents"]) is not int
        or unicode_policy["blocked_documents"] != 0
    ):
        raise ValueError("custom pretrain manifest has an invalid Unicode policy attestation")
    if manifest.get("data_fingerprint_algorithm") != "sha256-relative-path-split-content-v2":
        raise ValueError("custom pretrain manifest has unsupported data fingerprint algorithm")

    source_files = manifest.get("source_files")
    if not isinstance(source_files, list) or not source_files:
        raise ValueError("custom pretrain manifest source_files must be a non-empty list")
    source_paths = set()
    for index, entry in enumerate(source_files):
        if not isinstance(entry, dict) or set(entry) != {"path", "roles", "bytes", "sha256"}:
            raise ValueError(f"custom pretrain source_files[{index}] has invalid fields")
        source_path = entry["path"]
        if (
            not isinstance(source_path, str)
            or not source_path
            or not is_absolute_provenance_path(source_path)
            or source_path in source_paths
        ):
            raise ValueError(f"custom pretrain source_files[{index}].path is invalid or repeated")
        source_paths.add(source_path)
        roles = entry["roles"]
        if (
            not isinstance(roles, list)
            or not roles
            or roles != sorted(set(roles))
            or not set(roles) <= {"train", "val"}
        ):
            raise ValueError(f"custom pretrain source_files[{index}].roles is invalid")
        byte_count = entry["bytes"]
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
            raise ValueError(f"custom pretrain source_files[{index}].bytes is invalid")
        _manifest_sha256(entry["sha256"], f"custom pretrain source_files[{index}].sha256")

    source_documents = _manifest_int(manifest, "source_documents", minimum=2)
    text_field = manifest.get("text_field")
    if (
        not isinstance(text_field, str)
        or not text_field
        or any(not part for part in text_field.split("."))
    ):
        raise ValueError("custom pretrain manifest text_field must be a non-empty dotted path")
    if manifest.get("txt_mode") not in {"document", "line", "paragraph", "chunk"}:
        raise ValueError("custom pretrain manifest has an invalid txt_mode")
    if manifest["txt_mode"] == "chunk":
        _manifest_int(manifest, "txt_chunk_chars", minimum=1)
    elif "txt_chunk_chars" in manifest:
        raise ValueError("custom pretrain manifest txt_chunk_chars requires chunk mode")
    train_documents = _manifest_int(manifest, "train_documents", minimum=1)
    validation_documents = _manifest_int(manifest, "validation_documents", minimum=1)
    duplicates_removed = _manifest_int(manifest, "duplicates_removed")
    train_characters = _manifest_int(manifest, "train_characters", minimum=1)
    validation_characters = _manifest_int(manifest, "validation_characters", minimum=1)
    _manifest_int(manifest, "row_group_size", minimum=1)
    _manifest_int(manifest, "target_characters_per_train_shard", minimum=1)
    compression_level = _manifest_int(manifest, "compression_level", minimum=1)
    if compression_level > 22 or manifest.get("compression") != "zstd":
        raise ValueError("custom pretrain manifest compression contract is invalid")
    if source_documents != train_documents + validation_documents + duplicates_removed:
        raise ValueError("custom pretrain manifest document counters do not reconcile")
    if manifest.get("deduplicate") is not True and duplicates_removed != 0:
        raise ValueError(
            "custom pretrain manifest reports removed duplicates with deduplication disabled"
        )
    for key in (
        "replacement_characters_rejected",
        "control_characters_rejected",
        "deduplicate",
    ):
        if not isinstance(manifest[key], bool):
            raise ValueError(f"custom pretrain manifest {key} must be boolean")
    if manifest["reserved_token_strings_removed"] is raw_conversion:
        raise ValueError("custom pretrain reserved token attestation disagrees with normalization")
    expected_reserved_policy = "none" if raw_conversion else "escape_angle_brackets_v1"
    if manifest["reserved_token_strings_policy"] != expected_reserved_policy:
        raise ValueError("custom pretrain manifest reserved_token_strings_policy is unsupported")
    if raw_conversion and any((
        manifest["replacement_characters_rejected"],
        manifest["control_characters_rejected"],
        manifest["deduplicate"],
        manifest.get("fim") is not None,
        manifest.get("governance_catalog") is not None,
    )):
        raise ValueError("raw conversion cannot attest to cleaning, FIM, or catalog verification")
    fim = manifest.get("fim")
    if fim is not None:
        _validate_fim_manifest(fim)
    governance_catalog = manifest.get("governance_catalog")
    if governance_catalog is not None:
        if not isinstance(governance_catalog, dict):
            raise ValueError("custom pretrain governance_catalog must be an object")
        normalized_governance_catalog = governance_catalog_binding(
            governance_catalog.get("file_identity"),
            governance_catalog.get("verification"),
        )
        if governance_catalog != normalized_governance_catalog:
            raise ValueError("custom pretrain governance_catalog binding is invalid")
    if not raw_conversion and manifest.get("normalization") != "strict-utf8+line-endings+NFC+layout-preserved":
        raise ValueError("custom pretrain manifest normalization contract is unsupported")
    split = manifest.get("split")
    if not isinstance(split, dict) or split.get("method") not in {
        "explicit",
        "catalog",
    }:
        raise ValueError("custom pretrain manifest split contract is invalid")
    if split["method"] == "explicit":
        if set(split) != {"method", "validation_inputs"}:
            raise ValueError("custom pretrain explicit split fields are invalid")
        value = split["validation_inputs"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("custom pretrain validation_inputs must be positive")
    else:
        if set(split) != {"method", "catalog_fingerprint"}:
            raise ValueError("custom pretrain catalog split fields are invalid")
        if governance_catalog is None:
            raise ValueError("custom pretrain catalog split requires governance_catalog")
        catalog_fingerprint = split.get("catalog_fingerprint")
        if (
            catalog_fingerprint
            != normalized_governance_catalog["verification"]["catalog_fingerprint"]
        ):
            raise ValueError("custom pretrain catalog split fingerprint mismatch")
    if governance_catalog is not None and split["method"] != "catalog":
        raise ValueError("custom pretrain governance_catalog requires catalog split semantics")

    manifest_entries = manifest.get("data_fingerprint_files")
    if not isinstance(manifest_entries, list) or not manifest_entries:
        raise ValueError("custom pretrain manifest data_fingerprint_files must be non-empty")
    manifest_fingerprint = content_file_set_fingerprint_from_entries(manifest_entries)
    if manifest.get("data_fingerprint") != manifest_fingerprint:
        raise ValueError("custom pretrain manifest data fingerprint does not match its records")

    paths = (
        [str(Path(path).resolve()) for path in parquet_paths]
        if parquet_paths is not None
        else resolved_parquet_file_set(data_root)
    )
    splits = {entry["relative_path"]: entry["split"] for entry in manifest_entries}
    actual_entries = (
        list(fingerprint_entries)
        if fingerprint_entries is not None
        else content_file_entries(paths, root=data_root, splits=splits)
    )
    if content_file_set_fingerprint_from_entries(actual_entries) != manifest_fingerprint:
        raise ValueError("custom pretrain parquet bytes differ from manifest fingerprint")
    if actual_entries != manifest_entries:
        raise ValueError("custom pretrain parquet file records differ from manifest")
    if set(splits.values()) != {"train", "val"}:
        raise ValueError("custom pretrain manifest must declare both train and val shards")
    expected_names = {entry["relative_path"] for entry in manifest_entries}
    actual_directory_entries = {entry.name for entry in data_root.iterdir()}
    expected_sidecars = (
        {Path(name).with_suffix(".lineage.jsonl").name for name in expected_names}
        if "article_isolation" in manifest else set()
    )
    if actual_directory_entries != {PRETRAIN_TEXT_PARQUET_MANIFEST, *expected_names, *expected_sidecars}:
        raise ValueError("custom pretrain directory does not exactly match manifest file set")

    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("custom pretrain manifest shards must be a non-empty list")
    shard_by_name = {}
    for index, shard in enumerate(shards):
        required = {
            "filename",
            "split",
            "documents",
            "characters",
            "row_groups",
            "bytes",
            "sha256",
            "arrow_schema",
        }
        if not isinstance(shard, dict) or set(shard) != required:
            raise ValueError(f"custom pretrain shards[{index}] has invalid fields")
        filename = shard["filename"]
        if not isinstance(filename, str) or filename in shard_by_name:
            raise ValueError(f"custom pretrain shards[{index}].filename is invalid or repeated")
        shard_by_name[filename] = shard
    if set(shard_by_name) != expected_names:
        raise ValueError("custom pretrain shard records do not match fingerprint file set")

    entry_by_name = {entry["relative_path"]: entry for entry in manifest_entries}
    computed_train_documents = computed_val_documents = 0
    computed_train_characters = computed_val_characters = 0
    for filename, shard in shard_by_name.items():
        entry = entry_by_name[filename]
        if shard["split"] != entry["split"]:
            raise ValueError(f"custom pretrain shard split mismatch for {filename}")
        if shard["bytes"] != entry["bytes"] or shard["sha256"] != entry["sha256"]:
            raise ValueError(f"custom pretrain shard identity mismatch for {filename}")
        documents = _manifest_int(shard, "documents", minimum=1)
        characters = _manifest_int(shard, "characters", minimum=1)
        row_groups = _manifest_int(shard, "row_groups", minimum=1)
        path = data_root / filename
        with pq.ParquetFile(path) as parquet:
            schema = parquet.schema_arrow
            expected_schema = pa.schema([pa.field("text", pa.string(), nullable=False)])
            if schema != expected_schema or shard["arrow_schema"] != str(schema):
                raise ValueError(f"custom pretrain shard schema mismatch for {filename}")
            if parquet.metadata.num_rows != documents or parquet.num_row_groups != row_groups:
                raise ValueError(f"custom pretrain shard row statistics mismatch for {filename}")
        if shard["split"] == "train":
            computed_train_documents += documents
            computed_train_characters += characters
        else:
            computed_val_documents += documents
            computed_val_characters += characters
    if (
        computed_train_documents != train_documents
        or computed_val_documents != validation_documents
        or computed_train_characters != train_characters
        or computed_val_characters != validation_characters
    ):
        raise ValueError("custom pretrain manifest split totals do not match shard records")

    identity = {
        "schema": PRETRAIN_TEXT_PARQUET_SCHEMA,
        "manifest_path": str(manifest_path),
        "manifest_sha256": "sha256:" + hashlib.sha256(manifest_bytes).hexdigest(),
        "report_fingerprint": manifest["report_fingerprint"],
        "data_fingerprint": manifest_fingerprint,
        "shard_count": len(shards),
        "train_documents": train_documents,
        "validation_documents": validation_documents,
        "text_field": text_field,
        "txt_mode": manifest["txt_mode"],
        "reserved_token_strings_removed": not raw_conversion,
        "reserved_token_strings_contract": "unverified" if raw_conversion else "manifest_attested",
        "fim": fim,
    }
    if "article_isolation" in manifest:
        identity["article_isolation"] = _verify_article_sidecars(
            data_root, shard_by_name, manifest["article_isolation"]
        )
    if governance_catalog is not None:
        identity["governance_catalog"] = governance_catalog
    if "txt_chunk_chars" in manifest:
        identity["txt_chunk_chars"] = manifest["txt_chunk_chars"]
    return identity


def _verify_article_sidecars(data_root, shards, attestation):
    if not isinstance(attestation, dict) or attestation.get("schema") != "nanochat.base_article_lineage.v1":
        raise ValueError("invalid Base article lineage attestation")
    sidecars = attestation.get("sidecars")
    if not isinstance(sidecars, list) or len(sidecars) != len(shards):
        raise ValueError("Base lineage sidecars must cover all Parquet shards")
    by_shard = {}
    for entry in sidecars:
        if not isinstance(entry, dict) or set(entry) != {"filename", "parquet", "split", "rows", "sha256"}:
            raise ValueError("invalid Base lineage sidecar entry")
        name = entry["parquet"]
        shard = shards.get(name)
        if shard is None or name in by_shard:
            raise ValueError("Base lineage sidecar has an unknown or repeated Parquet shard")
        expected = Path(name).with_suffix(".lineage.jsonl").name
        if entry["filename"] != expected or entry["split"] != shard["split"] or entry["rows"] != shard["documents"]:
            raise ValueError(f"Base lineage sidecar does not match Parquet shard: {name}")
        by_shard[name] = entry

    def scan(split):
        for entry in by_shard.values():
            if entry["split"] != split:
                continue
            yield from _scan_article_sidecar(data_root, entry)

    report = article_isolation(scan("train"), scan("val"))
    if report["conflicts"]:
        raise ValueError(f"Base article overlap: {report['conflicts'][:3]}")
    if report["missing_lineage"] != attestation.get("missing_lineage"):
        raise ValueError("Base lineage missing counts differ from the manifest")
    return {
        "formal_training_allowed": report["formal_training_allowed"],
        "missing_lineage": report["missing_lineage"],
        "lineage_fingerprints": report["lineage_fingerprints"],
        "fingerprint": canonical_json_sha256(attestation, ensure_ascii=False),
    }


def _scan_article_sidecar(data_root, entry):
    path = data_root / entry["filename"]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular Base lineage sidecar: {path}")
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as handle:
        for raw in handle:
            digest.update(raw)
            row = strict_json_loads(raw, source=f"{path}:{count + 1}")
            if (
                not isinstance(row, dict) or type(row.get("row")) is not int or row["row"] != count
                or row.get("split") != entry["split"] or not isinstance(row.get("source"), str)
                or "metadata" not in row
            ):
                raise ValueError(f"{path}: invalid lineage row {count}")
            source = row["source"]
            count += 1
            yield source, article_keys(record_metadata(row, source=source), source=source)
    if count != entry["rows"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"{path}: lineage sidecar row count or SHA256 mismatch")


def iter_base_article_rows(data_dir, split):
    """Read one explicitly assigned split from an authenticated Base export."""
    data_root = Path(data_dir)
    identity = validate_pretrain_text_parquet_manifest(data_root)
    if identity is None or "article_isolation" not in identity:
        raise ValueError(f"{data_root}: no authenticated article sidecars")
    path = data_root / PRETRAIN_TEXT_PARQUET_MANIFEST
    raw = path.read_bytes()
    if "sha256:" + hashlib.sha256(raw).hexdigest() != identity["manifest_sha256"]:
        raise ValueError(f"{path}: manifest changed after verification")
    manifest = strict_json_loads(raw, source=path)
    for entry in manifest["article_isolation"]["sidecars"]:
        if entry["split"] == split:
            yield from _scan_article_sidecar(data_root, entry)


def _manifest_float(payload: dict[str, Any], key: str, *, minimum=None, maximum=None) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"custom pretrain manifest fim.{key} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"custom pretrain manifest fim.{key} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"custom pretrain manifest fim.{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"custom pretrain manifest fim.{key} must be <= {maximum}")
    return value


def _validate_fim_manifest(fim: object) -> None:
    required = {
        "schema",
        "enabled",
        "rate",
        "spm_rate",
        "seed",
        "min_chars",
        "min_middle_chars",
        "max_middle_fraction",
        "apply_to_val",
        "applied_documents",
        "skipped_documents",
        "passthrough_documents",
        "format_counts",
        "skip_reasons",
    }
    if not isinstance(fim, dict) or set(fim) != required:
        raise ValueError("custom pretrain manifest fim fields are invalid")
    if fim.get("schema") != "nanochat.fim_transform.v1":
        raise ValueError("custom pretrain manifest fim schema is invalid")
    for key in ("enabled", "apply_to_val"):
        if not isinstance(fim.get(key), bool):
            raise ValueError(f"custom pretrain manifest fim.{key} must be boolean")
    _manifest_float(fim, "rate", minimum=0.0, maximum=1.0)
    _manifest_float(fim, "spm_rate", minimum=0.0, maximum=1.0)
    _manifest_float(fim, "max_middle_fraction", minimum=0.0, maximum=1.0)
    _manifest_int(fim, "seed")
    _manifest_int(fim, "min_chars", minimum=1)
    _manifest_int(fim, "min_middle_chars", minimum=1)
    applied = _manifest_int(fim, "applied_documents")
    _manifest_int(fim, "skipped_documents")
    _manifest_int(fim, "passthrough_documents")
    format_counts = fim.get("format_counts")
    if not isinstance(format_counts, dict) or set(format_counts) != {"PSM", "SPM"}:
        raise ValueError("custom pretrain manifest fim.format_counts is invalid")
    psm = _manifest_int(format_counts, "PSM")
    spm = _manifest_int(format_counts, "SPM")
    if psm + spm != applied:
        raise ValueError("custom pretrain manifest fim format counts do not reconcile")
    skip_reasons = fim.get("skip_reasons")
    if not isinstance(skip_reasons, dict):
        raise ValueError("custom pretrain manifest fim.skip_reasons must be an object")
    for key, value in skip_reasons.items():
        if not isinstance(key, str) or not key:
            raise ValueError("custom pretrain manifest fim.skip_reasons keys must be text")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                "custom pretrain manifest fim.skip_reasons values must be non-negative integers"
            )


def stat_signature(stat_result: os.stat_result) -> tuple[int, int, int, int, int]:
    """Return the metadata used to decide whether a file needs re-hashing."""
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    )


def resolved_parquet_file_set(data_root: str | os.PathLike[str]) -> list[str]:
    """Resolve the strict direct-child Parquet set below ``data_root``."""
    root = Path(data_root).resolve()
    paths = [str(Path(path).resolve()) for path in list_parquet_files(str(root))]
    escaped = [path for path in paths if Path(path).parent != root]
    if escaped:
        raise ValueError(f"raw parquet shard resolves outside audited data directory: {escaped[0]}")
    return paths


def local_data_content_identity(
    path: str | os.PathLike[str],
    *,
    allowed_suffixes: tuple[str, ...] = (".json", ".jsonl"),
) -> dict[str, Any]:
    """Return a stable content identity for one local data file or directory.

    Directory traversal includes only sorted direct-child files with an allowed
    extension. File names and bytes are identity-bearing. Training entrypoints
    record absolute host paths separately.
    """
    root = Path(path).resolve()
    suffixes = tuple(allowed_suffixes)
    if not suffixes or any(not isinstance(suffix, str) or not suffix for suffix in suffixes):
        raise ValueError("allowed_suffixes must contain non-empty strings")
    if root.is_dir():
        files = sorted(
            (
                child
                for child in root.iterdir()
                if child.is_file() and child.name.endswith(suffixes)
            ),
            key=lambda child: child.name,
        )
    elif root.is_file():
        if not root.name.endswith(suffixes):
            raise ValueError(
                f"Unsupported local data file type: {root}. Expected one of {', '.join(suffixes)}"
            )
        files = [root]
    else:
        raise FileNotFoundError(f"local data path not found: {root}")
    if not files:
        raise ValueError(f"local data path contains no supported files: {root}")

    entries = []
    for file_path in files:
        before = os.stat(file_path)
        before_signature = stat_signature(before)
        digest = sha256_file(file_path)
        after_signature = stat_signature(os.stat(file_path))
        if after_signature != before_signature:
            raise RuntimeError(f"local data file changed while hashing: {file_path}")
        entries.append(
            {
                "relative_path": file_path.name,
                "bytes": before.st_size,
                "sha256": digest,
            }
        )

    payload = {
        "schema": LOCAL_DATA_CONTENT_SCHEMA,
        "files": entries,
    }
    return {
        "schema": LOCAL_DATA_CONTENT_SCHEMA,
        "file_count": len(entries),
        "total_bytes": sum(entry["bytes"] for entry in entries),
        "fingerprint": canonical_json_sha256(payload, ensure_ascii=False),
    }


def validate_local_data_content_identity(
    checkpoint_identity: object,
    runtime_identity: dict[str, Any] | None,
    *,
    source: str,
) -> None:
    """Reject resume when local training data bytes or membership changed."""
    if checkpoint_identity != runtime_identity:
        if not isinstance(checkpoint_identity, dict):
            raise ValueError(
                f"{source} has no authenticated local data content identity; "
                "start a new run instead of resuming from unverifiable data"
            )
        raise ValueError(
            f"Cannot resume with different {source}: "
            f"checkpoint={checkpoint_identity!r}, runtime={runtime_identity!r}"
        )


def assert_exact_parquet_file_set(
    data_root: str | os.PathLike[str],
    expected_paths,
) -> None:
    """Reject additions, removals, and path substitutions in a frozen corpus."""
    actual = set(resolved_parquet_file_set(data_root))
    expected = {str(Path(path).resolve()) for path in expected_paths}
    if actual != expected:
        raise RuntimeError(
            "audited raw parquet file set changed: "
            f"missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )


def verify_file_contract(
    filepath: str | os.PathLike[str],
    contract: dict[str, Any],
    verified_signatures: dict[str, tuple[int, int, int, int, int]],
) -> tuple[int, int, int, int, int]:
    """Validate one file against its size/hash contract without a stat/hash race."""
    filepath = str(Path(filepath).resolve())
    try:
        before = os.stat(filepath)
    except FileNotFoundError as exc:
        raise RuntimeError(f"validated parquet shard disappeared: {filepath}") from exc
    if before.st_size != contract["bytes"]:
        raise RuntimeError(
            f"validated parquet shard size changed: {filepath}; "
            f"manifest={contract['bytes']}, actual={before.st_size}"
        )
    signature = stat_signature(before)
    if verified_signatures.get(filepath) != signature:
        digest = sha256_file(filepath)
        after_signature = stat_signature(os.stat(filepath))
        if after_signature != signature:
            raise RuntimeError(f"validated parquet shard changed while hashing: {filepath}")
        if digest != contract["sha256"]:
            raise RuntimeError(f"validated parquet shard hash changed: {filepath}")
        verified_signatures[filepath] = signature
    return signature


def pin_audited_raw_parquet_files(
    data_dir: str | os.PathLike[str],
    audit_entries: list[dict[str, Any]],
    expected_fingerprint: str,
) -> dict[str, Any]:
    """Authenticate and freeze the exact raw Parquet stream for training.

    The supplied records are a manifest, not a hint for a fresh scan. Every
    byte is re-hashed before returning, with exact-set checks on both sides of
    the hashing pass to close the directory scan/hash race.
    """
    data_root = Path(data_dir).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"audited raw data directory not found: {data_root}")
    if not isinstance(audit_entries, list) or not audit_entries:
        raise ValueError("P0 data audit must contain non-empty data_fingerprint_files")
    entries_fingerprint = content_file_set_fingerprint_from_entries(audit_entries)
    if entries_fingerprint != expected_fingerprint:
        raise ValueError(
            "P0 data audit fingerprint entries do not match data_fingerprint: "
            f"entries={entries_fingerprint}, report={expected_fingerprint}"
        )

    expected_paths = []
    contracts = {}
    for entry in sorted(audit_entries, key=lambda item: item["relative_path"]):
        relative_path = Path(entry["relative_path"])
        if relative_path.parent != Path("."):
            raise ValueError(
                "raw P0 shard paths must be direct children of data_dir: "
                f"{entry['relative_path']!r}"
            )
        path = (data_root / relative_path).resolve()
        if path.parent != data_root:
            raise ValueError(f"audited raw shard escapes data directory: {relative_path}")
        path_string = str(path)
        expected_paths.append(path_string)
        contracts[path_string] = {
            "bytes": entry["bytes"],
            "sha256": entry["sha256"],
        }

    if len(expected_paths) != len(set(expected_paths)):
        raise ValueError("P0 data audit contains duplicate raw parquet paths")
    assert_exact_parquet_file_set(data_root, expected_paths)
    split_paths = load_parquet_split_paths(data_root, parquet_paths=expected_paths)
    audited_splits = {entry["relative_path"]: entry["split"] for entry in audit_entries}
    declared_splits = {
        Path(path).name: split for split, paths in split_paths.items() for path in paths
    }
    if declared_splits != audited_splits:
        raise ValueError("Declared train/val paths differ from the P0 data audit")
    verified_signatures = {}
    for filepath in expected_paths:
        verify_file_contract(filepath, contracts[filepath], verified_signatures)
        contracts[filepath]["signature"] = verified_signatures[filepath]
    assert_exact_parquet_file_set(data_root, expected_paths)
    if load_parquet_split_paths(data_root, parquet_paths=expected_paths) != split_paths:
        raise RuntimeError("Declared train/val paths changed while pinning the corpus")
    directory_signature = stat_signature(os.stat(data_root))
    return {
        "data_root": str(data_root),
        "parquet_paths": tuple(expected_paths),
        "split_paths": split_paths,
        "file_contracts": contracts,
        "directory_contract": {
            "data_root": str(data_root),
            "expected_paths": tuple(expected_paths),
            "signature": directory_signature,
        },
    }


def verify_directory_contract(
    directory_contract: dict[str, Any] | None,
    last_signature: tuple[int, int, int, int, int] | None,
):
    """Re-scan a directory only when its metadata signature changes."""
    if directory_contract is None:
        return last_signature
    data_root = directory_contract["data_root"]
    try:
        signature = stat_signature(os.stat(data_root))
    except FileNotFoundError as exc:
        raise RuntimeError(f"audited raw data directory disappeared: {data_root}") from exc
    if signature != last_signature:
        assert_exact_parquet_file_set(data_root, directory_contract["expected_paths"])
    return signature
