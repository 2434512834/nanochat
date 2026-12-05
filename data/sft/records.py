"""Read and normalize local SFT records during data preparation."""

import os
from pathlib import Path

from data.parquet_records import iter_records as iter_parquet_records
from data.raw_records import (
    JSON_WRAPPERS,
    STRUCTURED_SUFFIXES,
    decode_csv_fields,
    iter_structured_rows,
    unique_json_wrapper,
)
from nanochat.post_training import sft_records
from nanochat.data_quality.data_integrity import stat_signature
from nanochat.fingerprints import sha256_file, strict_json_loads

VALIDATION_MANIFEST_SUFFIX = ".manifest.json"
VALIDATION_MANIFEST_SCHEMA = "nanochat.sft_validation_files.v1"


def _data_files(path):
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        for child in sorted(path.iterdir()):
            name = child.name.lower()
            if name.endswith(STRUCTURED_SUFFIXES) and not name.endswith(VALIDATION_MANIFEST_SUFFIX):
                yield from _data_files(child)
    else:
        yield path


def validation_manifest_path(path):
    path = Path(path)
    return path.with_name(path.name + VALIDATION_MANIFEST_SUFFIX)


def validation_file_manifest(path):
    """Hash the exact file inventory used by a local validation source."""
    path = Path(path)
    root = path if path.is_dir() else path.parent
    files = tuple(_data_files(path))
    entries = []
    for file in files:
        before = file.stat()
        digest = sha256_file(file)
        if stat_signature(file.stat()) != stat_signature(before):
            raise RuntimeError(f"SFT validation file changed while hashing: {file}")
        entries.append({
            "path": file.relative_to(root).as_posix(),
            "bytes": before.st_size,
            "sha256": digest,
        })
    if not entries:
        raise ValueError(f"No SFT validation files found in {path}")
    if tuple(_data_files(path)) != files:
        raise RuntimeError(f"SFT validation file inventory changed while hashing: {path}")
    return {"schema": VALIDATION_MANIFEST_SCHEMA, "files": entries}


def verify_validation_file_manifest(path):
    """Verify a published manifest when present and return the live byte inventory."""
    actual = validation_file_manifest(path)
    manifest = validation_manifest_path(path)
    if manifest.exists() or manifest.is_symlink():
        expected = strict_json_loads(manifest.read_bytes(), source=manifest)
        if actual != expected:
            raise ValueError(f"SFT validation SHA-256 manifest differs from files: {manifest}")
    return actual


def load_records(path):
    return [row for _, row in iter_records(path)]


def iter_records(path, *, exclude_path=None, allow_raw_parquet=False):
    path = os.fspath(path)
    if exclude_path is not None and Path(path).resolve() == exclude_path:
        return
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.path.isdir(path):
        for file in _data_files(Path(path)):
            yield from iter_records(
                file, exclude_path=exclude_path, allow_raw_parquet=allow_raw_parquet,
            )
        return
    if path.lower().endswith(".parquet"):
        yield from iter_parquet_records(path, stage="sft", source=path, allow_raw=allow_raw_parquet)
        return
    if path.lower().endswith(".csv"):
        for source, row in iter_structured_rows(path):
            yield source, decode_csv_fields(
                row, (*sft_records.MESSAGE_LIST_KEYS, "sft_options", "metadata", "source_group_ids", "parent_document_ids"), source=source
            )
        return
    yield from iter_structured_rows(
        path, wrappers=JSON_WRAPPERS,
        select_wrapper=lambda row: _sft_json_wrapper(row, path),
    )


def _sft_json_wrapper(row, path):
    if sft_records.has_any_key(row, sft_records.MESSAGE_LIST_KEYS + sft_records.OUTPUT_KEYS):
        return None
    key = unique_json_wrapper(row, source=path)
    if key is not None:
        return key
    raise ValueError(f"JSON file must contain an SFT record, list, or data/train/examples/rows: {path}")
