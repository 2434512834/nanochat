"""Lightweight artifact helpers for training and data-preparation scripts."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path


def validate_output_target(path: str | Path, *, overwrite: bool = False) -> Path:
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError(f"output target must not be a symbolic link: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists (pass --overwrite to replace it): {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"output target exists and is not a regular file: {path}")
    return path


def ensure_distinct_paths(paths: Mapping[str, str | Path]) -> None:
    seen = {}
    for label, raw_path in paths.items():
        path = Path(raw_path).expanduser().resolve(strict=False)
        key = os.path.normcase(os.path.normpath(str(path)))
        previous = seen.get(key)
        if previous is not None:
            raise ValueError(f"{label} aliases {previous}: {path}")
        seen[key] = label


def atomic_write_bytes(path: str | Path, data: bytes, *, overwrite: bool = False) -> Path:
    return _atomic_write_chunks(path, (data,), overwrite=overwrite)


def _atomic_write_chunks(path, chunks, *, overwrite=False):
    path = validate_output_target(path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.writelines(chunks)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"output already exists (pass --overwrite to replace it): {path}"
                ) from exc
            temporary.unlink()
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError as exc:
            warnings.warn(
                f"artifact was published, but directory fsync failed for {path.parent}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def atomic_write_text(path: str | Path, text: str, *, overwrite: bool = False) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite)


def atomic_write_json(
    path: str | Path,
    payload: object,
    *,
    pretty: bool = False,
    overwrite: bool = False,
) -> Path:
    serialized = (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2 if pretty else None,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    return atomic_write_text(path, serialized, overwrite=overwrite)


def records_to_jsonl(records) -> str:
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for record in records
    )


def atomic_write_jsonl(path, records, *, overwrite=False):
    return _atomic_write_chunks(
        path, (records_to_jsonl((record,)).encode("utf-8") for record in records),
        overwrite=overwrite,
    )


def atomic_write_json_with_rows(path, metadata, field, rows, *, overwrite=False):
    """Publish a JSON object while serializing its large row array incrementally."""
    if field in metadata:
        raise ValueError(f"duplicate report field: {field}")
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, allow_nan=False)

    def chunks():
        yield b"{\n"
        for key in sorted((*metadata, field)):
            yield (encoder.encode(key) + ": ").encode("utf-8")
            if key == field:
                yield b"["
                for index, row in enumerate(rows):
                    if index:
                        yield b","
                    yield encoder.encode(row).encode("utf-8")
                yield b"]"
            else:
                yield encoder.encode(metadata[key]).encode("utf-8")
            yield b"\n" if key == last_key else b",\n"
        yield b"}\n"

    last_key = max((*metadata, field))
    return _atomic_write_chunks(path, chunks(), overwrite=overwrite)
