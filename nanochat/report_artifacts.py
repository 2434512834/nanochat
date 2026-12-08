"""Lightweight artifact helpers for training and data-preparation scripts."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path


def publish_new_directory(staged: Path, output: Path) -> None:
    """Atomically publish a staged directory, including against racing writers."""
    if os.name == "nt":
        staged.rename(output)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(staged), os.fsencode(output)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(src, dst, 4)  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise NotImplementedError("atomic no-replace directory publication is unavailable")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), os.fspath(output))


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
            handle.write(data)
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
