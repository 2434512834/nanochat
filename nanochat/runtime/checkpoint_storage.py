"""Checkpoint artifact authentication and atomic file publication."""

import contextlib
import hashlib
import json
import os
import stat
import tempfile

import torch

from nanochat.common import safe_torch_load
from nanochat.fingerprints import file_stat_identity, is_sha256_fingerprint, strict_json_loads


def lstat_checkpoint_file_identity(path, label):
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing {label}: {path}") from exc
    if not stat.S_ISREG(path_stat.st_mode):
        raise ValueError(f"{label} must be a regular file: {path}")
    return file_stat_identity(path_stat)


def _open_checkpoint_file(path):
    """Open one regular checkpoint leaf without following a symbolic link."""
    path = os.path.abspath(os.fspath(path))
    if os.path.islink(path):
        raise ValueError(f"checkpoint artifact must not be a symbolic link: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        if os.path.islink(path):
            raise ValueError(f"checkpoint artifact must not be a symbolic link: {path}") from exc
        raise
    handle = os.fdopen(descriptor, "rb")
    try:
        opened = os.fstat(handle.fileno())
        path_stat = os.lstat(path)
        if not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(path_stat.st_mode):
            raise ValueError(f"checkpoint artifact must be a regular file: {path}")
        if file_stat_identity(opened) != file_stat_identity(path_stat):
            raise RuntimeError(f"checkpoint changed while it was being opened: {path}")
    except BaseException:
        handle.close()
        raise
    return handle


def _hash_open_checkpoint_file(handle):
    digest = hashlib.sha256()
    total = 0
    handle.seek(0)
    while chunk := handle.read(1024 * 1024):
        digest.update(chunk)
        total += len(chunk)
    return "sha256:" + digest.hexdigest(), total


def _require_open_file_unchanged(path, handle, before, *, total=None):
    after = os.fstat(handle.fileno())
    try:
        path_after = os.lstat(path)
    except FileNotFoundError as exc:
        raise RuntimeError(f"checkpoint changed while it was being authenticated: {path}") from exc
    identity = file_stat_identity(before)
    if (
        identity != file_stat_identity(after)
        or identity != file_stat_identity(path_after)
        or not stat.S_ISREG(path_after.st_mode)
        or (total is not None and total != after.st_size)
    ):
        raise RuntimeError(f"checkpoint changed while it was being authenticated: {path}")


def stable_file_sha256(path):
    """Hash one immutable regular checkpoint file and reject replacement."""
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        digest, total = _hash_open_checkpoint_file(handle)
        _require_open_file_unchanged(path, handle, before, total=total)
    return digest, file_stat_identity(before)


def load_authenticated_torch_artifact(path, expected_sha256, *, map_location):
    """Load exactly the regular-file bytes authenticated by a manifest digest."""
    if not isinstance(expected_sha256, str) or not is_sha256_fingerprint(expected_sha256):
        raise ValueError("checkpoint manifest SHA256 must be a prefixed digest")
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        digest, total = _hash_open_checkpoint_file(handle)
        if digest != expected_sha256:
            raise ValueError(f"checkpoint artifact digest mismatch: {path}")
        _require_open_file_unchanged(path, handle, before, total=total)
        handle.seek(0)
        payload = safe_torch_load(handle, map_location=map_location)
        # Loading stays bound to the authenticated open inode. Re-check its
        # identity after deserialization without a second full-file hash.
        _require_open_file_unchanged(
            path,
            handle,
            before,
            total=total,
        )
    return payload


def load_authenticated_json_artifact(path, expected_sha256):
    """Parse exactly the regular-file JSON bytes authenticated by a digest."""
    if not isinstance(expected_sha256, str) or not is_sha256_fingerprint(expected_sha256):
        raise ValueError("checkpoint manifest SHA256 must be a prefixed digest")
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        payload = handle.read()
        total = len(payload)
        digest = "sha256:" + hashlib.sha256(payload).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"checkpoint artifact digest mismatch: {path}")
        _require_open_file_unchanged(path, handle, before, total=total)
    parsed = strict_json_loads(payload, source=path)
    if not isinstance(parsed, dict):
        raise ValueError(f"checkpoint JSON artifact must be an object: {path}")
    return parsed


def load_strict_json_object(path, label):
    """Load one stable regular JSON object without duplicate-key last-wins."""
    path = os.path.abspath(os.fspath(path))
    with _open_checkpoint_file(path) as handle:
        before = os.fstat(handle.fileno())
        payload = handle.read()
        _require_open_file_unchanged(
            path,
            handle,
            before,
            total=len(payload),
        )
    parsed = strict_json_loads(payload, source=path)
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be an object: {path}")
    return parsed


def _publish_temporary_file(tmp_path, path, *, allow_replace):
    if allow_replace:
        os.replace(tmp_path, path)
        return
    # Publish the complete inode in one operation. Reserving a zero-byte
    # destination first could leave a false commit marker on process exit.
    try:
        os.link(tmp_path, path)
    except FileExistsError as exc:
        raise FileExistsError(f"immutable checkpoint artifact already exists: {path}") from exc


@contextlib.contextmanager
def numeric_checkpoint_lock(checkpoint_dir, suffix):
    """Serialize writers for one selector, including recovery after process exit."""
    directory = os.path.join(checkpoint_dir, ".numeric-locks")
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, suffix), "a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _temporary_output_path(path):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    descriptor, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.tmp-",
        dir=directory,
    )
    os.close(descriptor)
    return tmp_path


def atomic_torch_save(obj, path, *, allow_replace=True):
    tmp_path = _temporary_output_path(path)
    try:
        torch.save(obj, tmp_path)
        _publish_temporary_file(tmp_path, path, allow_replace=allow_replace)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)


def atomic_json_dump(obj, path, *, allow_replace=True):
    tmp_path = _temporary_output_path(path)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        _publish_temporary_file(tmp_path, path, allow_replace=allow_replace)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)
