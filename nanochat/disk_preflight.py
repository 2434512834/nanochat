"""Estimate free space on the filesystem that will receive an output file."""

from __future__ import annotations

import errno
import shutil
from pathlib import Path


def target_filesystem(path: str | Path) -> Path:
    """Find the nearest existing parent, so new directories use the right mount."""
    target = Path(path).expanduser().resolve()
    while not target.exists():
        if target == target.parent:
            raise FileNotFoundError(f"Cannot resolve output filesystem for {path}")
        target = target.parent
    return target if target.is_dir() else target.parent


def check_free_space(path: str | Path, estimated_bytes: int, *, reserve_bytes: int = 64 * 1024 * 1024,
                     label: str = "output") -> dict[str, int | str]:
    """Fail early when an estimated write cannot fit; actual ENOSPC still needs handling."""
    if type(estimated_bytes) is not int or estimated_bytes < 0:
        raise ValueError("estimated_bytes must be a nonnegative integer")
    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("reserve_bytes must be a nonnegative integer")
    mount_path = target_filesystem(path)
    free = shutil.disk_usage(mount_path).free
    required = estimated_bytes + reserve_bytes
    if free < required:
        raise OSError(
            errno.ENOSPC,
            f"Insufficient space for {label} on {mount_path}: need about {required:,} bytes "
            f"(including {reserve_bytes:,} bytes reserve), available {free:,} bytes",
            str(path),
        )
    return {"filesystem_path": str(mount_path), "free_bytes": free, "estimated_bytes": estimated_bytes,
            "reserve_bytes": reserve_bytes}
