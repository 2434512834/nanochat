"""Estimate free space on the filesystem that will receive an output file."""

from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path

import psutil

DEFAULT_RESERVE_BYTES = 64 * 1024 * 1024
CHECKPOINT_KINDS = ("latest", "best", "final", "milestone", "recovery", "diagnostic")


def checkpoint_policy(values):
    """Normalize the opt-in checkpoint settings used by preflight and publication."""
    if not isinstance(values, dict):
        raise ValueError("checkpoint policy must be an object")
    result = dict(persistent=True, check_finite=True, reserve_bytes=DEFAULT_RESERVE_BYTES,
                  kind="latest", future_versions=1, estimated_version_bytes=0)
    if extra := values.keys() - result.keys():
        raise ValueError(f"unknown checkpoint policy fields: {sorted(extra)}")
    result.update(values)
    if result["kind"] not in CHECKPOINT_KINDS:
        raise ValueError("invalid checkpoint kind")
    for key in ("persistent", "check_finite"):
        if type(result[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if not result["check_finite"] and result["kind"] != "diagnostic":
        raise ValueError("only diagnostic checkpoints may disable finite-state checks")
    for key in ("reserve_bytes", "future_versions", "estimated_version_bytes"):
        if type(result[key]) is not int or result[key] < int(key == "future_versions"):
            raise ValueError(f"invalid {key}")
    return result


def target_filesystem(path: str | Path) -> Path:
    """Find the nearest existing parent, so new directories use the right mount."""
    target = Path(path).expanduser().resolve()
    while not target.exists():
        if target == target.parent:
            raise FileNotFoundError(f"Cannot resolve output filesystem for {path}")
        target = target.parent
    return target if target.is_dir() else target.parent


def filesystem_report(path: str | Path) -> dict:
    """Describe the *single* filesystem that will receive a new directory."""
    target = Path(path).expanduser().resolve()
    parent = target_filesystem(target)
    mounts = [mount for mount in psutil.disk_partitions(all=True)
              if parent.is_relative_to(mount.mountpoint)]
    mount = max(mounts, key=lambda item: len(item.mountpoint), default=None)
    usage = shutil.disk_usage(parent)
    fstype = mount.fstype if mount else None
    volatile = (fstype in {"tmpfs", "ramfs", "devtmpfs", "hugetlbfs"} or
                target.is_relative_to("/dev/shm") or target.is_relative_to("/run"))
    return {"path": str(target), "filesystem_path": str(parent),
            "device": parent.stat().st_dev, "mount": mount.mountpoint if mount else None,
            "type": fstype, "volatile": volatile, "total_bytes": usage.total,
            "free_bytes": usage.free,
            "writable": (not target.exists() or target.is_dir()) and os.access(parent, os.W_OK | os.X_OK)}


def require_persistent_storage(report: dict) -> None:
    if report["volatile"] or not report["type"]:
        raise ValueError(f"volatile or unknown checkpoint filesystem: {report['path']} ({report['type']})")
    if not report["writable"]:
        raise PermissionError(f"checkpoint directory not writable: {report['path']}")


def check_free_space(path: str | Path, estimated_bytes: int, *, reserve_bytes: int = DEFAULT_RESERVE_BYTES,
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
