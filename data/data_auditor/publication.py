"""Publish immutable audit reports with a single generation pointer."""

import fcntl
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

from data.parquet.quality import sha256_file

OUTPUT_NAMES = ("findings.jsonl", "statistics.json", "report.xlsx")
CURRENT = ".audit-current"
GENERATIONS = ".audit-generations"


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _seal(directory):
    manifest = {
        "audit_run_id": json.loads((directory / "statistics.json").read_bytes())["audit_run_id"],
        "sha256": {name: sha256_file(directory / name) for name in OUTPUT_NAMES},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    for name in (*OUTPUT_NAMES, "manifest.json"):
        with (directory / name).open("rb") as stream:
            os.fsync(stream.fileno())
    _sync_directory(directory)


def _link(target, path):
    pending = path.parent / f".audit-link-{uuid4().hex}"
    pending.symlink_to(target)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def current_report_directory(output_dir: Path) -> Path:
    """Resolve once before opening multiple files from the same generation."""
    root = output_dir.resolve()
    try:
        candidate = (root / CURRENT).resolve(strict=True)
    except RuntimeError as exc:
        raise OSError("Invalid audit report generation pointer") from exc
    if candidate.parent != root / GENERATIONS or any(
        (candidate / name).is_symlink() or not (candidate / name).is_file()
        for name in (*OUTPUT_NAMES, "manifest.json")
    ):
        raise OSError("Invalid audit report generation")
    return candidate


def _verify_legacy(root):
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        run_id = json.loads((root / "statistics.json").read_bytes())["audit_run_id"]
        with (root / "findings.jsonl").open(encoding="utf-8") as stream:
            if any(json.loads(line)["audit_run_id"] != run_id for line in stream):
                raise OSError("Legacy audit reports contain different runs")
        book = load_workbook(root / "report.xlsx", read_only=True)
        try:
            if dict(book["Summary"].values)["Audit run"] != run_id:
                raise OSError("Legacy audit reports contain different runs")
        finally:
            book.close()
    except (TypeError, ValueError, KeyError, BadZipFile, InvalidFileException) as exc:
        raise OSError("Invalid legacy audit report") from exc


def publish_reports(staging, output_dir, *, verify_inputs=None):
    root = output_dir.resolve()
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        versions = root / GENERATIONS
        versions.mkdir(exist_ok=True)
        if versions.is_symlink():
            raise OSError("Audit generation directory cannot be a symlink")
        current = root / CURRENT
        aliases = [root / name for name in OUTPUT_NAMES]
        legacy = [p for p in aliases if not p.is_symlink() and p.exists()]
        if any(p.is_symlink() and os.readlink(p) != f"{CURRENT}/{p.name}" for p in aliases):
            raise OSError("Report path is already occupied by a foreign symlink")
        if any(not p.is_file() for p in legacy):
            raise OSError("Report path is already occupied by a non-file")
        if current.is_symlink():
            pinned = current_report_directory(root)
            if any(sha256_file(p) != sha256_file(pinned / p.name) for p in legacy):
                raise OSError("Legacy report conflicts with the current generation")
        elif current.exists():
            raise OSError("Audit generation pointer is already occupied")
        elif legacy:
            if len(legacy) != len(OUTPUT_NAMES):
                raise OSError("Legacy audit report is incomplete")
            _verify_legacy(root)
            previous = versions / uuid4().hex
            previous.mkdir()
            for path in legacy:
                shutil.copyfile(path, previous / path.name)
            _seal(previous)
            _sync_directory(versions)
            _link(previous.relative_to(root), current)
            os.fsync(directory)

        _seal(staging)
        if verify_inputs is not None:
            verify_inputs()
        # During migration each alias still exposes the old run, even if the
        # process dies between alias replacements.
        for path in aliases:
            if not path.is_symlink():
                _link(f"{CURRENT}/{path.name}", path)
        generation = versions / uuid4().hex
        staging.rename(generation)
        _sync_directory(versions)
        _link(generation.relative_to(root), current)
        os.fsync(directory)
    finally:
        os.close(directory)
