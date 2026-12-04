"""Bind a downloader check report to the files and splits actually profiled."""

from fnmatch import fnmatchcase
from pathlib import Path
import re

from nanochat.fingerprints import strict_json_loads

DOWNLOAD_STATES = ("verified_files", "missing", "size_mismatch", "hash_mismatch", "unverified", "partial")


def load_download_sources(report_path, root, split_specs):
    report = strict_json_loads(report_path.read_bytes(), source=report_path)
    if (not isinstance(report, dict) or not isinstance(report.get("repo_id"), str)
            or not report["repo_id"] or not re.fullmatch(r"[0-9a-fA-F]{40}", str(report.get("revision")))):
        raise ValueError("download report must identify a Hub repository and resolved commit")
    patterns = []
    for spec in split_specs:
        name, separator, pattern = spec.partition("=")
        if not separator or not name.strip() or not pattern:
            raise ValueError("--split expects NAME=GLOB")
        patterns.append((name, pattern))
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("--download-root must be a directory")
    inventory = {}
    for state in DOWNLOAD_STATES:
        for record in report.get(state, []):
            remote = record["path"]
            if ("\\" in remote or any(part in ("", ".", "..") for part in remote.split("/"))
                    or ":" in remote):
                raise ValueError(f"invalid Hub shard path: {remote}")
            if remote in inventory:
                # The downloader can report a final file and a stale temporary
                # file for the same target. The final file status takes priority.
                if state == "partial":
                    continue
                raise ValueError(f"duplicate shard in download report: {remote}")
            matches = {name for name, pattern in patterns if fnmatchcase(remote, pattern)}
            if len(matches) > 1:
                raise ValueError(f"shard matches multiple splits: {remote}")
            if matches:
                split = next(iter(matches))
                path = (root / remote).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"shard resolves outside download root: {remote}")
                inventory[remote] = {
                    "split": split, "shard": remote, "download_status": state,
                    "path": str(path), "bytes": record.get("bytes"),
                    "expected_bytes": record.get("expected_bytes"), "sha256": record.get("sha256"),
                    "git_blob_sha1": record.get("git_blob_sha1"),
                }
    if not inventory:
        raise ValueError("no download report targets match the split patterns")
    return {
        "repo_id": report["repo_id"], "revision": report["revision"],
        "requested_revision": report.get("requested_revision"),
        "selection": report.get("selection"), "check_report": str(report_path.resolve()),
        "scope": "targets listed in the check report and matched by explicit split patterns",
        "declared_splits": list(dict.fromkeys(name for name, _ in patterns)),
        "split_patterns": split_specs, "shards": list(inventory.values()),
    }
