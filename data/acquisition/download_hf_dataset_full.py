#!/usr/bin/env python3
"""Download all specified files from a Hugging Face dataset repository.

Features:
- Uses HF REST APIs to discover files.
- Verifies LFS-backed files with their published SHA256 digest.
- Checks whether the selected remote files are complete locally.
- Supports parallel downloads.
- Resumes interrupted downloads from .partial files when the server supports
  HTTP Range requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError

from nanochat.report_artifacts import atomic_write_json, validate_output_target

DEFAULT_HUB_HOST = "https://huggingface.co"
FULL_MANIFEST = ".download-manifest.json"
DEFAULT_USER_AGENT = "nanochat-dataset-downloader/1.0"


def _url_origin(url):
    """Return a normalized HTTP origin for redirect credential checks."""
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid redirect URL: {url!r}") from exc
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if scheme not in {"http", "https"} or not hostname:
        raise ValueError("redirect URL must use http or https and include a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("redirect URL must not contain embedded credentials")
    if port is None:
        port = 443 if scheme == "https" else 80
    if not 1 <= port <= 65535:
        raise ValueError("redirect URL port must be in [1, 65535]")
    return scheme, hostname, port


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Keep bearer credentials on-origin and reject HTTPS downgrades."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old_origin = _url_origin(req.full_url)
        new_origin = _url_origin(newurl)
        if old_origin[0] == "https" and new_origin[0] != "https":
            raise ValueError("refusing to redirect an HTTPS download to plaintext HTTP")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and req.get_method() == "HEAD":
            redirected.method = "HEAD"
        if redirected is not None and old_origin != new_origin:
            redirected.remove_header("Authorization")
        return redirected


_HTTP_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id", required=True, help="HF dataset id, e.g. BAAI/CCI3-HQ"
    )
    parser.add_argument("--revision", default="main", help="Dataset branch, tag, or commit SHA")
    parser.add_argument(
        "--token-env", default="HF_TOKEN", help="Environment variable storing HF access token"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for downloaded files",
    )
    parser.add_argument(
        "--hub-host",
        default=os.environ.get("HF_MIRROR_HOST", DEFAULT_HUB_HOST),
        help="Dataset Hub host, e.g. https://huggingface.co or a mirror",
    )
    parser.add_argument(
        "--pattern",
        default=r"^data/part_\d+\.jsonl$",
        help="Only download sibling paths matching this regex",
    )
    parser.add_argument(
        "--indices",
        default="",
        help=(
            "Optional comma-separated numeric shard indices or ranges to download, "
            "for example '42,414,557-561'. Applied after --pattern."
        ),
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check local completeness for the selected targets; do not download.",
    )
    parser.add_argument(
        "--check-json",
        default="",
        help="Optional path to write the --check-only completeness report as JSON.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel download workers")
    parser.add_argument("--timeout", type=float, default=120.0, help="Download timeout in seconds")
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Optional debug limit. 0 means no limit.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start index in the sorted target file list (0-based).",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        default=0,
        help="Exclusive end index in sorted target list. 0 means no end limit.",
    )
    return parser.parse_args(argv)


def _parse_indices(value):
    if not value:
        return None
    indices = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"invalid descending index range: {part!r}")
            indices.update(range(start, end + 1))
        else:
            indices.add(int(part))
    if not indices:
        raise ValueError("--indices did not contain any shard indices")
    return indices


def _shard_index(rel_path):
    match = re.search(r"part_(\d+)\.(?:jsonl|parquet)$", rel_path)
    if match is None:
        return None
    return int(match.group(1))


def _headers(token, extra=None):
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


def _validate_token_transport(hub_host, token):
    """Send Hub credentials only to the official HTTPS origin."""
    if token and _url_origin(hub_host) != _url_origin(DEFAULT_HUB_HOST):
        raise ValueError("Hub bearer tokens may only be sent to https://huggingface.co")


def _open_url(url, headers, timeout, method="GET"):
    request = urllib.request.Request(url, headers=headers, method=method)
    return _HTTP_OPENER.open(request, timeout=timeout)


def _build_hub_urls(repo_id, hub_host, revision="main"):
    if not isinstance(hub_host, str) or not hub_host.strip():
        raise ValueError("--hub-host must be a non-empty URL")
    try:
        parsed = urllib.parse.urlsplit(hub_host.strip())
        parsed_port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid --hub-host URL: {hub_host!r}") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("--hub-host must use http or https and include a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("--hub-host must not contain embedded credentials")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError("--hub-host must not contain a path, query, or fragment")
    if parsed_port is not None and not 1 <= parsed_port <= 65535:
        raise ValueError("--hub-host port must be in [1, 65535]")
    quoted_repo = urllib.parse.quote(repo_id)
    host = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
    api_base = f"{host}/api/datasets/{quoted_repo}"
    resolve_base = f"{host}/datasets/{quoted_repo}/resolve/{urllib.parse.quote(revision, safe='')}/{{path}}"
    return api_base, resolve_base


def _fetch_dataset_info(repo_id, headers, timeout, hub_host, revision="main"):
    api_base, _ = _build_hub_urls(repo_id, hub_host)
    # ``blobs=true`` asks the Hub to include LFS size and SHA256 metadata.
    url = f"{api_base}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    with _open_url(url, headers, timeout=timeout, method="GET") as response:
        return json.load(response)


def _remote_size_for_download(url, headers, timeout):
    try:
        with _open_url(url, headers, timeout=timeout, method="HEAD") as response:
            content_length = response.headers.get("Content-Length")
        size = int(content_length) if content_length else None
        return size if size is not None and size >= 0 else None
    except (OSError, ValueError):
        return None


def _remote_path_parts(rel_path):
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError("remote file path must be a non-empty string")
    if "\\" in rel_path or "\x00" in rel_path:
        raise ValueError(f"unsafe remote file path: {rel_path!r}")
    parts = rel_path.split("/")
    if rel_path.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe remote file path: {rel_path!r}")
    return tuple(parts)


def _safe_output_path(output_root, rel_path):
    parts = _remote_path_parts(rel_path)

    root = Path(output_root).resolve()
    target = root.joinpath(*parts)
    current = root
    for part in parts:
        current /= part
        if current.is_symlink():
            raise ValueError(
                f"remote file path traverses a symbolic link: {rel_path!r}"
            )
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"remote file path escapes output directory: {rel_path!r}") from exc
    return target


def _normalize_lfs_sha256(value, rel_path):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"invalid LFS SHA256 for {rel_path!r}")
    digest = value.removeprefix("sha256:").lower()
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"invalid LFS SHA256 for {rel_path!r}: {value!r}")
    return digest


def _collect_target_records(dataset_info, pattern_text, file_filter=None):
    pattern = re.compile(pattern_text)
    siblings = dataset_info.get("siblings", [])
    if not isinstance(siblings, list):
        raise ValueError("dataset metadata field 'siblings' must be a list")
    records = []
    for item in siblings:
        if not isinstance(item, dict):
            continue
        path = item.get("rfilename", "")
        if not isinstance(path, str):
            continue
        if pattern.search(path) and (file_filter is None or file_filter(path, item.get("size"))):
            # Validate every selected path before it can reach any filesystem
            # operation. This also rejects a malicious or malformed Hub listing.
            _remote_path_parts(path)
            lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
            size = item.get("size")
            if size is None:
                size = lfs.get("size")
            sha256 = _normalize_lfs_sha256(
                lfs.get("sha256", lfs.get("oid")),
                path,
            )
            blob_id = item.get("blobId")
            git_blob_sha1 = (
                blob_id.lower()
                if not lfs and isinstance(blob_id, str) and re.fullmatch(r"[0-9a-fA-F]{40}", blob_id)
                else None
            )
            records.append(
                {
                    "path": path,
                    "size": size if type(size) is int and size >= 0 else None,
                    "sha256": sha256,
                    "git_blob_sha1": git_blob_sha1,
                }
            )
    return records


def _select_target_records(records, requested_indices):
    if requested_indices is None:
        return sorted(records, key=lambda record: record["path"])
    indexed_targets = {}
    for record in records:
        index = _shard_index(record["path"])
        if index is None:
            continue
        if index in indexed_targets:
            raise ValueError(
                "requested shard index is ambiguous across remote paths: "
                f"{index} -> {indexed_targets[index]['path']!r}, {record['path']!r}"
            )
        indexed_targets[index] = record
    missing_indices = sorted(requested_indices - set(indexed_targets))
    if missing_indices:
        raise ValueError(
            "requested shard indices are absent from the remote file listing: "
            + ",".join(str(index) for index in missing_indices)
        )
    return [indexed_targets[index] for index in sorted(requested_indices)]


def _partial_output_path(target):
    target = Path(target)
    partial = target.with_suffix(".partial")
    if partial == target:
        raise ValueError(f"download target uses the reserved .partial suffix: {target}")
    return partial


def _validate_unique_download_paths(output_root, records, report_path=None):
    """Reject collisions among data, partial files and report paths."""
    paths = {}

    def add(path, description):
        if path in paths:
            raise ValueError(f"{description} conflicts with {paths[path]}: {path}")
        paths[path] = description

    for record in records:
        target = _safe_output_path(output_root, record["path"])
        add(target, "download target")
        add(_partial_output_path(target), "partial download")
    if report_path:
        add(Path(report_path).resolve(), "check report")
    for path in paths:
        for parent in path.parents:
            if parent in paths:
                raise ValueError(f"path conflict: {parent} is a parent of {path}")


def _file_digest(path, *, git_blob=False):
    digest = hashlib.sha1(usedforsecurity=False) if git_blob else hashlib.sha256()
    with Path(path).open("rb") as handle:
        if git_blob:
            digest.update(f"blob {os.fstat(handle.fileno()).st_size}\0".encode("ascii"))
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _need_download(
    path: Path,
    expected_size: int | None,
    expected_sha256: str | None = None,
    git_blob_sha1: str | None = None,
) -> bool:
    if not path.exists() or not path.is_file():
        return True
    if expected_size is None and expected_sha256 is None and git_blob_sha1 is None:
        return True
    if expected_size is not None and path.stat().st_size != expected_size:
        return True
    if expected_sha256 is not None:
        return _file_digest(path) != expected_sha256
    return git_blob_sha1 is not None and _file_digest(path, git_blob=True) != git_blob_sha1


def _local_completeness_report(output_root, records, *, already_checked=False):
    missing = []
    size_mismatch = []
    hash_mismatch = []
    complete = []
    unverified = []
    partial = []
    total_expected_bytes = 0
    total_local_bytes = 0
    hash_verified_count = 0
    for record in records:
        rel_path = record["path"]
        expected_size = record.get("size")
        expected_sha256 = record.get("sha256")
        git_blob_sha1 = record.get("git_blob_sha1")
        target = _safe_output_path(output_root, rel_path)
        partial_path = _partial_output_path(target)
        if partial_path.is_symlink():
            raise ValueError(f"partial download path must not be a symbolic link: {partial_path}")
        if isinstance(expected_size, int):
            total_expected_bytes += expected_size
        if partial_path.exists():
            partial.append(
                {
                    "path": rel_path,
                    "partial_path": str(partial_path),
                    "bytes": partial_path.stat().st_size,
                    "expected_bytes": expected_size,
                }
            )
        if not target.exists() or not target.is_file():
            missing.append({"path": rel_path, "expected_bytes": expected_size})
            continue
        local_size = target.stat().st_size
        total_local_bytes += local_size
        if expected_size is not None and local_size != expected_size:
            size_mismatch.append(
                {
                    "path": rel_path,
                    "bytes": local_size,
                    "expected_bytes": expected_size,
                }
            )
            continue
        if expected_sha256 is not None:
            actual_sha256 = expected_sha256 if already_checked else _file_digest(target)
            hash_verified_count += 1
            if actual_sha256 != expected_sha256:
                hash_mismatch.append(
                    {
                        "path": rel_path,
                        "sha256": actual_sha256,
                        "expected_sha256": expected_sha256,
                    }
                )
                continue
        if git_blob_sha1 is not None:
            actual_blob = git_blob_sha1 if already_checked else _file_digest(target, git_blob=True)
            hash_verified_count += 1
            if actual_blob != git_blob_sha1:
                hash_mismatch.append(
                    {"path": rel_path, "git_blob_sha1": actual_blob,
                     "expected_git_blob_sha1": git_blob_sha1}
                )
                continue
        if expected_size is None and expected_sha256 is None and git_blob_sha1 is None:
            unverified.append({"path": rel_path, "bytes": local_size})
            continue
        complete.append(
            {
                "path": rel_path,
                "bytes": local_size,
                "expected_bytes": expected_size,
                "sha256": expected_sha256,
                "git_blob_sha1": git_blob_sha1,
            }
        )
    return {
        "complete": bool(records)
        and not missing
        and not size_mismatch
        and not hash_mismatch
        and not partial
        and not unverified,
        "targets": len(records),
        "complete_count": len(complete),
        "missing_count": len(missing),
        "size_mismatch_count": len(size_mismatch),
        "hash_mismatch_count": len(hash_mismatch),
        "hash_verified_count": hash_verified_count,
        "partial_count": len(partial),
        "unverified_count": len(unverified),
        "unverified": unverified,
        "verified_files": complete,
        "total_expected_bytes": total_expected_bytes,
        "total_local_bytes": total_local_bytes,
        "missing": missing,
        "size_mismatch": size_mismatch,
        "hash_mismatch": hash_mismatch,
        "partial": partial,
    }


def _write_json_report(path, report):
    atomic_write_json(path, report, pretty=True)


def _print_check_report(report):
    print(
        "check: "
        f"complete={report['complete']} targets={report['targets']} "
        f"complete_count={report['complete_count']} "
        f"missing={report['missing_count']} "
        f"size_mismatch={report['size_mismatch_count']} "
        f"hash_mismatch={report['hash_mismatch_count']} "
        f"partial={report['partial_count']} unverified={report['unverified_count']}"
    )
    if report["complete"]:
        print("已经全部下载完毕。")
    if report["missing"]:
        print("missing_paths=" + ",".join(item["path"] for item in report["missing"][:100]))
    if report["size_mismatch"]:
        print(
            "size_mismatch_paths="
            + ",".join(item["path"] for item in report["size_mismatch"][:100])
        )
    if report["hash_mismatch"]:
        print(
            "hash_mismatch_paths="
            + ",".join(item["path"] for item in report["hash_mismatch"][:100])
        )
    if report["partial"]:
        print("partial_paths=" + ",".join(item["path"] for item in report["partial"][:100]))


def _download_source(resolve_base, rel_path):
    return resolve_base.format(path=urllib.parse.quote(rel_path)) + "?download=1"


class _InterruptedDownload(OSError):
    pass


def _retry(operation):
    for attempt in range(5):
        try:
            return operation()
        except (URLError, TimeoutError, ConnectionError, HTTPException, _InterruptedDownload) as exc:
            retry_after = None
            if isinstance(exc, HTTPError):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
            if attempt == 4:
                raise
            delay = 2 ** attempt + random.uniform(0, 1)
            if retry_after:
                try:
                    seconds = (
                        int(retry_after) if retry_after.isdecimal()
                        else parsedate_to_datetime(retry_after).timestamp() - time.time()
                    )
                    delay = max(delay, min(seconds, 120))
                except (ValueError, OverflowError):
                    pass
            time.sleep(delay)


@contextmanager
def _locked_output(output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import msvcrt

        with (output_root / ".download.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    directory = os.open(output_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield
    finally:
        os.close(directory)


def _download_one(record, output_root, headers, timeout, resolve_base):
    rel_path = record["path"]
    source = _download_source(resolve_base, rel_path)
    target = _safe_output_path(output_root, rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    expected_size = record.get("size")
    expected_sha256 = record.get("sha256")
    git_blob_sha1 = record.get("git_blob_sha1")
    authenticated = expected_sha256 is not None or git_blob_sha1 is not None
    temp = _partial_output_path(target)
    if temp.is_symlink():
        raise ValueError(f"partial download path must not be a symbolic link: {temp}")
    if authenticated and not _need_download(target, expected_size, expected_sha256, git_blob_sha1):
        temp.unlink(missing_ok=True)
        return rel_path, "skip"

    resume_from = 0
    if temp.exists() and authenticated:
        resume_from = temp.stat().st_size
        if expected_size is not None and resume_from >= expected_size:
            if resume_from == expected_size and not _need_download(
                temp, expected_size, expected_sha256, git_blob_sha1,
            ):
                temp.replace(target)
                return rel_path, "resumed"
            temp.unlink()
            resume_from = 0

    request_headers = headers
    mode = "wb"
    status = "done"
    if resume_from > 0:
        request_headers = {**headers, "Range": f"bytes={resume_from}-"}
        mode = "ab"
        status = "resumed"
    digest = hashlib.sha256() if expected_sha256 is not None else None
    try:
        response = _open_url(source, request_headers, timeout=timeout, method="GET")
    except (URLError, TimeoutError) as exc:
        if isinstance(exc, HTTPError) and (
            exc.code < 500 or (exc.headers and exc.headers.get("Retry-After"))
        ):
            raise
        if isinstance(exc, HTTPError):
            exc.close()
        # Both URLs resolve the same pinned file. A CDN may cache a stale redirect
        # for the forced-attachment URL independently of the inline URL.
        inline_source = resolve_base.format(path=urllib.parse.quote(rel_path))
        response = _open_url(inline_source, request_headers, timeout=timeout, method="GET")
    with response:
        content_length = response.headers.get("Content-Length")
        response_size = int(content_length) if content_length is not None else None
        if response_size is not None and response_size < 0:
            raise RuntimeError(f"Invalid Content-Length for {rel_path}")
        if resume_from and response.status == 200:
            # Some servers ignore Range. Use their full response from byte zero.
            resume_from, mode, status = 0, "wb", "done"
        if resume_from:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            valid_range = response.status == 206 and match is not None
            if valid_range:
                start, end, total = map(int, match.groups())
                valid_range = (
                    start == resume_from <= end == total - 1
                    and (expected_size is None or total == expected_size)
                    and (response_size is None or response_size == total - resume_from)
                )
            if not valid_range:
                raise RuntimeError(f"Invalid resume Content-Range for {rel_path}: HTTP {response.status}")
            expected_size = total
        else:
            if response.status != 200:
                raise RuntimeError(f"Expected full response for {rel_path}: HTTP {response.status}")
            if expected_size is None:
                expected_size = response_size
            elif response_size is not None and response_size != expected_size:
                raise RuntimeError(f"Size mismatch for {rel_path}: {response_size} != {expected_size}")
        if expected_size is None and digest is None and git_blob_sha1 is None:
            raise RuntimeError(f"Cannot verify download size or hash for {rel_path}")
        git_digest = None
        if git_blob_sha1 is not None and expected_size is not None:
            git_digest = hashlib.sha1(usedforsecurity=False)
            git_digest.update(f"blob {expected_size}\0".encode("ascii"))
        digests = [hasher for hasher in (digest, git_digest) if hasher is not None]
        if resume_from and digests:
            with temp.open("rb") as existing:
                for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                    for hasher in digests:
                        hasher.update(chunk)

        downloaded = resume_from
        with temp.open(mode) as f:
            while True:
                try:
                    chunk = response.read(1024 * 1024)
                except (OSError, HTTPException) as exc:
                    raise _InterruptedDownload(str(exc)) from exc
                if not chunk:
                    break
                f.write(chunk)
                for hasher in digests:
                    hasher.update(chunk)
                downloaded += len(chunk)

    if expected_size is not None and downloaded < expected_size:
        raise _InterruptedDownload(f"Size mismatch for {rel_path}: {downloaded} != {expected_size}")
    if expected_size is not None and downloaded > expected_size:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {rel_path}: {downloaded} != {expected_size}")
    if digest is not None:
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            temp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 mismatch for {rel_path}: {actual_sha256} != {expected_sha256}"
            )
    if git_blob_sha1 is not None:
        actual_blob = git_digest.hexdigest() if git_digest is not None else _file_digest(temp, git_blob=True)
        if actual_blob != git_blob_sha1:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f"Git blob hash mismatch for {rel_path}")

    temp.replace(target)
    if record.get("size") is None:
        record["size"] = expected_size
    return rel_path, status


def main(argv=None):
    args = parse_args(argv)
    return run_download(args, os.environ.get(args.token_env, ""))


def run_download(args, token, *, file_filter=None, source_pattern=None):
    token = (token or "").strip()
    try:
        _validate_token_transport(args.hub_host, token)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    output_root = Path(args.output_dir).resolve()
    try:
        with _locked_output(output_root):
            return _run_locked(args, output_root, _headers(token), file_filter, source_pattern)
    except (OSError, HTTPException, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _run_locked(args, output_root, headers, file_filter, source_pattern):
    print(f"output_dir={output_root}")

    try:
        info = _retry(lambda: _fetch_dataset_info(
            args.repo_id, headers, args.timeout, args.hub_host, args.revision
        ))
        revision = info.get("sha") if isinstance(info, dict) else None
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
            raise ValueError("dataset metadata did not provide a valid commit SHA")
        if re.fullmatch(r"[0-9a-fA-F]{40}", args.revision) and revision.lower() != args.revision.lower():
            raise ValueError("dataset metadata returned a different commit SHA")
        _, resolve_base = _build_hub_urls(args.repo_id, args.hub_host, revision)
        records = sorted(
            _collect_target_records(info, args.pattern, file_filter),
            key=lambda record: record["path"],
        )
        requested_indices = _parse_indices(args.indices)
        records = _select_target_records(records, requested_indices)
    except (OSError, re.error, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    start = max(args.start_index, 0)
    end = args.end_index if args.end_index > 0 else len(records)
    records = records[start:end]
    if args.max_files > 0:
        records = records[: args.max_files]
    if not records:
        print(
            "no remote files matched the requested pattern and selection; refusing empty success",
            file=sys.stderr,
        )
        return 2
    report_path = args.check_json if args.check_only else output_root / FULL_MANIFEST
    _validate_unique_download_paths(output_root, records, report_path)
    if report_path:
        validate_output_target(report_path, overwrite=not args.check_only)
    selection = {
        "pattern": args.pattern, "indices": args.indices, "start_index": args.start_index,
        "end_index": args.end_index, "max_files": args.max_files,
    }
    if source_pattern is not None:
        selection["workbook_source_pattern"] = source_pattern
    provenance = {
        "repo_id": args.repo_id, "requested_revision": args.revision,
        "revision": revision, "selection": selection,
    }
    print(f"repo={args.repo_id} revision={revision} targets={len(records)} pattern={args.pattern}")

    if args.check_only:
        for record in records:
            if record["size"] is None and record["sha256"] is None and record["git_blob_sha1"] is None:
                source = _download_source(resolve_base, record["path"])
                record["size"] = _remote_size_for_download(source, headers, args.timeout)
        report = _local_completeness_report(output_root, records)
        report.update(provenance)
        _print_check_report(report)
        if args.check_json:
            _write_json_report(args.check_json, report)
            print(f"check_report={Path(args.check_json).resolve()}")
        return 0 if report["complete"] else 1

    report_path.unlink(missing_ok=True)
    statuses = {}
    started = time.monotonic()
    done_count = 0
    resumed_count = 0
    skip_count = 0
    fail_count = 0
    processed_count = 0

    def download(record):
        return _retry(lambda: _download_one(record, output_root, headers, args.timeout, resolve_base))

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        future_to_rel = {ex.submit(download, record): record["path"] for record in records}

        for fut in as_completed(future_to_rel):
            rel_path = future_to_rel[fut]
            try:
                _, status = fut.result()
            except Exception as e:
                fail_count += 1
                processed_count += 1
                print(f"failed: {rel_path} -> {e}")
                continue
            statuses[rel_path] = status
            if status == "skip":
                skip_count += 1
            elif status == "resumed":
                resumed_count += 1
            else:
                done_count += 1
            processed_count += 1
            if processed_count % 20 == 0:
                print(
                    f"fresh_downloaded {done_count}, resumed {resumed_count}, "
                    f"skipped {skip_count}, failed {fail_count}, latest={rel_path}"
                )

    total = len(records)
    print(
        f"finished: fresh_downloaded={done_count}, resumed={resumed_count}, "
        f"skipped={skip_count}, failed={fail_count}, total={total}"
    )
    if fail_count:
        return 1
    report = _local_completeness_report(output_root, records, already_checked=True)
    report.update(provenance, elapsed_seconds=round(time.monotonic() - started, 3))
    for item in report["verified_files"]:
        item["download_status"] = statuses[item["path"]]
        item["upstream_hash_verified"] = bool(item["sha256"] or item["git_blob_sha1"])
    _write_json_report(report_path, report)
    print(f"download_manifest={report_path}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
