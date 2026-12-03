"""Download and atomically publish one Hugging Face task-data split.

The command writes only below ``$NANOCHAT_BASE_DIR/task_data``.  Downloads are
streamed into a private staging directory, bound to byte counts and SHA-256 in
``manifest.json``, authenticated as readable Parquet, and then atomically made
visible to the task loader.  Existing caches are never replaced implicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from tasks.common import (
    TASK_DATA_MANIFEST_SCHEMA,
    _stable_file_contract,
    hub_task_data_directory,
    validate_hub_task_data_directory,
)

API_RESPONSE_LIMIT = 10 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_SHARDS = 10_000
_TOKEN_ENV_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Hub dataset id, e.g. cais/mmlu")
    parser.add_argument("--subset", default="default", help="dataset configuration/subset")
    parser.add_argument("--split", default="train", help="dataset split")
    parser.add_argument(
        "--token-env",
        default="HF_TOKEN",
        help="environment variable containing an optional Hub access token",
    )
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing cache only after authenticating and backing it up",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be a finite positive number")
    if not _TOKEN_ENV_RE.fullmatch(args.token_env):
        parser.error("--token-env must be a valid environment variable name")
    return args


def _host_is_allowed(hostname):
    hostname = (hostname or "").lower().rstrip(".")
    return (
        hostname == "huggingface.co"
        or hostname.endswith(".huggingface.co")
        or hostname == "hf.co"
        or hostname.endswith(".hf.co")
    )


def _validate_hub_url(url):
    if not isinstance(url, str) or not url:
        raise ValueError("Hub returned an empty or non-text URL")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Hub returned a malformed download URL") from exc
    if (
        parsed.scheme.lower() != "https"
        or not _host_is_allowed(parsed.hostname)
        or parsed.username is not None
        or parsed.password is not None
        or port not in {None, 443}
        or parsed.fragment
    ):
        raise ValueError("Hub returned a download URL outside the allowed HTTPS hosts")
    return url


def _display_url(url):
    if not isinstance(url, str):
        return str(url)
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _failure_url(exc, requested_url):
    """Return a safe final URL from a failed redirected request when available."""
    candidate = getattr(exc, "url", None)
    if not candidate and hasattr(exc, "geturl"):
        try:
            candidate = exc.geturl()
        except (AttributeError, TypeError, ValueError):
            candidate = None
    try:
        return _validate_hub_url(candidate)
    except ValueError:
        return requested_url


class _HubRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_hub_url(newurl)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            old_origin = urlsplit(req.full_url)
            new_origin = urlsplit(newurl)
            if (old_origin.hostname or "").lower().rstrip(".") != (
                new_origin.hostname or ""
            ).lower().rstrip("."):
                redirected.remove_header("Authorization")
        return redirected


_HTTP_OPENER = build_opener(_HubRedirectHandler())


def _open_request(request, timeout):
    return _HTTP_OPENER.open(request, timeout=timeout)


def _request_headers(token, *, accept, url):
    headers = {
        "Accept": accept,
        "User-Agent": "nanochat-task-data/1",
    }
    # Parquet listings may contain already-resolved CDN URLs.  Those hosts are
    # allowed download targets, but they must never receive Hub credentials.
    hostname = (urlsplit(url).hostname or "").lower().rstrip(".")
    if token and hostname in {"huggingface.co", "hf.co"}:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _open_response(url, *, token, accept, timeout, opener=None):
    _validate_hub_url(url)
    request = Request(
        url,
        headers=_request_headers(token, accept=accept, url=url),
        method="GET",
    )
    open_callable = _open_request if opener is None else opener
    try:
        response = open_callable(request, timeout)
    except HTTPError as exc:
        failed_url = _failure_url(exc, url)
        raise RuntimeError(
            f"Hub HTTP request failed ({exc.code}) for {_display_url(failed_url)}"
        ) from exc
    except (OSError, URLError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        failed_url = _failure_url(exc, url)
        raise RuntimeError(f"Hub request failed for {_display_url(failed_url)}: {reason}") from exc
    final_url = response.geturl() if hasattr(response, "geturl") else url
    try:
        _validate_hub_url(final_url)
        status = getattr(response, "status", None)
        if status is None and hasattr(response, "getcode"):
            status = response.getcode()
        if status is not None and status != 200:
            raise RuntimeError(f"Hub returned unexpected HTTP status {status}")
    except BaseException:
        response.close()
        raise
    return response


def _content_length(response):
    value = response.headers.get("Content-Length") if response.headers is not None else None
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = value.strip()
    if not value:
        return None
    try:
        length = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Hub returned an invalid Content-Length header") from exc
    if length < 0:
        raise RuntimeError("Hub returned a negative Content-Length header")
    return length


def _header(response, name):
    if response is None or response.headers is None:
        return None
    return response.headers.get(name)


def _read_api_payload(response):
    declared = _content_length(response)
    if declared is not None and declared > API_RESPONSE_LIMIT:
        raise RuntimeError("Hub parquet listing exceeds the response-size limit")
    try:
        payload = response.read(API_RESPONSE_LIMIT + 1)
    except OSError as exc:
        raise RuntimeError("Hub parquet listing failed while reading the response") from exc
    if not isinstance(payload, bytes):
        raise RuntimeError("Hub parquet listing returned a non-byte response")
    if len(payload) > API_RESPONSE_LIMIT:
        raise RuntimeError("Hub parquet listing exceeds the response-size limit")
    if declared is not None and len(payload) != declared:
        raise RuntimeError("Hub parquet listing was truncated")
    return payload


def _api_url(repo_id, subset, split):
    repo_path = "/".join(quote(part, safe="") for part in repo_id.split("/"))
    return (
        f"https://huggingface.co/api/datasets/{repo_path}/parquet/"
        f"{quote(subset, safe='')}/{quote(split, safe='')}"
    )


def _fetch_shard_listing(repo_id, subset, split, *, token, timeout, opener=None):
    url = _api_url(repo_id, subset, split)
    response = _open_response(
        url,
        token=token,
        accept="application/json",
        timeout=timeout,
        opener=opener,
    )
    try:
        payload = _read_api_payload(response)
        etag = _header(response, "ETag")
        last_modified = _header(response, "Last-Modified")
    finally:
        response.close()
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Hub parquet listing is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, list) or not decoded:
        raise ValueError("Hub parquet API returned no shards for the requested dataset split")
    if len(decoded) > MAX_SHARDS:
        raise ValueError(f"Hub parquet API returned more than {MAX_SHARDS} shards")
    urls = tuple(_validate_hub_url(item) for item in decoded)
    if len(urls) != len(set(urls)):
        raise ValueError("Hub parquet API returned duplicate shard URLs")
    return {
        "urls": urls,
        "etag": etag,
        "last_modified": last_modified,
    }


def _assert_listing_unchanged(before, after):
    if before != after:
        raise RuntimeError("Hub parquet shard listing changed during download; refusing to publish")


def _download_shard(url, destination, *, token, timeout, opener=None):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"download destination already exists: {destination}")
    partial = destination.with_name(f".{destination.name}.partial")
    if partial.exists() or partial.is_symlink():
        raise FileExistsError(f"download temporary path already exists: {partial}")
    response = _open_response(
        url,
        token=token,
        accept="application/octet-stream",
        timeout=timeout,
        opener=opener,
    )
    digest = hashlib.sha256()
    byte_count = 0
    try:
        declared = _content_length(response)
        with partial.open("xb") as handle:
            while True:
                try:
                    chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                except OSError as exc:
                    raise RuntimeError("Parquet download failed while streaming a shard") from exc
                if not isinstance(chunk, bytes):
                    raise RuntimeError("Parquet download returned non-byte content")
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                byte_count += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if byte_count <= 0:
            raise ValueError("Hub returned an empty Parquet shard")
        if declared is not None and byte_count != declared:
            raise RuntimeError("Parquet download was truncated")
        partial.replace(destination)
        contract, _identity, _payload = _stable_file_contract(destination)
        expected = {
            "filename": destination.name,
            "bytes": byte_count,
            "sha256": digest.hexdigest(),
        }
        if contract != expected:
            raise RuntimeError("downloaded shard changed before local verification")
        return contract
    finally:
        response.close()
        if partial.exists() or partial.is_symlink():
            partial.unlink()


def _write_manifest(staging_dir, contracts):
    manifest_path = staging_dir / "manifest.json"
    temporary_path = staging_dir / ".manifest.json.partial"
    payload = {
        "schema": TASK_DATA_MANIFEST_SCHEMA,
        "files": contracts,
    }
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    with temporary_path.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    temporary_path.replace(manifest_path)


def _validate_cache(path, *, repo_id, subset, split):
    return validate_hub_task_data_directory(
        path,
        repo_id=repo_id,
        subset=subset,
        split=split,
    )


def _unique_sibling(path, label):
    for _attempt in range(100):
        candidate = path.with_name(f".{path.name}.{label}.{os.getpid()}.{time.time_ns()}")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise RuntimeError(f"could not allocate a unique {label} path beside {path}")


def _preflight_target(target, *, overwrite, repo_id, subset, split):
    if target.is_symlink():
        raise ValueError(f"refusing to publish through a symlink task cache: {target}")
    if not target.exists():
        return None
    if not target.is_dir():
        raise FileExistsError(f"task cache path is not a directory: {target}")
    if not overwrite:
        raise FileExistsError(f"task cache already exists: {target}; pass --overwrite")
    try:
        return _validate_cache(target, repo_id=repo_id, subset=subset, split=split)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"refusing to overwrite an unauthenticated task cache: {target}") from exc


def _publish(staging, target, *, overwrite, repo_id, subset, split):
    staged_identity = _validate_cache(
        staging,
        repo_id=repo_id,
        subset=subset,
        split=split,
    )
    if target.is_symlink():
        raise ValueError(f"refusing to replace a symlink task cache: {target}")
    if not target.exists():
        staging.replace(target)
        try:
            live_identity = _validate_cache(
                target,
                repo_id=repo_id,
                subset=subset,
                split=split,
            )
            if live_identity != staged_identity:
                raise RuntimeError("published task cache identity differs from staging")
        except BaseException as exc:
            failed = _unique_sibling(target, "failed")
            if target.exists() or target.is_symlink():
                target.replace(failed)
            raise RuntimeError(
                f"published task cache failed final authentication; preserved at {failed}"
            ) from exc
        return staged_identity
    if not target.is_dir():
        raise FileExistsError(f"task cache path is not a directory: {target}")
    if not overwrite:
        raise FileExistsError(f"task cache already exists: {target}; pass --overwrite")
    try:
        existing_identity = _validate_cache(
            target,
            repo_id=repo_id,
            subset=subset,
            split=split,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"refusing to overwrite an unauthenticated task cache: {target}") from exc

    backup = _unique_sibling(target, "backup")
    target.replace(backup)
    try:
        moved_identity = _validate_cache(
            backup,
            repo_id=repo_id,
            subset=subset,
            split=split,
        )
        if moved_identity != existing_identity:
            raise RuntimeError("existing task cache changed before backup authentication")
        staging.replace(target)
    except BaseException as publish_error:
        conflict = None
        try:
            if target.exists() or target.is_symlink():
                conflict = _unique_sibling(target, "failed")
                target.replace(conflict)
            backup.replace(target)
        except BaseException as rollback_error:
            raise RuntimeError(
                "task cache publish failed and rollback failed; "
                f"the previous cache remains at {backup}"
            ) from rollback_error
        if conflict is not None:
            raise RuntimeError(
                "task cache publish raced with another writer; previous cache was restored and "
                f"the conflicting path was preserved at {conflict}"
            ) from publish_error
        raise

    try:
        live_identity = _validate_cache(
            target,
            repo_id=repo_id,
            subset=subset,
            split=split,
        )
        if live_identity != staged_identity:
            raise RuntimeError("published task cache identity differs from staging")
    except BaseException as validation_error:
        failed = _unique_sibling(target, "failed")
        try:
            target.replace(failed)
            backup.replace(target)
        except BaseException as rollback_error:
            raise RuntimeError(
                "new task cache failed authentication and rollback failed; "
                f"previous cache remains at {backup}"
            ) from rollback_error
        raise RuntimeError(
            "new task cache failed final authentication; previous cache was restored and "
            f"the failed candidate was preserved at {failed}"
        ) from validation_error

    try:
        final_backup_identity = _validate_cache(
            backup,
            repo_id=repo_id,
            subset=subset,
            split=split,
        )
        if final_backup_identity != existing_identity:
            raise RuntimeError("backup identity changed after publication")
        shutil.rmtree(backup)
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"warning: publish succeeded but authenticated backup cleanup was skipped: "
            f"{backup}: {exc}",
            file=sys.stderr,
        )
    return staged_identity


def prepare_task_data(args, *, opener=None):
    target = hub_task_data_directory(args.repo_id, args.subset, args.split)
    _preflight_target(
        target,
        overwrite=args.overwrite,
        repo_id=args.repo_id,
        subset=args.subset,
        split=args.split,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    if hub_task_data_directory(args.repo_id, args.subset, args.split) != target:
        raise RuntimeError("task cache path changed while creating parent directories")

    token = os.environ.get(args.token_env)
    listing_before = _fetch_shard_listing(
        args.repo_id,
        args.subset,
        args.split,
        token=token,
        timeout=args.timeout_seconds,
        opener=opener,
    )
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging.", dir=target.parent))
    published = False
    try:
        width = max(5, len(str(len(listing_before["urls"]) - 1)))
        contracts = []
        for index, url in enumerate(listing_before["urls"]):
            destination = staging / f"part-{index:0{width}d}.parquet"
            contracts.append(
                _download_shard(
                    url,
                    destination,
                    token=token,
                    timeout=args.timeout_seconds,
                    opener=opener,
                )
            )
        listing_after = _fetch_shard_listing(
            args.repo_id,
            args.subset,
            args.split,
            token=token,
            timeout=args.timeout_seconds,
            opener=opener,
        )
        _assert_listing_unchanged(listing_before, listing_after)
        _write_manifest(staging, contracts)
        identity = _publish(
            staging,
            target,
            overwrite=args.overwrite,
            repo_id=args.repo_id,
            subset=args.subset,
            split=args.split,
        )
        published = True
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)
    return target, identity


def main(argv=None):
    args = parse_args(argv)
    target, identity = prepare_task_data(args)
    print(
        json.dumps(
            {
                "output_dir": str(target),
                "repo_id": args.repo_id,
                "subset": args.subset,
                "split": args.split,
                "shards": len(identity["shards"]),
                "rows": identity["rows"],
                "fingerprint": identity["fingerprint"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
