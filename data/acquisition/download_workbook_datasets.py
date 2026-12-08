"""Acquire and verify dataset sources listed in the Chinese dataset workbook."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit

from data.acquisition import download_hf_dataset_full as hub

CATALOG = Path(__file__).with_name("workbook_datasets.json")
DATA_FILES = re.compile(
    r"\.(?:parquet|jsonl?|ndjson|csv|tsv|txt|arrow|zip|gz|bz2|xz|zst|"
    r"tgz|pdf|epub|tar|7z|xml|cnxml|wav|flac|mp3|m4a)$", re.I
)
NON_DATA = re.compile(
    r"(?:^|/)(?:\.[^/]+|docs?|examples?|logs?|checkpoints?|dummy|pictures|"
    r"onmt|templates?|config|results)(?:/|$)|"
    r"(?:^|/)(?:readme|copying|requirements|package|schema|config|dataset_infos?|"
    r"metadata|meta|info|citation|vocab|label_mappings)(?:[._-]|$)|"
    r"license|许可协议", re.I
)
MAX_SAMPLE_BYTES = 2 * 1024 * 1024
FULL_MANIFEST = hub.FULL_MANIFEST


class RemoteFile(NamedTuple):
    path: str
    size: int | None
    url: str
    sha256: str | None = None
    git_blob_sha1: str | None = None


def modelscope_files(endpoint, revision, timeout, *, full):
    files = {}
    page = 1
    page_size = 500
    while True:
        params = {"Revision": revision, "Recursive": "true", "Root": ""}
        if full:
            params.update(PageSize=page_size, PageNumber=page)
        url = f"{endpoint}/tree?{urlencode(params)}"
        with hub._open_url(url, hub._headers(None), timeout) as response:
            info = json.load(response)
        if info.get("Code") != 200 or not info.get("Data"):
            raise ValueError(f"ModelScope file listing failed: {info.get('Message', 'no file list')}")
        data = info["Data"]
        batch = data["Files"]
        total = data.get("TotalCount")
        previous_count = len(files)
        files.update((item["Path"], item) for item in batch)
        if not full or (isinstance(total, int) and len(files) >= total):
            break
        if total is None and len(batch) < page_size:
            break
        if len(files) == previous_count:
            raise ValueError("ModelScope listing stopped before all files were returned")
        page += 1
    return [
        RemoteFile(
            item["Path"], item.get("Size"),
            f"{endpoint}?{urlencode({'Revision': revision, 'FilePath': item['Path']})}",
            hub._normalize_lfs_sha256(
                item.get("Sha256") or item.get("sha256") or None, item["Path"],
            ) if full else None,
        )
        for item in files.values() if item["Type"] == "blob"
    ]


def source_files(source, timeout, hf_token, *, full=False):
    kind, repo = source["kind"], source["id"]
    revision = source.get("revision", {"gh": "HEAD", "ms": "master"}.get(kind, "main"))
    if kind == "url":
        parsed = urlsplit(repo)
        if parsed.scheme != "https" or parsed.username or parsed.password:
            raise ValueError("direct downloads require an HTTPS URL without credentials")
        name = Path(parsed.path).name
        sha256 = hub._normalize_lfs_sha256(source.get("sha256"), name) if full else None
        return None, [RemoteFile(name, None, repo, sha256)]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("invalid repository ID")
    if kind == "hf":
        host = os.environ.get("HF_MIRROR_HOST", hub.DEFAULT_HUB_HOST)
        hub._validate_token_transport(host, hf_token)
        info = hub._fetch_dataset_info(
            repo, hub._headers(hf_token), timeout, host, revision
        )
        revision = info.get("sha", revision)
        _, resolve = hub._build_hub_urls(repo, host, revision)
        files = [
            RemoteFile(item["rfilename"], item.get("size"), resolve.format(path=quote(item["rfilename"])))
            for item in info.get("siblings", [])
        ]
    elif kind == "gh":
        if full and not re.fullmatch(r"[0-9a-f]{40}", revision, re.I):
            commit_url = f"https://api.github.com/repos/{repo}/commits/{quote(revision, safe='')}"
            with hub._open_url(commit_url, hub._headers(None), timeout) as response:
                revision = json.load(response)["sha"]
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("GitHub returned an invalid commit SHA")
        url = f"https://api.github.com/repos/{repo}/git/trees/{quote(revision, safe='')}?recursive=1"
        with hub._open_url(url, hub._headers(None, {"Accept-Encoding": "gzip"}), timeout) as response:
            if response.headers.get("Content-Encoding") == "gzip":
                info = json.loads(gzip.decompress(response.read()))
            else:
                info = json.load(response)
        if info.get("truncated"):
            raise ValueError("GitHub returned a truncated file tree; provide a data-only source")
        files = [
            RemoteFile(
                item["path"], item.get("size"),
                f"https://raw.githubusercontent.com/{repo}/{quote(revision, safe='')}/{quote(item['path'])}",
                git_blob_sha1=item["sha"] if full else None,
            )
            for item in info["tree"]
            if item["type"] == "blob" and item.get("mode") != "120000"
        ]
    elif kind == "ms":
        endpoint = f"https://modelscope.cn/api/v1/datasets/{repo}/repo"
        files = modelscope_files(endpoint, revision, timeout, full=full)
    else:
        raise ValueError(f"unknown source type: {kind}")

    accepts_file = _file_filter(source)
    files = [file for file in files if accepts_file(file.path, file.size)]
    if not files:
        raise ValueError("no matching data files found")
    return revision, files


def _file_filter(source):
    pattern = re.compile(source.get("pattern", ""), re.I)

    def accepts_file(path, size):
        return bool(
            DATA_FILES.search(path) and not NON_DATA.search(path)
            and pattern.search(path) and size != 0
        )

    return accepts_file


def describe_payload(data, path, content_type, complete):
    if not data:
        raise ValueError("empty download")
    trimmed = data.lstrip(b"\xef\xbb\xbf \r\n\t")
    if not trimmed:
        raise ValueError("whitespace-only download")
    if content_type == "text/html" or trimmed[:32].lower().startswith(
        (b"<!doctype html", b"<html", b"<head")
    ):
        raise ValueError("received a web page instead of dataset data")
    if data.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError("received a Git LFS pointer instead of dataset data")
    suffix = Path(path).suffix.lower()
    signatures = {
        ".parquet": (b"PAR1",), ".pdf": (b"%PDF-",), ".zip": (b"PK\x03\x04",),
        ".epub": (b"PK\x03\x04",), ".gz": (b"\x1f\x8b",), ".tgz": (b"\x1f\x8b",),
        ".bz2": (b"BZh",), ".xz": (b"\xfd7zXZ\x00",), ".7z": (b"7z\xbc\xaf\x27\x1c",),
        ".zst": (b"\x28\xb5\x2f\xfd",), ".flac": (b"fLaC",), ".wav": (b"RIFF", b"RF64"),
    }
    if suffix in signatures and not data.startswith(signatures[suffix]):
        raise ValueError(f"content does not match {suffix} file signature")
    if suffix == ".parquet" and complete and not data.endswith(b"PAR1"):
        raise ValueError("invalid Parquet footer")
    if suffix == ".json" and complete:
        text = trimmed.decode("utf-8")
        decoder = json.JSONDecoder()
        index = 0
        while index < len(text):
            parsed, index = decoder.raw_decode(text, index)
            check_json_record(parsed)
            while index < len(text) and text[index] in " \t\r\n":
                index += 1
    elif suffix in {".jsonl", ".ndjson"} and (complete or b"\n" in trimmed):
        check_json_record(json.loads(trimmed.split(b"\n", 1)[0]))
    elif suffix in {".json", ".jsonl", ".ndjson"} and not trimmed.startswith((b"[", b"{")):
        raise ValueError("JSON prefix is not structured data")
    return "complete_file" if complete else "file_prefix"


def check_json_record(parsed):
    if not parsed or not isinstance(parsed, (dict, list)):
        raise ValueError("expected nonempty structured data")
    if isinstance(parsed, dict) and "error" in parsed and len(parsed) <= 3:
        raise ValueError("received an API error instead of dataset data")


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def download_sample(source, destination, timeout, token, limit):
    revision, files = source_files(source, timeout, token)
    files = sorted(files, key=lambda file: (file.size is None, file.size or 0, file.path))
    headers = hub._headers(token if source["kind"] == "hf" else None)
    headers["Range"] = f"bytes=0-{limit - 1}"
    errors = []
    for file in files[:3]:
        path, size, url = file.path, file.size, file.url
        try:
            with hub._open_url(url, headers, timeout) as response:
                data = response.read(limit + 1)
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", content_range)
                if response.status == 206 and not match:
                    raise ValueError("unexpected Content-Range for sample")
                if match and len(data) != int(match[1]) + 1:
                    raise ValueError("partial response length differs from Content-Range")
                total = int(match[2]) if match else size
                complete = len(data) <= limit and (
                    (match and len(data) == total) or
                    (not match and (total is None or len(data) == total))
                )
                if not match and len(data) <= limit and total is not None and len(data) != total:
                    raise ValueError("file size differs from repository metadata")
                data = data[:limit]
                sample_type = describe_payload(
                    data, path, response.headers.get_content_type(), complete
                )
            filename = "sample" + "".join(Path(path).suffixes[-2:])
            if not complete:
                filename += ".prefix"
            output = destination / filename
            write_bytes(output, data)
            return {
                "remote_path": path, "url": url, "revision": revision,
                "sample_type": sample_type, "bytes": len(data),
                "sample": str(output), "sha256": hashlib.sha256(data).hexdigest(),
            }
        except (OSError, ValueError, HTTPException) as exc:
            errors.append(f"{path}: {error_text(exc)}")
            if isinstance(exc, HTTPError) and exc.code in {401, 403, 429}:
                break
    raise ValueError("; ".join(errors))


def error_text(exc):
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code} {exc.reason}"
    return f"{type(exc).__name__}: {exc}"


def source_label(source):
    return f"{source['kind']}:{source['id']} ({source['relation']})"


def probe(row, output, timeout, token, limit):
    attempts = []
    result = {key: row[key] for key in ("row", "name", "workbook_status", "workbook_links")}
    if "notes" in row:
        result["notes"] = row["notes"]
    for source_index, source in enumerate(row["sources"], 1):
        try:
            sample = download_sample(source, output / f"row-{row['row']:03d}", timeout, token, limit)
        except (OSError, ValueError, KeyError, HTTPException) as exc:
            attempts.append({"source": source_label(source), "error": error_text(exc)})
            continue
        return {
            **result, **sample, "source": source, "source_index": source_index, "status": {
                "original": "original_verified",
                "official": "official_verified",
                "mirror": "mirror_verified",
            }.get(source["relation"], "replacement_verified"),
            "attempts": attempts,
        }
    failures = " ".join(item["error"] for item in attempts)
    if "HTTP 401" in failures or "HTTP 403" in failures:
        status = "access_blocked"
    elif any(word in failures.lower() for word in (
        "timeout", "timed out", "http 429", "http 5", "incompleteread", "connection reset",
        "network is unreachable", "handshake",
    )):
        status = "retry_needed"
    else:
        status = "not_found"
    return {**result, "status": status, "attempts": attempts}


def download_full(source, output, timeout, token, workers):
    if source["kind"] != "hf":
        with hub._locked_output(output):
            return download_http_source(source, output, timeout, token)

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", source["id"]):
        raise ValueError("invalid repository ID")
    args = hub.parse_args([
        "--repo-id", source["id"], "--revision", source.get("revision", "main"),
        "--pattern", ".*", "--output-dir", str(output), "--timeout", str(timeout),
        "--workers", str(workers),
    ])
    return hub.run_download(
        args, token, file_filter=_file_filter(source), source_pattern=source.get("pattern", ""),
    )


def download_http_source(source, output, timeout, token):
    revision, files = source_files(source, timeout, token, full=True)
    manifest = output / FULL_MANIFEST
    targets = [hub._safe_output_path(output, file.path) for file in files]
    if any(manifest == target or manifest in target.parents for target in targets):
        raise ValueError(f"dataset path conflicts with {FULL_MANIFEST}")
    manifest.unlink(missing_ok=True)
    records = []
    for file, target in zip(files, targets):
        target.parent.mkdir(parents=True, exist_ok=True)
        upstream_digest = file.sha256 or file.git_blob_sha1
        if not upstream_digest or hub._need_download(
            target, file.size, file.sha256, file.git_blob_sha1,
        ):
            sha256 = download_http_file(
                file.url, target, timeout, expected_size=file.size,
                expected_sha256=file.sha256, git_blob_sha1=file.git_blob_sha1,
            )
        else:
            sha256 = file.sha256 or hub._file_digest(target)
        records.append({
            "path": file.path,
            "size": target.stat().st_size,
            "sha256": sha256,
            "expected_sha256": file.sha256,
            "git_blob_sha1": file.git_blob_sha1,
            "upstream_verified": upstream_digest is not None,
        })
    report = {"source": source, "revision": revision, "files": records}
    write_bytes(manifest, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return 0


def download_http_file(
    url, target, timeout, *, expected_size=None, expected_sha256=None, git_blob_sha1=None,
):
    """Resume a direct download when the server supplies a strong ETag."""
    partial = target.with_name(target.name + ".partial")
    state = target.with_name(target.name + ".partial.json")
    for path in (partial, state):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"unsafe download state path: {path}")

    def reset():
        state.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)

    try:
        saved = json.loads(state.read_bytes())
    except (FileNotFoundError, ValueError):
        saved = None
    etag = saved.get("etag") if isinstance(saved, dict) and saved.get("url") == url else None
    if not isinstance(etag, str) or not re.fullmatch(r'"[^"]*"', etag):
        etag = None
    offset = partial.stat().st_size if partial.exists() and etag else 0
    if expected_size is not None and offset >= expected_size:
        offset = 0
    headers = hub._headers(None, {"Accept-Encoding": "identity"})
    if offset:
        headers.update({"Range": f"bytes={offset}-", "If-Range": etag})
    try:
        response = hub._open_url(url, headers, timeout)
    except HTTPError as exc:
        if not offset or exc.code != 416:
            raise
        exc.close()
        reset()
        return download_http_file(
            url, target, timeout, expected_size=expected_size,
            expected_sha256=expected_sha256, git_blob_sha1=git_blob_sha1,
        )
    with response:
        length = response.headers.get("Content-Length")
        length = int(length) if length is not None else None
        response_etag = response.headers.get("ETag")
        if length is not None and length < 0:
            raise ValueError(f"invalid Content-Length for {target}")
        if response.status == 206 and offset:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise ValueError(f"invalid Content-Range for {target}")
            start, end, total = map(int, match.groups())
            if (
                not (start == offset <= end == total - 1)
                or (expected_size is not None and expected_size != total)
                or (length is not None and length != total - offset)
                or (response_etag is not None and response_etag != etag)
            ):
                raise ValueError(f"invalid resumed response for {target}")
        elif response.status == 200:
            offset = 0
            reset()
            total = expected_size if expected_size is not None else length
            if expected_size is not None and length is not None and expected_size != length:
                raise ValueError(f"size mismatch for {target}")
            if response_etag and re.fullmatch(r'"[^"]*"', response_etag):
                write_bytes(state, json.dumps({"url": url, "etag": response_etag}).encode())
        else:
            raise ValueError(f"unexpected HTTP {response.status} for {target}")
        with partial.open("ab" if offset else "wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)

    size = partial.stat().st_size
    if total is not None and size != total:
        if size > total:
            reset()
        raise ValueError(f"size mismatch for {target}: {size} != {total}")
    try:
        with partial.open("rb") as stream:
            describe_payload(stream.read(65536), target, response.headers.get_content_type(), False)
        sha256 = hub._file_digest(partial)
        if expected_sha256 is not None and sha256 != expected_sha256:
            raise ValueError(f"SHA256 mismatch for {target}")
        if git_blob_sha1 is not None and hub._file_digest(partial, git_blob=True) != git_blob_sha1:
            raise ValueError(f"Git blob SHA1 mismatch for {target}")
    except ValueError:
        reset()
        raise
    partial.replace(target)
    state.unlink(missing_ok=True)
    return sha256


def write_reports(output, results):
    results = [
        {
            **item,
            "original_data_verified": item["status"] in {
                "original_verified", "official_verified", "mirror_verified",
            },
        }
        for item in results
    ]
    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "workbook_rows": len(results),
        "status_counts": dict(Counter(item["status"] for item in results)),
        "datasets": results,
    }
    write_bytes(output / "verification.json", json.dumps(report, ensure_ascii=False, indent=2).encode())
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow([
        "表格行号", "数据集", "核验状态", "原数据已核验", "来源", "来源序号", "核验级别", "字节",
        "样本路径", "文件地址", "失败原因", "备注",
    ])
    for row in results:
        writer.writerow([
            row["row"], row["name"], row["status"],
            "是" if row["original_data_verified"] else "未找到已核验原源",
            source_label(row["source"]) if "source" in row else "",
            row.get("source_index", ""), row.get("sample_type", ""), row.get("bytes", ""),
            row.get("sample", ""), row.get("url", ""),
            "\n".join(f"{item['source']}: {item['error']}" for item in row["attempts"]),
            row.get("notes", ""),
        ])
    write_bytes(output / "verification.csv", buf.getvalue().encode("utf-8-sig"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--row", type=int, action="append", help="Workbook row, repeatable")
    selection.add_argument("--all-rows", action="store_true", help="Verify samples for all workbook rows")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--sample-bytes", type=int, default=MAX_SAMPLE_BYTES)
    parser.add_argument("--full", action="store_true", help="Download files from one explicit source")
    parser.add_argument("--source", type=int, help="1-based index in the selected row's sources")
    parser.add_argument("--update-report", action="store_true", help="Keep results for other rows")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.timeout <= 0 or not 1 <= args.sample_bytes <= MAX_SAMPLE_BYTES:
        parser.error("workers and timeout must be positive, sample bytes must be 1 to 2097152")

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))["datasets"]
    selected = set(args.row or [])
    rows = [row for row in catalog if not selected or row["row"] in selected]
    if not rows or selected - {row["row"] for row in rows}:
        parser.error("unknown workbook row")
    token = os.environ.get("HF_TOKEN")
    output = args.output_dir.resolve()
    if args.full:
        if args.update_report:
            parser.error("--update-report is only used for sample verification")
        if not args.row or len(rows) != 1 or args.source is None:
            parser.error("--full requires one --row and an explicit --source")
        row = rows[0]
        if not 1 <= args.source <= len(row["sources"]):
            parser.error("--source is outside the selected row's source list")
        return download_full(
            row["sources"][args.source - 1], output / f"row-{row['row']:03d}-source-{args.source}",
            args.timeout, token, args.workers,
        )
    if args.source is not None:
        parser.error("--source is used with --full")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(
            lambda row: probe(row, output, args.timeout, token, args.sample_bytes), rows
        ))
    report_path = output / "verification.json"
    if args.update_report and report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))["datasets"]
        merged = {item["row"]: item for item in previous}
        merged.update((item["row"], item) for item in results)
        results = [merged[key] for key in sorted(merged)]
    write_reports(output, results)
    for item in results:
        source = source_label(item["source"]) if "source" in item else ""
        print(f"{item['row']:>3} {item['status']:<22} {item['name']} {source}")
    return 0 if all(item["status"].endswith("_verified") for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
