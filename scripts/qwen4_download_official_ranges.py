"""Download pinned Qwen4 shards with verified HTTP Range continuation.

Each shard is appended to a persistent .part file. A completed file is moved
into place only after its full SHA256 matches the pinned Hugging Face manifest.
This avoids treating interrupted downloads as usable model weights.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "outputs" / "qwen4_official_parity"
DESTINATION = ARTIFACTS / "checkpoint"
PARTS = DESTINATION / "range_parts"
EXPECTED = ARTIFACTS / "reference_metadata" / "expected_files.json"
CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
BLOCK = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_content_range(header: str | None, offset: int, size: int) -> None:
    match = CONTENT_RANGE.fullmatch(header or "")
    if match is None or int(match[1]) != offset or int(match[2]) != size - 1 or int(match[3]) != size:
        raise ValueError(f"Unexpected Content-Range at {offset}/{size}: {header!r}")


def download_shard(row: dict, *, max_attempts: int) -> dict:
    name, size = row["name"], int(row["bytes"])
    expected_hash = row["declared_sha256"]
    final = DESTINATION / name
    part = PARTS / f"{name}.part"
    if final.is_file() and final.stat().st_size == size and sha256_file(final) == expected_hash:
        return {"name": name, "size_bytes": size, "sha256": expected_hash, "status": "PASS", "reused": True}
    if final.exists():
        raise ValueError(f"Existing completed-path file has the wrong size or SHA256: {final}")
    for attempt in range(1, max_attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        if offset > size:
            raise ValueError(f"Oversized partial file: {part}")
        if offset == size:
            actual_hash = sha256_file(part)
            if actual_hash != expected_hash:
                raise ValueError(f"SHA256 mismatch for complete partial {name}: {actual_hash}")
            part.replace(final)
            return {"name": name, "size_bytes": size, "sha256": actual_hash,
                    "status": "PASS", "reused": False}
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise ValueError(f"{name}: expected HTTP 206, got {response.status}")
                verify_content_range(response.headers.get("Content-Range"), offset, size)
                with part.open("ab") as output:
                    while True:
                        chunk = response.read(BLOCK)
                        if not chunk:
                            break
                        output.write(chunk)
            if part.stat().st_size == size:
                actual_hash = sha256_file(part)
                if actual_hash != expected_hash:
                    raise ValueError(f"SHA256 mismatch for complete partial {name}: {actual_hash}")
                part.replace(final)
                return {"name": name, "size_bytes": size, "sha256": actual_hash,
                        "status": "PASS", "reused": False}
            continue  # Recheck size and full SHA256 before accepting the shard.
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                raise
            error = exc
        except (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, OSError) as exc:
            error = exc
        print(json.dumps({"shard": name, "attempt": attempt, "offset": offset,
                          "error": f"{type(error).__name__}: {error}"}), flush=True)
        if attempt == max_attempts:
            raise RuntimeError(f"{name}: exhausted {max_attempts} attempts") from error
        time.sleep(min(attempt * 5, 60))
    raise RuntimeError(f"{name}: download did not complete")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or args.max_attempts < 1:
        parser.error("workers must be 1..16 and max-attempts at least 1")
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    if expected.get("model") != MODEL or expected.get("revision") != REVISION or len(expected["shards"]) != 33:
        raise ValueError("Expected-file manifest does not match the pinned checkpoint")
    # The last shards carry the small text modules needed for early genuine
    # parameter probes. Preserve .part offsets when reordering a restart.
    priority = {"model-00033-of-00033.safetensors": 0,
                "model-00007-of-00033.safetensors": 1,
                "model-00032-of-00033.safetensors": 2,
                "model-00031-of-00033.safetensors": 3}
    rows = sorted(expected["shards"], key=lambda row: (priority.get(row["name"], 4), row["name"]))
    DESTINATION.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors.index.json"):
        source = ARTIFACTS / "reference_metadata" / name
        declaration = expected["metadata"][name]
        if source.stat().st_size != declaration["bytes"] or sha256_file(source) != declaration["sha256"]:
            raise ValueError(f"Pinned {name} metadata mismatch")
        destination = DESTINATION / name
        if not destination.exists():
            shutil.copyfile(source, destination)
        elif sha256_file(destination) != declaration["sha256"]:
            raise ValueError(f"Existing {name} metadata mismatch")
    report_path = ARTIFACTS / "checkpoint_download.json"
    completed: list[dict] = []
    failures: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(download_shard, row, max_attempts=args.max_attempts): row["name"]
                   for row in rows}
        while pending:
            done, pending_set = concurrent.futures.wait(pending, timeout=30,
                                                         return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                name = pending[future]
                try:
                    completed.append(future.result())
                except Exception as exc:
                    failures.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
            pending = {future: name for future, name in pending.items() if future in pending_set}
            partial_bytes = sum(path.stat().st_size for path in PARTS.glob("*.part"))
            result = {"model": MODEL, "revision": REVISION, "status": "UNVERIFIED",
                      "expected_shards": len(rows), "verified_shards": len(completed),
                      "verified": sorted(completed, key=lambda row: row["name"]),
                      "failures": failures, "partial_bytes": partial_bytes,
                      "expected_file_manifest_sha256": sha256_file(EXPECTED)}
            if not pending:
                result["status"] = ("PASS" if len(completed) == len(rows) and not failures else
                                    "FAIL" if any("SHA256 mismatch" in row["error"] or
                                                  "wrong size or SHA256" in row["error"]
                                                  for row in failures) else "UNVERIFIED")
            report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"status": result["status"], "verified_shards": len(completed),
                              "partial_bytes": partial_bytes, "failures": len(failures)}), flush=True)
    return 0 if len(completed) == len(rows) and not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
