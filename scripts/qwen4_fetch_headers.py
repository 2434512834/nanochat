"""Fetch only pinned Qwen4 safetensors headers with bounded HTTP ranges."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
MODEL = "Qwen/Qwen4-35B-A3B"
INITIAL_BYTES = 131072


def fetch_one(name: str, directory: Path):
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{INITIAL_BYTES - 1}"})
    with urllib.request.urlopen(request, timeout=45) as response:
        status = response.status
        content_range = response.headers.get("Content-Range")
        data = response.read(INITIAL_BYTES + 1)
    if status != 206 or len(data) > INITIAL_BYTES:
        raise RuntimeError(f"Expected bounded HTTP 206 for {name}; got {status} with {len(data)} bytes")
    if len(data) < 8:
        raise RuntimeError(f"Truncated safetensors header prefix: {name}")
    header_length = struct.unpack("<Q", data[:8])[0]
    if header_length + 8 > len(data):
        raise RuntimeError(f"Header of {name} needs {header_length + 8} bytes; bounded range was {len(data)}")
    json.loads(data[8:8 + header_length])
    path = directory / f"{name}.header.bin"
    path.write_bytes(data)
    return {"name": name, "url": url, "http_status": status, "content_range": content_range,
            "bytes": len(data), "header_bytes": header_length,
            "sha256_partial": hashlib.sha256(data).hexdigest(), "path": str(path)}


def main():
    directory = Path("outputs/qwen4_official_parity/reference_metadata")
    directory.mkdir(parents=True, exist_ok=True)
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    names = sorted(set(index["weight_map"].values()))
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch_one, name, directory): name for name in names}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
    results.sort(key=lambda item: item["name"])
    manifest = {"model": MODEL, "revision": REVISION, "headers": results}
    out = directory / "header_ranges.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"downloaded": sum("error" not in item for item in results),
                      "failed": [item for item in results if "error" in item],
                      "output": str(out)}, ensure_ascii=False))
    return 0 if all("error" not in item for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
