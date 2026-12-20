"""Bounded official checkpoint transfer estimate; never starts a shard download."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path


def main() -> int:
    revision = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    shard = "model-00032-of-00033.safetensors"
    count = 16 * 1024 * 1024
    directory = Path("outputs/qwen4_official_parity/reference_metadata")
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    total = index["metadata"]["total_size"]
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{revision}/{shard}"
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{count - 1}"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=60) as response:
        status = response.status
        content_range = response.headers.get("Content-Range")
        data = response.read(count + 1)
    seconds = time.monotonic() - start
    if status != 206 or len(data) != count:
        raise RuntimeError(f"Bounded probe failed: HTTP {status}, {len(data)} bytes")
    throughput = len(data) / seconds
    result = {"revision": revision, "url": url, "range": [0, count - 1],
              "http_status": status, "content_range": content_range,
              "received_bytes": len(data), "sha256_received_bytes": hashlib.sha256(data).hexdigest(),
              "elapsed_seconds": seconds, "bytes_per_second": throughput,
              "official_total_tensor_bytes": total,
              "estimated_full_transfer_hours_at_probe_rate": total / throughput / 3600,
              "note": "Throughput is one bounded observation, not a download guarantee. No full shard was transferred."}
    path = directory.parent / "transfer_probe.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "elapsed_seconds": seconds,
                      "estimated_hours": result["estimated_full_transfer_hours_at_probe_rate"],
                      "output": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
