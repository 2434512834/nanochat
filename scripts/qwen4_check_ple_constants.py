"""Verify official Qwen4 PLE integer buffers by tiny pinned HTTP ranges."""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import torch

from nanochat.ngram_embedding import LayerHashEmbedding
from scripts.qwen4_weight_mapping_gate import read_safetensors_header

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SHARD = "model-00033-of-00033.safetensors"
PREFIX = "model.language_model.layers.1.ple.ple_embedding."
FIELDS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")


def main():
    directory = Path("outputs/qwen4_official_parity/reference_metadata")
    header, size = read_safetensors_header(directory / f"{SHARD}.header.bin")
    raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    config = raw["text_config"]
    with torch.device("meta"):
        local = LayerHashEmbedding(config["ngram_vocab_size_base"], config["hidden_size"],
                                   config["vocab_size"], config["eos_token_id"])
    expected = {"layer_multipliers": local.factors,
                "ngram_heads_offsets": local.offsets,
                "ngram_heads_vocab_sizes": local.sizes}
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/{SHARD}"
    results = {}
    for field in FIELDS:
        key = PREFIX + field
        metadata = header[key]
        begin, end = metadata["data_offsets"]
        if metadata["dtype"] != "I64" or end - begin != 8 * len(expected[field]):
            raise ValueError(f"Unexpected metadata for {key}: {metadata}")
        first, last = 8 + size + begin, 8 + size + end - 1
        request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            status, data = response.status, response.read(end - begin + 1)
        if status != 206 or len(data) != end - begin:
            raise RuntimeError(f"Bounded range failed for {key}: HTTP {status}, {len(data)} bytes")
        actual = struct.unpack("<" + "q" * len(expected[field]), data)
        results[field] = {"status": "PASS" if actual == tuple(expected[field]) else "FAIL",
                          "key": key, "shape": metadata["shape"], "dtype": metadata["dtype"],
                          "byte_range": [first, last], "sha256_bytes": hashlib.sha256(data).hexdigest(),
                          "actual": actual, "local": expected[field]}
    report = {"revision": REVISION, "url": url, "status": "PASS" if all(
        result["status"] == "PASS" for result in results.values()) else "FAIL", "fields": results}
    path = directory.parent / "ple_constant_mapping.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "fields": {name: item["status"] for name, item in results.items()},
                      "output": str(path)}))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
