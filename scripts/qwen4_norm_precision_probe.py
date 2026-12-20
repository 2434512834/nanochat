"""Measure BF16 +1 reparameterization loss on tiny official norm ranges."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import torch

from scripts.qwen4_weight_mapping_gate import read_safetensors_header


KEYS = (
    "model.language_model.layers.3.self_attn.q_norm.weight",
    "model.language_model.layers.1.ple.norm_key.weight",
    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
)
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def main() -> int:
    directory = Path("outputs/qwen4_official_parity/reference_metadata")
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    results = {}
    for key in KEYS:
        shard = index["weight_map"][key]
        header, size = read_safetensors_header(directory / f"{shard}.header.bin")
        meta = header[key]
        if meta["dtype"] != "BF16":
            raise ValueError(f"Unexpected dtype for {key}: {meta['dtype']}")
        begin, end = meta["data_offsets"]
        first, last = 8 + size + begin, 8 + size + end - 1
        url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/{shard}"
        request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
        with urllib.request.urlopen(request, timeout=45) as response:
            status, data = response.status, response.read(end - begin + 1)
        if status != 206 or len(data) != end - begin:
            raise RuntimeError(f"Bounded norm range failed for {key}: HTTP {status}")
        weights = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).float()
        official_multiplier = 1 + weights
        local_bf16_multiplier = official_multiplier.bfloat16().float()
        error = (official_multiplier - local_bf16_multiplier).abs()
        results[key] = {"shard": shard, "shape": meta["shape"], "range": [first, last],
                        "http_status": status, "sha256_bytes": hashlib.sha256(data).hexdigest(),
                        "element_count": weights.numel(), "nonzero_rounding_count": int((error > 0).sum()),
                        "max_abs_multiplier_error": float(error.max()),
                        "mean_abs_multiplier_error": float(error.mean())}
    result = {"revision": REVISION, "status": "MEASURED", "results": results,
              "note": "Official norm multiplies by 1 + BF16 weight converted to FP32. Local BF16 scale stores the sum rounded to BF16."}
    path = directory.parent / "norm_precision_probe.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: {"rounded": row["nonzero_rounding_count"],
                            "max_error": row["max_abs_multiplier_error"]}
                      for key, row in results.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
