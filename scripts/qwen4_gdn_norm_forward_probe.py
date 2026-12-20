"""Bounded real-weight Qwen4 GDN gated-norm BF16 ordering diagnostic."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated

from scripts.qwen4_weight_mapping_gate import read_safetensors_header


def stats(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    error = (reference.detach().float() - candidate.detach().float()).abs()
    return {"max_abs_error": float(error.max()), "mean_abs_error": float(error.mean()),
            "different_elements": int((error > 0).sum()), "elements": error.numel()}


def main() -> int:
    directory = Path("outputs/qwen4_official_parity/reference_metadata")
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    key = "model.language_model.layers.0.linear_attn.norm.weight"
    shard = index["weight_map"][key]
    header, size = read_safetensors_header(directory / f"{shard}.header.bin")
    meta = header[key]
    if meta["dtype"] != "BF16":
        raise ValueError(f"Unexpected official dtype: {meta['dtype']}")
    begin, end = meta["data_offsets"]
    first, last = 8 + size + begin, 8 + size + end - 1
    revision = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{revision}/{shard}"
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=45) as response:
        status, data = response.status, response.read(end - begin + 1)
    if status != 206 or len(data) != end - begin:
        raise RuntimeError(f"Bounded official GDN norm request failed: HTTP {status}")
    weight = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).clone()
    width = weight.numel()
    x = torch.arange(width * 4, dtype=torch.float32).reshape(1, 4, width).mul(0.217).sin().to(torch.bfloat16)
    gate = torch.arange(width * 4, dtype=torch.float32).reshape(1, 4, width).mul(0.173).cos().to(torch.bfloat16)
    official = Qwen4MoeTextRMSNormGated(width, activation="sigmoid")
    official.weight = torch.nn.Parameter(weight)
    expected = official(x, gate)
    normalized = F.rms_norm(x.float(), (width,), eps=1e-6)
    local_current = (normalized * weight).to(x.dtype) * gate.sigmoid()
    local_corrected = ((normalized.to(x.dtype) * weight) * gate.float().sigmoid()).to(x.dtype)
    report = {"source_key": key, "revision": revision, "url": url, "http_status": status,
              "range": [first, last], "sha256_bytes": hashlib.sha256(data).hexdigest(),
              "official_vs_current_local_formula": stats(expected, local_current),
              "official_vs_corrected_formula": stats(expected, local_corrected),
              "scope": "GDN gated RMSNorm primitive only; entire layer parity remains UNVERIFIED"}
    path = directory.parent / "gdn_norm_forward_probe.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"current": report["official_vs_current_local_formula"],
                      "corrected": report["official_vs_corrected_formula"],
                      "output": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
