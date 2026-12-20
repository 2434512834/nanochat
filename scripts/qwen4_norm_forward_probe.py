"""Actual official QSA norm tensor against local reference norm arithmetic."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

from scripts.qwen4_weight_mapping_gate import read_safetensors_header, transform_tensor


def summary(expected: torch.Tensor, actual: torch.Tensor):
    error = (expected.detach().float() - actual.detach().float()).abs()
    return {"max_abs_error": float(error.max()), "mean_abs_error": float(error.mean()),
            "different_elements": int((error != 0).sum()), "elements": error.numel()}


def main() -> int:
    directory = Path("outputs/qwen4_official_parity/reference_metadata")
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))["text_config"]
    key = "model.language_model.layers.3.self_attn.q_norm.weight"
    shard = index["weight_map"][key]
    header, size = read_safetensors_header(directory / f"{shard}.header.bin")
    begin, end = header[key]["data_offsets"]
    first, last = 8 + size + begin, 8 + size + end - 1
    revision = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{revision}/{shard}"
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=45) as response:
        status, data = response.status, response.read(end - begin + 1)
    if status != 206 or len(data) != end - begin:
        raise RuntimeError(f"Bounded official norm request failed: HTTP {status}")
    delta = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).clone()
    width = delta.numel()
    if width != config["head_dim"]:
        raise ValueError(f"QSA norm width {width} differs from config {config['head_dim']}")
    x = (torch.arange(width * 4, dtype=torch.float32).reshape(1, 4, width)
         .mul(0.137).sin().mul(1.7).to(torch.bfloat16))
    official = Qwen4MoeTextRMSNorm(width, eps=config["rms_norm_eps"])
    official.weight = torch.nn.Parameter(delta)
    official_output = official(x)
    row = {"sources": [key], "transform": "one_plus_prepend_axis"}
    scale = transform_tensor(row, {key: delta}, config,
                             expected_shape=[1, width], expected_dtype=torch.float32)
    local_fp32 = (F.rms_norm(x.float(), (width,), eps=config["rms_norm_eps"]) * scale).to(x.dtype)
    local_bf16 = (F.rms_norm(x.float(), (width,), eps=config["rms_norm_eps"])
                  * scale.bfloat16()).to(x.dtype)
    result = {"revision": revision, "source_key": key, "url": url, "http_status": status,
              "byte_range": [first, last], "sha256_bytes": hashlib.sha256(data).hexdigest(),
              "source_dtype": "BF16", "reference_scale_dtype": "FP32",
              "official_vs_fp32_local": summary(official_output, local_fp32),
              "official_vs_bf16_local": summary(official_output, local_bf16),
              "note": "Only the QSA RMSNorm primitive is compared; full model parity remains UNVERIFIED."}
    path = directory.parent / "norm_forward_probe.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"official_vs_fp32_local": result["official_vs_fp32_local"],
                      "official_vs_bf16_local": result["official_vs_bf16_local"],
                      "output": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
