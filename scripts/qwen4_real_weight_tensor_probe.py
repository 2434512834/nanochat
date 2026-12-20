"""Read one genuine Qwen4 tensor lazily after whole-shard SHA256 verification.

This proves one mapped tensor's provenance/transform, not numerical parity of
official and nanochat modules. It never downloads weights or creates random ones.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from scripts.qwen4_real_weight_preflight import MODEL, REVISION, digest, SHA256
from scripts.qwen4_weight_mapping_gate import read_safetensors_header, transform_tensor

DTYPES = {"BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4),
          "I64": (torch.int64, 8), "I32": (torch.int32, 4),
          "F16": (torch.float16, 2)}


class Unverified(RuntimeError):
    pass


def find_mapping_row(path: Path, target: str) -> dict:
    found = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("target") == target:
                if found is not None:
                    raise ValueError(f"duplicate mapping target: {target}")
                found = row
    if found is None:
        raise Unverified(f"mapping target absent: {target}")
    return found


def read_tensor(checkpoint: Path, index: dict, expected: dict, key: str,
                max_tensor_bytes: int) -> tuple[torch.Tensor, dict]:
    shard = index["weight_map"].get(key)
    if shard is None:
        raise Unverified(f"official source key absent from index: {key}")
    expected_row = next((item for item in expected["shards"] if item["name"] == shard), None)
    if expected_row is None or not SHA256.fullmatch(str(expected_row.get("declared_sha256", ""))):
        raise Unverified(f"pinned SHA256 absent for {shard}")
    path = checkpoint / shard
    if not path.is_file() or path.stat().st_size != expected_row["bytes"]:
        raise Unverified(f"complete official shard missing: {shard}")
    actual_sha = digest(path)
    if actual_sha != expected_row["declared_sha256"]:
        raise ValueError(f"complete official shard SHA256 conflict: {shard}")
    header, header_bytes = read_safetensors_header(path)
    meta = header.get(key)
    if meta is None:
        raise ValueError(f"verified shard header omits indexed tensor: {key}")
    dtype = meta["dtype"]
    if dtype not in DTYPES:
        raise Unverified(f"unsupported tensor dtype: {dtype}")
    torch_dtype, item_bytes = DTYPES[dtype]
    shape = meta["shape"]
    start, end = meta["data_offsets"]
    needed = math.prod(shape) * item_bytes
    if needed != end - start or start < 0 or end > path.stat().st_size - header_bytes - 8:
        raise ValueError(f"invalid tensor offsets/shape: {key}")
    if needed > max_tensor_bytes:
        raise Unverified(f"tensor {key} needs {needed} bytes, above explicit read limit")
    with path.open("rb") as stream:
        stream.seek(8 + header_bytes + start)
        data = stream.read(needed)
    if len(data) != needed:
        raise ValueError(f"truncated tensor data: {key}")
    # Clone owns data after the bytearray is released. No whole-shard load.
    tensor = torch.frombuffer(bytearray(data), dtype=torch_dtype).clone().reshape(shape)
    return tensor, {"source": key, "shard": shard, "shard_sha256": actual_sha,
                    "shape": shape, "dtype": dtype, "bytes_read": needed}


def probe(checkpoint: Path, expected_path: Path, mapping_path: Path,
          target: str, max_tensor_bytes: int) -> dict:
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    if expected.get("model") != MODEL or expected.get("revision") != REVISION:
        raise ValueError("expected manifest model/revision mismatch")
    index_path = checkpoint / "model.safetensors.index.json"
    config_path = checkpoint / "config.json"
    if not index_path.is_file() or not config_path.is_file():
        raise Unverified("complete pinned config and weight index are not present")
    for name, path in (("config.json", config_path), ("model.safetensors.index.json", index_path)):
        metadata = expected.get("metadata", {}).get(name, {})
        if path.stat().st_size != metadata.get("bytes") or digest(path) != metadata.get("sha256"):
            raise ValueError(f"pinned metadata SHA256/size conflict: {name}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    row = find_mapping_row(mapping_path, target)
    sources, proofs = {}, []
    for key in row["sources"]:
        sources[key], proof = read_tensor(checkpoint, index, expected, key, max_tensor_bytes)
        proofs.append(proof)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    value = transform_tensor(row, sources, config["text_config"],
                             expected_shape=row["target_shape"],
                             expected_dtype=getattr(torch, row["target_dtype"].split(".")[-1]))
    return {"gate": "qwen4_single_tensor_transform_probe", "status": "PASS",
            "scope": "one genuine mapped tensor; not official module/logit/loss/gradient parity",
            "model": MODEL, "revision": REVISION, "target": target,
            "target_shape": list(value.shape), "target_dtype": str(value.dtype),
            "sources": proofs, "numerical_parity": "UNVERIFIED"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--mapping-manifest", type=Path, required=True)
    parser.add_argument("--target", default="transformer.h.3.attn.attention_q_scale")
    parser.add_argument("--max-tensor-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = probe(args.checkpoint_dir, args.expected, args.mapping_manifest,
                       args.target, args.max_tensor_bytes)
    except Unverified as error:
        result = {"gate": "qwen4_single_tensor_transform_probe", "status": "UNVERIFIED",
                  "target": args.target, "reason": str(error), "numerical_parity": "UNVERIFIED"}
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = {"gate": "qwen4_single_tensor_transform_probe", "status": "FAIL",
                  "target": args.target, "reason": f"{type(error).__name__}: {error}",
                  "numerical_parity": "UNVERIFIED"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())




