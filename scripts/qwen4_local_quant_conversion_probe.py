"""Check selected local Strata GGUF -> BF16 pack conversions byte for byte.

This verifies only the user's third-party quantized asset conversion. It does
not compare to the official Qwen BF16 checkpoint or pass official parity gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path("/mnt/d/Python/Strata/Data/models/qwen4-35b-a3b/main/compact")
DEFAULT_TOOLS = Path("/mnt/d/Python/Strata/terminal/0.1.85/tools")
NAMES = ("blk.0.hc_attn_down.weight", "blk.0.ffn_gate_inp.weight",
         "blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--strata-tools", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--output", type=Path, default=Path("outputs/qwen4_official_parity/local_quant_conversion_probe.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.strata_tools))
    import gguf_reader
    import strata_quants

    gguf_path = args.compact_root / "Compact.gguf"
    packed = args.compact_root / "pack"
    model = gguf_reader.GGUFFile(gguf_path)
    tensors = {tensor.name: tensor for tensor in model.tensors}
    index = {}
    for line in (packed / "index.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split()
            index[fields[0]] = (int(fields[3]), int(fields[4]))
    conversions = {row["name"]: row for row in json.loads(
        (packed / "conversions.json").read_text())["tensors"]}
    rows = []
    with gguf_path.open("rb") as source, (packed / "dense.bin").open("rb") as destination:
        for name in NAMES:
            tensor = tensors[name]
            source.seek(model.data_start + tensor.offset)
            raw = source.read(tensor.expected_bytes())
            if len(raw) != tensor.expected_bytes():
                raise ValueError(f"Truncated GGUF source tensor {name}")
            source_sha = hashlib.sha256(raw).hexdigest()
            conv = conversions[name]
            if tensor.type_name != conv["src_type"]:
                raise ValueError(f"Source type mismatch for {name}")
            if tensor.type_name == "F32":
                values = np.frombuffer(raw, dtype="<f4")
            else:
                values = strata_quants.dequantize(np.frombuffer(raw, dtype=np.uint8), tensor.type_name)
            converted = strata_quants.quantize(values, "BF16").tobytes()
            offset, length = index[name]
            destination.seek(offset)
            actual = destination.read(length)
            if len(actual) != length:
                raise ValueError(f"Truncated dense pack tensor {name}")
            rows.append({"name": name, "source_type": tensor.type_name,
                         "source_bytes": len(raw), "source_sha256": source_sha,
                         "source_hash_matches_manifest": source_sha == conv["source_sha256"],
                         "packed_bytes": len(actual),
                         "converted_sha256": hashlib.sha256(converted).hexdigest(),
                         "packed_sha256": hashlib.sha256(actual).hexdigest(),
                         "byte_exact": converted == actual,
                         "reported_exact_to_original": conv["exact"],
                         "reported_max_abs_error_to_original": conv["max_abs_err"]})
    status = "PASS" if all(row["source_hash_matches_manifest"] and row["byte_exact"] for row in rows) else "FAIL"
    report = {"scope": "local third-party quantized conversion only", "status": status,
              "official_bf16_same_weight_parity": "UNVERIFIED", "source": str(gguf_path),
              "pack": str(packed / "dense.bin"), "comparisons": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "count": len(rows), "output": str(args.output)}))
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
