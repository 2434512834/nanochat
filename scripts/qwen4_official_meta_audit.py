"""Compare pinned official Qwen4 checkpoint headers to official HF meta-model state.

Run only with the locked reference interpreter. This creates no real weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

from scripts.qwen4_weight_mapping_gate import inspect_headers


def main() -> int:
    directory = Path("outputs/qwen4_official_parity/reference_metadata")
    config = Qwen4MoeConfig(**json.loads((directory / "config.json").read_text(encoding="utf-8")))
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    headers, reports = inspect_headers(directory, index)
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration(config)
    state = model.state_dict()
    missing = sorted(set(state) - set(headers))
    extra = sorted(set(headers) - set(state))
    ple_weight = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ple_prefix = ple_weight.removesuffix("weight") + "shard_"
    ple_shards = sorted((key for key in extra if key.startswith(ple_prefix)),
                        key=lambda key: int(key[len(ple_prefix):].split(".")[0]))
    ple_aggregate_shape = ([sum(headers[key]["shape"][0] for key in ple_shards),
                            headers[ple_shards[0]]["shape"][1]] if ple_shards else None)
    ple_shards_valid = (missing == [ple_weight] and len(ple_shards) == 128
                        and ple_aggregate_shape == list(state[ple_weight].shape)
                        and all(len(headers[key]["shape"]) == 2 and
                                headers[key]["shape"][1] == ple_aggregate_shape[1]
                                for key in ple_shards))
    mtp_extra = sorted(key for key in extra if key.startswith("mtp."))
    other_extra = sorted(set(extra) - set(mtp_extra) - set(ple_shards))
    shape_errors = []
    dtype_errors = []
    for name in sorted(set(state) & set(headers)):
        expected = headers[name]
        if list(state[name].shape) != expected["shape"]:
            shape_errors.append({"key": name, "official_model": list(state[name].shape),
                                 "checkpoint": expected["shape"]})
        dtype = str(state[name].dtype).removeprefix("torch.")
        # Meta construction uses default fp32 for floating parameters. Check
        # floating-vs-integer kind here; checkpoint BF16 is checked separately.
        expected_kind = "int64" if expected["dtype"] == "I64" else "floating"
        kind = "int64" if dtype == "int64" else "floating" if dtype in ("float32", "bfloat16") else dtype
        if kind != expected_kind:
            dtype_errors.append({"key": name, "official_model": dtype,
                                 "checkpoint": expected["dtype"]})
    result = {"official_model_state_keys": len(state), "checkpoint_header_keys": len(headers),
              "missing_checkpoint_keys": missing[:100], "missing_checkpoint_count": len(missing),
              "extra_checkpoint_keys": extra[:100], "extra_checkpoint_count": len(extra),
              "checkpoint_ple_shards": len(ple_shards),
              "checkpoint_ple_aggregate_shape": ple_aggregate_shape,
              "meta_model_ple_shape": list(state[ple_weight].shape),
              "ple_shards_valid": ple_shards_valid,
              "checkpoint_mtp_only_keys": mtp_extra,
              "other_extra_checkpoint_keys": other_extra,
              "shape_errors": shape_errors[:100], "shape_error_count": len(shape_errors),
              "meta_dtype_errors": dtype_errors[:100], "meta_dtype_error_count": len(dtype_errors),
              "header_shard_errors": [row for row in reports if row.get("error") or
                                      row.get("missing") or row.get("unexpected")],
              "note": "Meta-model shapes and dtype kinds are independent of checkpoint values. Floating checkpoint dtypes are validated directly from shard headers by the mapping gate."}
    result["status"] = ("PASS" if ple_shards_valid and len(mtp_extra) == 31 and not any((
        other_extra, shape_errors, dtype_errors, result["header_shard_errors"])) else "FAIL")
    path = directory.parent / "official_meta_model_check.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "state_keys": len(state),
                      "missing": len(missing), "extra": len(extra),
                      "shape_errors": len(shape_errors), "output": str(path)}))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
