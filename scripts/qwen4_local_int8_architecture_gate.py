"""Read local Strata GGUF headers for Qwen4 text architecture evidence.

Header-only: does not allocate model weights or claim BF16 numerical parity.
Run with Python in WSL as required by this repository.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import math
from collections import Counter
from pathlib import Path


DEFAULT_ROOT = Path("/mnt/d/Python/Strata/Data/models/qwen4-35b-a3b/main/compact")
DEFAULT_TOOLS = Path("/mnt/d/Python/Strata/terminal/0.1.85/tools")
DEFAULT_OFFICIAL = Path("outputs/qwen4_official_parity/reference_metadata/config.json")
DEFAULT_OUTPUT = Path("outputs/qwen4_official_parity/local_int8_architecture.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--strata-tools", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--official-config", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    sys.path.insert(0, str(args.strata_tools))
    from gguf_reader import GGUFFile

    main = GGUFFile(args.compact_root / "Compact.gguf")
    ple = GGUFFile(args.compact_root.parent.parent / "Qwen4-35B-A3B-PLE-Q4.gguf")
    official = json.loads(args.official_config.read_text(encoding="utf-8"))["text_config"]
    layers = {}
    for tensor in main.tensors:
        match = re.match(r"blk\.(\d+)\.(.*)", tensor.name)
        if match:
            layers.setdefault(int(match.group(1)), []).append(match.group(2))
    tensor_by_layer = {}
    for tensor in main.tensors:
        match = re.match(r"blk\.(\d+)\.(.*)", tensor.name)
        if match:
            tensor_by_layer.setdefault(int(match.group(1)), {})[match.group(2)] = tensor.shape
    meta = {key: value for key, value in main.metadata.items()
            if key.startswith("qwen4exp.") and not key.startswith("qwen4exp.strata_")}
    comparisons = []

    def check(name: str, actual, expected):
        equal = (math.isclose(actual, expected, rel_tol=1e-7, abs_tol=0.0)
                 if isinstance(actual, float) and isinstance(expected, float)
                 else actual == expected)
        comparisons.append({"name": name, "actual": actual, "expected": expected,
                            "status": "PASS" if equal else "FAIL"})

    fields = {
        "block_count": "num_hidden_layers",
        "context_length": "max_position_embeddings",
        "embedding_length": "hidden_size",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.key_length": "head_dim",
        "attention.indexer.head_count": "indexer_n_heads",
        "attention.indexer.key_length": "indexer_head_dim",
        "attention.indexer.top_k": "indexer_budget",
        "attention.layer_norm_rms_epsilon": "rms_norm_eps",
        "expert_count": "num_experts",
        "expert_used_count": "num_experts_per_tok",
        "expert_feed_forward_length": "moe_intermediate_size",
        "expert_shared_feed_forward_length": "shared_expert_intermediate_size",
        "full_attention_interval": "full_attention_interval",
        "hyper_connection.count": "hc_count",
        "hyper_connection.low_rank": "hc_lowrank",
        "ple.conv_kernel": "ple_conv_kernel_size",
        "ple.heads_per_ngram": "heads_per_ngram",
        "ple.ngram_size": "ngram_size",
        "ssm.conv_kernel": "linear_conv_kernel_dim",
        "ssm.group_count": "linear_num_key_heads",
        "ssm.state_size": "linear_key_head_dim",
    }
    for local_key, official_key in fields.items():
        check(local_key, meta.get("qwen4exp." + local_key), official[official_key])
    check("rope.freq_base", meta.get("qwen4exp.rope.freq_base"),
          official["rope_parameters"]["rope_theta"])
    check("attention.recurrent_layers", meta.get("qwen4exp.attention.recurrent_layers"),
          [kind == "linear_attention" for kind in official["layer_types"]])
    check("attention.compress_ratios", meta.get("qwen4exp.attention.compress_ratios"),
          [0 if kind == "linear_attention" else official["indexer_compress_ratio"]
           for kind in official["layer_types"]])
    check("ple.layers (zero-based GGUF)", meta.get("qwen4exp.ple.layers"),
          [number - 1 for number in official["ple_layer_ids"]])
    check("ple.eos_token_id", meta.get("qwen4exp.ple.eos_token_id"), official["eos_token_id"])
    check("layer_indices", sorted(layers), list(range(official["num_hidden_layers"])))
    for i, kind in enumerate(official["layer_types"]):
        representative = 0 if kind == "linear_attention" else 3
        expected = dict(tensor_by_layer[representative])
        if i == 1:
            expected.update({name: shape for name, shape in tensor_by_layer[1].items()
                             if name.startswith("ple_")})
        check(f"layer_{i}_tensor_names_and_shapes", tensor_by_layer[i], expected)
    ple_rows = ple.tensors[0].shape[1]
    used_rows = sum(meta["qwen4exp.ple.head_vocab_sizes"])
    padded_rows = ((used_rows + 511) // 512) * 512
    check("PLE quantized used rows", ple_rows, used_rows)
    check("PLE BF16 padded rows", padded_rows, 160003584)
    from scripts.qwen4_weight_mapping_gate import model_from_official_config
    local = model_from_official_config(json.loads(args.official_config.read_text(encoding="utf-8")))
    c = local.config
    local_fields = {
        "sequence_len": official["max_position_embeddings"],
        "n_layer": official["num_hidden_layers"], "n_embd": official["hidden_size"],
        "n_head": official["num_attention_heads"], "n_kv_head": official["num_key_value_heads"],
        "experts": official["num_experts"], "expert_top_k": official["num_experts_per_tok"],
        "ffn_hidden_dim": official["moe_intermediate_size"],
        "qsa_budget": official["indexer_budget"], "qsa_index_dim": official["indexer_head_dim"],
        "qsa_rope_dim": int(official["head_dim"] * official["partial_rotary_factor"]),
        "ngram_eos_id": official["eos_token_id"],
        "ngram_buckets": official["ngram_vocab_size_base"],
        "qwen_gated_streams": True, "shared_expert": True, "text_profile": "qwen4",
    }
    for key, expected in local_fields.items():
        check("nanochat." + key, getattr(c, key), expected)
    check("nanochat.PLE layer indices", [i for i, block in enumerate(local.transformer.h) if block.ple],
          [number - 1 for number in official["ple_layer_ids"]])
    lookup = local.transformer.h[1].ple.lookup
    check("nanochat.PLE head sizes", list(lookup.sizes),
          meta["qwen4exp.ple.head_vocab_sizes"])
    check("nanochat.PLE head offsets", list(lookup.offsets),
          meta["qwen4exp.ple.head_offsets"])
    check("nanochat.PLE hash multipliers", list(lookup.factors),
          meta["qwen4exp.ple.layer_multipliers"])
    check("nanochat.PLE padded table shape", list(lookup.table.weight.shape),
          [padded_rows, official["hidden_size"] // 16])
    check("nanochat.QSA attention head dim", c.attention_head_dim, official["head_dim"])
    check("nanochat.GDN layer indices", [i for i, block in enumerate(local.transformer.h)
                                       if type(block.attn).__name__ == "GatedDeltaNet"],
          [i for i, kind in enumerate(official["layer_types"]) if kind == "linear_attention"])
    result = {
        "scope": "local Strata quantized headers vs pinned official text config; no weight-value parity",
        "status": "PASS" if all(row["status"] == "PASS" for row in comparisons) else "FAIL",
        "sources": {"compact_gguf": str(main.path), "ple_gguf": str(ple.path),
                    "official_config": str(args.official_config)},
        "comparisons": comparisons,
        "compact_architecture_metadata": meta,
        "ple_metadata": ple.metadata,
        "compact_tensor_count": len(main.tensors),
        "compact_tensor_types": dict(Counter(t.type_name for t in main.tensors)),
        "ple_tensor_count": len(ple.tensors),
        "ple_tensor_types": dict(Counter(t.type_name for t in ple.tensors)),
        "layer_indices": sorted(layers),
        "layer_0_tensors": [
            {"name": t.name, "shape": t.shape, "type": t.type_name}
            for t in main.tensors if t.name.startswith("blk.0.")
        ],
        "layer_3_tensors": [
            {"name": t.name, "shape": t.shape, "type": t.type_name}
            for t in main.tensors if t.name.startswith("blk.3.")
        ],
        "layer_1_tensors": [
            {"name": t.name, "shape": t.shape, "type": t.type_name}
            for t in main.tensors if t.name.startswith("blk.1.")
        ],
        "non_layer_tensors": [
            {"name": t.name, "shape": t.shape, "type": t.type_name}
            for t in main.tensors if not t.name.startswith("blk.")
        ],
        "ple_tensors": [
            {"name": t.name, "shape": t.shape, "type": t.type_name}
            for t in ple.tensors
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "compact_tensors": len(main.tensors),
                      "ple_tensors": len(ple.tensors), "layers": len(layers),
                      "failed": [row["name"] for row in comparisons if row["status"] != "PASS"],
                      "output": str(args.output)}))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
