"""Strict Qwen4 text checkpoint mapping and completeness gate.

This tool never substitutes initialized local weights for missing official data.
The metadata-only report remains UNVERIFIED until every required tensor is read
from a pinned official checkpoint and mapped with shape, dtype, and value checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from nanochat.gpt import GPT, GPTConfig


def model_from_official_config(raw: dict) -> GPT:
    text = raw["text_config"]
    config = GPTConfig(
        sequence_len=text["max_position_embeddings"],
        vocab_size=text["vocab_size"],
        n_layer=text["num_hidden_layers"],
        n_head=text["num_attention_heads"],
        n_kv_head=text["num_key_value_heads"],
        n_embd=text["hidden_size"],
        ffn_hidden_dim=text["moe_intermediate_size"],
        ffn_activation="swiglu",
        experts=text["num_experts"],
        expert_top_k=text["num_experts_per_tok"],
        shared_expert=True,
        qwen_gated_streams=True,
        text_profile="qwen4", attention_layout="grouped-qsa",
        qsa_budget=text["indexer_budget"],
        qsa_index_dim=text["indexer_head_dim"],
        qsa_rope_dim=int(text["head_dim"] * text["partial_rotary_factor"]),
        qsa_reference_graph=True,
        qsa_tie_policy="upstream",
        ngram_buckets=text["ngram_vocab_size_base"],
        ngram_eos_id=text["eos_token_id"],
        compute_dtype="bfloat16",
    )
    with torch.device("meta"):
        return GPT(config).to(dtype=torch.bfloat16)


def build_mapping(text: dict, source_keys: set[str], target: dict):
    """Build a complete text-only map without reading or fabricating values."""
    plan: dict[str, dict] = {}
    planned_constants: dict[str, str] = {}
    excluded_targets = {
        "resid_lambdas", "x0_lambdas", "smear_gate.weight", "smear_lambda", "backout_lambda",
    }
    official_text = {key for key in source_keys
                     if key.startswith("model.language_model.") or key == "lm_head.weight"}

    def bind(dst: str, sources: str | list[str], transform: str = "identity", **details):
        names = [sources] if isinstance(sources, str) else sources
        if dst in plan:
            raise ValueError(f"Duplicate target mapping: {dst}")
        plan[dst] = {"sources": names, "transform": transform, **details}

    def hc(src: str, dst: str, inject: bool):
        bind(f"{dst}.scale", f"{src}.hc_norm.weight", "one_plus_grouped_norm",
             shape=[4, text["hidden_size"]])
        bind(f"{dst}.down.weight", f"{src}.input_mix_weight_down.weight")
        bind(f"{dst}.up.weight", f"{src}.input_mix_weight_up.weight")
        if inject:
            bind(f"{dst}.inject.weight", f"{src}.block_inject_weight.weight")

    bind("transformer.wte.weight", "model.language_model.embed_tokens.weight")
    bind("lm_head.weight", "lm_head.weight")
    hc("model.language_model.hyper_connection_mixer", "stream_readout", False)
    for layer in range(text["num_hidden_layers"]):
        src = f"model.language_model.layers.{layer}"
        dst = f"transformer.h.{layer}"
        hc(src + ".attn_hyper_connection", dst + ".attn_stream", True)
        hc(src + ".mlp_hyper_connection", dst + ".mlp_stream", True)
        a, b = src + ".mlp", dst + ".mlp"
        bind(b + ".router.weight", a + ".gate.weight")
        bind(b + ".shared_gate.weight", a + ".shared_expert_gate.weight")
        for official, local in (("gate_proj", "c_gate"), ("up_proj", "c_fc"),
                                ("down_proj", "c_proj")):
            bind(f"{b}.shared.{local}.weight", f"{a}.shared_expert.{official}.weight")
        experts_gate = a + ".experts.gate_up_proj"
        experts_down = a + ".experts.down_proj"
        for expert in range(text["num_experts"]):
            e = f"{b}.experts.{expert}"
            bind(e + ".c_gate.weight", experts_gate, "expert_gate_slice", expert=expert,
                 source_slice=[expert, [0, text["moe_intermediate_size"]]])
            bind(e + ".c_fc.weight", experts_gate, "expert_up_slice", expert=expert,
                 source_slice=[expert, [text["moe_intermediate_size"], 2 * text["moe_intermediate_size"]]])
            bind(e + ".c_proj.weight", experts_down, "expert_down_slice", expert=expert,
                 source_slice=[expert, "all"])
        if (layer + 1) % text["full_attention_interval"]:
            a, b = src + ".linear_attn", dst + ".attn"
            for official, local in (("in_proj_qkv.weight", "qkv.weight"),
                                    ("in_proj_z.weight", "gate.weight"),
                                    ("out_proj.weight", "c_proj.weight")):
                bind(f"{b}.{local}", f"{a}.{official}")
            bind(b + ".rates.weight", [a + ".in_proj_a.weight", a + ".in_proj_b.weight"],
                 "concat_decay_beta")
            bind(b + ".taps", a + ".conv1d.weight", "squeeze_conv_channel")
            bind(b + ".decay_bias", a + ".dt_bias", "prepend_unit_axis")
            bind(b + ".decay_log_scale", a + ".A_log", "prepend_unit_axis")
            bind(b + ".output_scale", a + ".norm.weight", "prepend_unit_axis")
        else:
            a, b = src + ".self_attn", dst + ".attn"
            bind(b + ".c_q.weight", a + ".q_proj.weight", "qsa_interleaved_query",
                 source_slice={"axis": 0, "period": 2 * text["head_dim"],
                               "offset": 0, "width": text["head_dim"],
                               "groups": text["num_attention_heads"]})
            bind(b + ".gate.weight", a + ".q_proj.weight", "qsa_interleaved_gate",
                 source_slice={"axis": 0, "period": 2 * text["head_dim"],
                               "offset": text["head_dim"], "width": text["head_dim"],
                               "groups": text["num_attention_heads"]})
            for official, local in (("k_proj.weight", "c_k.weight"),
                                    ("v_proj.weight", "c_v.weight"),
                                    ("o_proj.weight", "c_proj.weight")):
                bind(f"{b}.{local}", f"{a}.{official}")
            bind(b + ".attention_q_scale", a + ".q_norm.weight", "one_plus_prepend_axis")
            bind(b + ".attention_k_scale", a + ".k_norm.weight", "one_plus_prepend_axis")
            indexer = a + ".indexer"
            bind(b + ".index_q.weight", indexer + ".index_qk_proj.weight", "index_query_slice",
                 source_slice=[0, text["indexer_n_heads"] * text["indexer_head_dim"]])
            bind(b + ".index_k.weight", indexer + ".index_qk_proj.weight", "index_key_slice",
                 source_slice=[text["indexer_n_heads"] * text["indexer_head_dim"],
                               (text["indexer_n_heads"] + text["indexer_kv_heads"]) * text["indexer_head_dim"]])
            bind(b + ".query_scale", indexer + ".q_layernorm.weight", "one_plus_prepend_axis")
            bind(b + ".key_scale", indexer + ".k_layernorm.weight", "one_plus_prepend_axis")
        if layer + 1 in text["ple_layer_ids"]:
            a, b = src + ".ple", dst + ".ple"
            for official, local in (("key_proj.weight", "key.weight"),
                                    ("value_proj.weight", "value.weight")):
                bind(f"{b}.{local}", f"{a}.{official}")
            for official, local in (("norm_key.weight", "norm_key"),
                                    ("norm_query.weight", "norm_query"),
                                    ("norm_conv.weight", "norm_conv")):
                bind(f"{b}.{local}", f"{a}.{official}", "one_plus_grouped_norm",
                     shape=[4, text["hidden_size"]])
            bind(b + ".taps", a + ".conv1d.weight", "squeeze_and_transpose_conv")
            shard_prefix = a + ".ple_embedding.ngram_embedding.shard_"
            shards = sorted((key for key in official_text if key.startswith(shard_prefix)),
                            key=lambda key: int(key[len(shard_prefix):].split(".")[0]))
            bind(b + ".lookup.table.weight", shards, "concatenate_ple_shards")
            for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                official = a + ".ple_embedding." + name
                planned_constants[official] = f"{b}.lookup.{name} (derived non-state constant)"

    target_keys = set(target)
    missing_sources = sorted(official_text - {s for row in plan.values() for s in row["sources"]}
                             - set(planned_constants))
    unexpected_sources = sorted(({s for row in plan.values() for s in row["sources"]}
                                 | set(planned_constants)) - official_text)
    missing_targets = sorted(target_keys - set(plan) - excluded_targets)
    unexpected_targets = sorted(set(plan) - target_keys)
    duplicate_sources = sorted(k for k, count in Counter(
        s for row in plan.values() for s in row["sources"]).items()
                               if count > 1 and not (k.endswith("gate_up_proj") or
                                                     k.endswith("experts.down_proj") or
                                                     k.endswith("q_proj.weight") or
                                                     k.endswith("index_qk_proj.weight")))
    fanout_errors = []
    for layer in range(text["num_hidden_layers"]):
        base = f"model.language_model.layers.{layer}.mlp.experts"
        for suffix, transforms in (("gate_up_proj", ("expert_gate_slice", "expert_up_slice")),
                                   ("down_proj", ("expert_down_slice",))):
            source = base + "." + suffix
            actual = {(row.get("expert"), row["transform"]) for row in plan.values()
                      if row["sources"] == [source]}
            expected = {(expert, transform) for expert in range(text["num_experts"])
                        for transform in transforms}
            if actual != expected:
                fanout_errors.append(source)
    return plan, planned_constants, excluded_targets, {
        "missing_sources": missing_sources, "unexpected_sources": unexpected_sources,
        "missing_targets": missing_targets, "unexpected_targets": unexpected_targets,
        "duplicate_sources": duplicate_sources,
        "fanout_errors": fanout_errors,
    }


def read_safetensors_header(path: Path):
    with path.open("rb") as stream:
        first = stream.read(8)
        if len(first) != 8:
            raise ValueError("Safetensors header is truncated before length")
        size = struct.unpack("<Q", first)[0]
        if size > 32_000_000:
            raise ValueError(f"Safetensors header too large: {size}")
        payload = stream.read(size)
        if len(payload) != size:
            raise ValueError("Safetensors header is truncated")
    return json.loads(payload), size


def inspect_headers(directory: Path, index: dict):
    all_tensors = {}
    reports = []
    for shard in sorted(set(index["weight_map"].values())):
        path = directory / f"{shard}.header.bin"
        if not path.is_file():
            reports.append({"shard": shard, "error": "header missing"})
            continue
        header, header_size = read_safetensors_header(path)
        tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        indexed = {key for key, filename in index["weight_map"].items() if filename == shard}
        overlaps = sorted(set(tensors) & set(all_tensors))
        reports.append({"shard": shard, "header_bytes": header_size,
                        "sha256_partial_file": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "header_tensor_count": len(tensors), "indexed_tensor_count": len(indexed),
                        "unexpected": sorted(set(tensors) - indexed),
                        "missing": sorted(indexed - set(tensors)), "overlaps": overlaps})
        all_tensors.update(tensors)
    return all_tensors, reports


def transformed_shape(row: dict, headers: dict, text: dict):
    sources = [headers[key]["shape"] for key in row["sources"]]
    transform = row["transform"]
    one = sources[0] if sources else []
    if transform == "identity":
        return one
    if transform in ("one_plus_grouped_norm",):
        return row["shape"] if len(one) == 1 and one[0] == row["shape"][0] * row["shape"][1] else None
    if transform in ("one_plus_prepend_axis", "prepend_unit_axis"):
        return [1, *one]
    if transform == "squeeze_conv_channel":
        return [one[0], one[2]] if len(one) == 3 and one[1] == 1 else None
    if transform == "squeeze_and_transpose_conv":
        return [one[2], one[0]] if len(one) == 3 and one[1] == 1 else None
    if transform == "concat_decay_beta":
        return [sources[0][0] + sources[1][0], sources[0][1]] if len(sources) == 2 and sources[0][1:] == sources[1][1:] else None
    if transform in ("expert_gate_slice", "expert_up_slice"):
        width = text["moe_intermediate_size"]
        return [width, one[2]] if one[:2] == [text["num_experts"], 2 * width] else None
    if transform == "expert_down_slice":
        return one[1:] if one[0] == text["num_experts"] else None
    if transform in ("qsa_interleaved_query", "qsa_interleaved_gate"):
        return [one[0] // 2, one[1]] if len(one) == 2 and one[0] == 2 * text["num_attention_heads"] * text["head_dim"] else None
    if transform == "index_query_slice":
        return [text["indexer_n_heads"] * text["indexer_head_dim"], one[1]] if len(one) == 2 else None
    if transform == "index_key_slice":
        return [text["indexer_kv_heads"] * text["indexer_head_dim"], one[1]] if len(one) == 2 else None
    if transform == "concatenate_ple_shards":
        return [sum(shape[0] for shape in sources), sources[0][1]] if sources and all(
            len(shape) == 2 and shape[1] == sources[0][1] for shape in sources) else None
    raise ValueError(f"Unknown transform: {transform}")


def validate_fanout_slices(plan: dict, headers: dict, text: dict):
    """Prove repeated source tensors are partitioned by disjoint element slices."""
    grouped: dict[str, list[dict]] = {}
    for row in plan.values():
        for source in row["sources"]:
            grouped.setdefault(source, []).append(row)
    errors = []
    checked = 0
    for source, rows in grouped.items():
        if len(rows) == 1:
            continue
        shape = headers.get(source, {}).get("shape")
        if shape is None:
            errors.append(f"{source}: no official shape")
            continue
        if source.endswith(".experts.gate_up_proj"):
            n, width = text["num_experts"], text["moe_intermediate_size"]
            expected = {(expert, kind, tuple(bounds))
                        for expert in range(n)
                        for kind, bounds in (("expert_gate_slice", (0, width)),
                                             ("expert_up_slice", (width, 2 * width)))}
            actual = set()
            for row in rows:
                item = row.get("source_slice")
                if not (isinstance(item, list) and len(item) == 2 and isinstance(item[1], list)):
                    errors.append(f"{source}: invalid expert gate/up source_slice")
                    continue
                actual.add((item[0], row["transform"], tuple(item[1])))
            valid = shape[:2] == [n, 2 * width] and len(rows) == len(expected) and actual == expected
        elif source.endswith(".experts.down_proj"):
            n = text["num_experts"]
            expected = {(expert, "expert_down_slice") for expert in range(n)}
            actual = {(row.get("expert"), row["transform"]) for row in rows
                      if row.get("source_slice") == [row.get("expert"), "all"]}
            valid = shape[0] == n and len(rows) == len(expected) and actual == expected
        elif source.endswith(".indexer.index_qk_proj.weight"):
            split = text["indexer_n_heads"] * text["indexer_head_dim"]
            total = split + text["indexer_kv_heads"] * text["indexer_head_dim"]
            expected = {("index_query_slice", (0, split)),
                        ("index_key_slice", (split, total))}
            actual = {(row["transform"], tuple(row.get("source_slice", []))) for row in rows}
            valid = shape[0] == total and len(rows) == 2 and actual == expected
        elif source.endswith(".self_attn.q_proj.weight"):
            width, heads = text["head_dim"], text["num_attention_heads"]
            expected = {("qsa_interleaved_query", 0), ("qsa_interleaved_gate", width)}
            actual = set()
            for row in rows:
                selection = row.get("source_slice") or {}
                if not isinstance(selection, dict):
                    errors.append(f"{source}: invalid QSA source_slice")
                    continue
                if (selection.get("axis"), selection.get("period"), selection.get("width"),
                        selection.get("groups")) != (0, 2 * width, width, heads):
                    errors.append(f"{source}: invalid QSA row layout")
                actual.add((row["transform"], selection.get("offset")))
            valid = shape[0] == 2 * width * heads and len(rows) == 2 and actual == expected
        else:
            errors.append(f"{source}: ambiguous repeated source")
            continue
        checked += 1
        if not valid:
            errors.append(f"{source}: overlapping or incomplete source partition")
    return errors, checked


def transform_tensor(row: dict, source_tensors: dict[str, torch.Tensor],
                     text: dict, *, expected_shape: list[int] | None = None,
                     expected_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Materialize one manifest row from actual official tensors, without dtype casts.

    The caller must supply every named source from the pinned checkpoint. Missing
    sources, incompatible dimensions, and mismatched output values are errors.
    Slices are cloned so a streaming caller may release its source shard.
    """
    names = row["sources"]
    if not names or any(name not in source_tensors for name in names):
        raise KeyError(f"Missing official source for {names}")
    tensors = [source_tensors[name] for name in names]
    if row.get("source_shapes") is not None:
        for name, tensor, shape in zip(names, tensors, row["source_shapes"], strict=True):
            if list(tensor.shape) != shape:
                raise ValueError(f"Official source shape mismatch for {name}: {list(tensor.shape)} != {shape}")
    if row.get("source_dtypes") is not None:
        dtype_names = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}
        for name, tensor, dtype_name in zip(names, tensors, row["source_dtypes"], strict=True):
            if tensor.dtype != dtype_names.get(dtype_name):
                raise TypeError(f"Official source dtype mismatch for {name}: {tensor.dtype} != {dtype_name}")
    if any(tensor.dtype != tensors[0].dtype for tensor in tensors):
        raise TypeError(f"Mixed official source dtypes for {names}")
    kind = row["transform"]
    tensor = tensors[0]
    if kind == "identity":
        result = tensor
    elif kind == "one_plus_grouped_norm":
        result = (tensor.float() + 1).reshape(row["shape"])
    elif kind == "one_plus_prepend_axis":
        result = (tensor.float() + 1).unsqueeze(0)
    elif kind == "prepend_unit_axis":
        result = tensor.unsqueeze(0)
    elif kind == "squeeze_conv_channel":
        if tensor.ndim != 3 or tensor.shape[1] != 1:
            raise ValueError(f"Expected depthwise [channels,1,taps] for {names}")
        result = tensor[:, 0, :]
    elif kind == "squeeze_and_transpose_conv":
        if tensor.ndim != 3 or tensor.shape[1] != 1:
            raise ValueError(f"Expected depthwise [channels,1,taps] for {names}")
        result = tensor[:, 0, :].T
    elif kind == "concat_decay_beta":
        if len(tensors) != 2 or tensors[0].shape[1:] != tensors[1].shape[1:]:
            raise ValueError(f"Cannot concatenate GDN decay and beta for {names}")
        result = torch.cat(tensors, 0)
    elif kind in ("expert_gate_slice", "expert_up_slice", "expert_down_slice"):
        expert = row["expert"]
        if tensor.ndim != 3 or tensor.shape[0] != text["num_experts"]:
            raise ValueError(f"Invalid packed expert tensor for {names}")
        width = text["moe_intermediate_size"]
        if kind == "expert_down_slice":
            result = tensor[expert]
        else:
            if tensor.shape[1] != 2 * width:
                raise ValueError(f"Invalid packed gate/up width for {names}")
            result = (tensor[expert, :width] if kind == "expert_gate_slice"
                      else tensor[expert, width:])
    elif kind in ("qsa_interleaved_query", "qsa_interleaved_gate"):
        heads, width = text["num_attention_heads"], text["head_dim"]
        if tensor.ndim != 2 or tensor.shape[0] != 2 * heads * width:
            raise ValueError(f"Invalid interleaved QSA projection for {names}")
        result = tensor.reshape(heads, 2, width, tensor.shape[1])[:,
                        0 if kind == "qsa_interleaved_query" else 1].reshape(heads * width, tensor.shape[1])
    elif kind in ("index_query_slice", "index_key_slice"):
        split = text["indexer_n_heads"] * text["indexer_head_dim"]
        total = split + text["indexer_kv_heads"] * text["indexer_head_dim"]
        if tensor.ndim != 2 or tensor.shape[0] != total:
            raise ValueError(f"Invalid combined index Q/K projection for {names}")
        result = tensor[:split] if kind == "index_query_slice" else tensor[split:]
    elif kind == "concatenate_ple_shards":
        if any(item.ndim != 2 or item.shape[1] != tensor.shape[1] for item in tensors):
            raise ValueError("PLE shards have incompatible widths")
        result = torch.cat(tensors, 0)
    else:
        raise ValueError(f"Unsupported mapping transform: {kind}")
    if expected_shape is not None and list(result.shape) != list(expected_shape):
        raise ValueError(f"Mapped shape {list(result.shape)} != {expected_shape} for {names}")
    if expected_dtype is not None and result.dtype != expected_dtype:
        raise TypeError(f"Mapped dtype {result.dtype} != {expected_dtype} for {names}")
    # torch.cat already owns its output; cloning the 38 GiB PLE table would
    # require another complete allocation.
    return result if kind == "concatenate_ple_shards" else result.contiguous().clone()


def install_mapped_parameter(model: nn.Module, target_name: str, mapped: torch.Tensor,
                             *, expected_shape: list[int],
                             expected_dtype: torch.dtype) -> None:
    """Replace only a named reference-model parameter with a checked mapped tensor.

    FP32 norm scales intentionally replace default BF16 parameters in a dedicated
    parity instance. This function does not alter GPT construction or training.
    """
    parent_name, _, parameter_name = target_name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    original = parent._parameters.get(parameter_name)
    if original is None:
        raise KeyError(f"No local parameter for {target_name}")
    if list(original.shape) != list(expected_shape) or list(mapped.shape) != list(expected_shape):
        raise ValueError(f"Shape mismatch while installing {target_name}")
    if mapped.dtype != expected_dtype:
        raise TypeError(f"Dtype mismatch while installing {target_name}: {mapped.dtype}")
    parent._parameters[parameter_name] = nn.Parameter(mapped, requires_grad=original.requires_grad)


def mapped_dtype(row: dict, source_dtype: str) -> str:
    if source_dtype == "UNKNOWN":
        return "UNVERIFIED"
    if row["transform"] in ("one_plus_grouped_norm", "one_plus_prepend_axis"):
        if source_dtype not in ("BF16", "F32"):
            raise TypeError(f"Cannot add an FP32 norm offset to {source_dtype}")
        return "torch.float32"
    return {"BF16": "torch.bfloat16", "F32": "torch.float32"}.get(source_dtype, "UNSUPPORTED")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-target-keys", action="store_true")
    args = parser.parse_args()
    raw_config = json.loads(args.config.read_text(encoding="utf-8"))
    index = json.loads(args.index.read_text(encoding="utf-8"))
    model = model_from_official_config(raw_config)
    target = model.state_dict()
    if args.print_target_keys:
        for key in sorted(target):
            print(key, tuple(target[key].shape), str(target[key].dtype))
        return 0
    source_keys = set(index["weight_map"])
    text_keys = {key for key in source_keys if key.startswith("model.language_model.") or key == "lm_head.weight"}
    text = raw_config["text_config"]
    plan, constants, excluded, problems = build_mapping(text, source_keys, target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    headers, header_reports = inspect_headers(args.index.parent, index)
    fanout_slice_errors, fanout_source_count = validate_fanout_slices(plan, headers, text)
    problems["fanout_slice_errors"] = fanout_slice_errors
    mtp_keys = sorted(key for key in source_keys if key.startswith("mtp."))
    vision_keys = sorted(key for key in source_keys if key.startswith("model.visual."))
    other_keys = sorted(source_keys - text_keys - set(mtp_keys) - set(vision_keys))
    ple_report_path = args.output.with_name("ple_constant_mapping.json")
    ple_report = (json.loads(ple_report_path.read_text(encoding="utf-8"))
                  if ple_report_path.is_file() else None)
    transfer_path = args.output.with_name("transfer_probe.json")
    transfer_probe = (json.loads(transfer_path.read_text(encoding="utf-8"))
                      if transfer_path.is_file() else None)
    norm_path = args.output.with_name("norm_forward_probe.json")
    norm_probe = (json.loads(norm_path.read_text(encoding="utf-8"))
                  if norm_path.is_file() else None)
    header_complete = (len(headers) == len(source_keys) and all(
        not any(row.get(key) for key in ("error", "unexpected", "missing", "overlaps"))
        for row in header_reports))
    shape_errors = []
    dtype_errors = []
    rows_checked = 0
    for dst, row in plan.items():
        if dst not in target or any(source not in headers for source in row["sources"]):
            continue
        expected_shape = transformed_shape(row, headers, text)
        actual_shape = list(target[dst].shape)
        if expected_shape != actual_shape:
            shape_errors.append({"target": dst, "sources": row["sources"],
                                 "source_shapes": [headers[s]["shape"] for s in row["sources"]],
                                 "expected": expected_shape, "local": actual_shape})
        for source in row["sources"]:
            source_dtype = headers[source]["dtype"]
            effective_dtype = mapped_dtype(row, source_dtype)
            if effective_dtype == "UNSUPPORTED" or (effective_dtype != str(target[dst].dtype)
                    and row["transform"] not in ("one_plus_grouped_norm", "one_plus_prepend_axis")):
                dtype_errors.append({"source": source, "source_dtype": source_dtype,
                                     "target": dst, "declared_local_dtype": str(target[dst].dtype),
                                     "effective_mapped_dtype": effective_dtype})
        rows_checked += 1
    manifest = args.output.with_name("weight_mapping_manifest.jsonl")
    with manifest.open("w", encoding="utf-8") as stream:
        for dst, row in sorted(plan.items()):
            source_dtype = headers[row["sources"][0]]["dtype"] if all(
                source in headers for source in row["sources"]) else "UNKNOWN"
            stream.write(json.dumps({"target": dst, "target_shape": list(target[dst].shape)
                                     if dst in target else None,
                                     "target_dtype": mapped_dtype(row, source_dtype),
                                     "declared_local_dtype": str(target[dst].dtype)
                                     if dst in target else None,
                                     "source_dtype": source_dtype,
                                     "source_shapes": [headers[source]["shape"] for source in row["sources"]]
                                     if all(source in headers for source in row["sources"]) else None,
                                     "source_dtypes": [headers[source]["dtype"] for source in row["sources"]]
                                     if all(source in headers for source in row["sources"]) else None,
                                     **row}, ensure_ascii=False) + "\n")
    structural = not any(problems.values())
    header_status = "PASS" if header_complete else "UNVERIFIED"
    shape_status = "PASS" if header_complete and structural and not shape_errors else (
        "FAIL" if shape_errors else "UNVERIFIED")
    dtype_status = "PASS" if header_complete and structural and not dtype_errors else (
        "FAIL" if dtype_errors else "UNVERIFIED")
    result = {
        "gate": "qwen4_weight_mapping_gate",
        "status": "UNVERIFIED",
        "counts": {"official_all_keys": len(source_keys), "official_text_keys": len(text_keys),
                   "official_mtp_keys_excluded": len(mtp_keys),
                   "official_vision_keys_excluded": len(vision_keys),
                   "official_other_keys": len(other_keys),
                   "target_state_keys": len(target), "mapped_target_keys": len(plan),
                   "planned_constant_source_keys": len(constants), "excluded_local_only_keys": len(excluded),
                   "header_tensor_keys": len(headers), "shape_checked_target_keys": rows_checked,
                   "fanout_sources_checked": fanout_source_count,
                   "fp32_reparameterized_norm_scales": sum(
                       row["transform"] in ("one_plus_grouped_norm", "one_plus_prepend_axis")
                       for row in plan.values())},
        "structural_key_coverage": "PASS" if structural else "FAIL",
        "problems": problems,
        "excluded_local_only_keys": sorted(excluded),
        "planned_constant_checks": constants,
        "ple_constant_value_check": (ple_report or {}).get("status", "UNVERIFIED"),
        "norm_primitive_probe": (norm_probe or {}).get("official_vs_fp32_local", "UNVERIFIED"),
        "transfer_probe": ({"received_bytes": transfer_probe["received_bytes"],
                            "elapsed_seconds": transfer_probe["elapsed_seconds"],
                            "estimated_full_transfer_hours_at_probe_rate": transfer_probe[
                                "estimated_full_transfer_hours_at_probe_rate"]}
                           if transfer_probe else "UNVERIFIED"),
        "scope": {
            "included": "The 40-layer main text language model and its LM head",
            "excluded_vision": "333 model.visual.* tensors do not participate in token-only forward",
            "excluded_mtp": "31 mtp.* tensors form the separate draft head; MTP text drafting and training remain UNVERIFIED",
            "other_unclassified_keys": other_keys,
        },
        "header_index_check": header_status,
        "header_reports": header_reports,
        "checks": {"shape": shape_status, "dtype": dtype_status,
                   "source_and_effective_target_dtype": dtype_status, "value": "UNVERIFIED"},
        "norm_reparameterization": "Official BF16 zero-centered RMSNorm weights are converted to FP32 before adding 1; dedicated parity loader must retain the mapped FP32 scale parameters.",
        "shape_errors": shape_errors[:100], "shape_error_count": len(shape_errors),
        "dtype_errors": dtype_errors[:100], "dtype_error_count": len(dtype_errors),
        "manifest": str(manifest),
        "blockers": ["No complete official tensor shards supplied; mapped tensor values are unverified",
                     "The BF16 PLE table alone is 40,960,917,504 bytes and exceeds local RAM and GPU memory",
                     "No full reference instance has installed all 124 FP32 norm reparameterizations",
                     "MTP draft head is outside main-text mapping scope and remains unverified",
                     "No same-weight official forward test has run"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
