"""
Build a checkpoint export plan from a nanochat checkpoint layout JSON.

This records the native nanochat checkpoint contract. The project does not
export to third-party model formats; checkpoints stay in nanochat-native names
so the whole 0-1 training/deployment path uses models trained by this project.
"""

import argparse
import json
import sys
from pathlib import Path

from nanochat.runtime.checkpoint_identity import (
    CONVERSION_METHOD_KEY,
    PARENT_CHECKPOINT_KEY,
    normalize_checkpoint_lineage,
)
from nanochat.runtime.checkpoint_manager import (
    TOKENIZER_FINGERPRINT_KEY,
    make_checkpoint_reference,
    parse_checkpoint_step,
)
from nanochat.runtime.checkpoint_metadata import (
    normalize_gpt_config_dict,
    serialize_gpt_config,
)
from nanochat.fingerprints import require_sha256_fingerprint
from nanochat.model.gpt_components import swiglu_hidden_size
from nanochat.model.gpt_config import GPTConfig, resolve_padded_vocab_size
from scripts.checkpoint.checkpoint_layout import checkpoint_exports_directory, resolve_checkpoint
from scripts.checkpoint.checkpoint_manifest import (
    canonical_payload_sha256,
    default_base_dir,
    publish_staged_artifacts,
    require_sha256,
    stage_bytes,
    utc_now,
    validate_artifact_paths,
)

PLAN_SCHEMA = "nanochat.checkpoint_export_plan.v1"
NATIVE_CONVERSION_METHOD = "nanochat_native_state_dict_copy"
SOURCE_CHECKPOINT_SHA256_KEY = "source_checkpoint_sha256"
SOURCE_LAYOUT_FINGERPRINT_KEY = "source_layout_fingerprint"
EXPORT_PLAN_FINGERPRINT_KEY = "export_plan_fingerprint"
GPT_CONFIG_FIELD_NAMES = frozenset(serialize_gpt_config(GPTConfig()))
REQUIRED_CORE_CONFIG_FIELDS = frozenset(
    {"sequence_len", "vocab_size", "n_layer", "n_head", "n_embd"}
)

TARGET_FORMATS = {
    "nanochat_native": "Native nanochat names, useful for packaging and audit manifests.",
}


def layout_fingerprint(layout):
    return canonical_payload_sha256(layout)


def export_plan_fingerprint(plan):
    return canonical_payload_sha256(plan, exclude=(EXPORT_PLAN_FINGERPRINT_KEY,))


def source_checkpoint_sha256(layout):
    files = layout.get("files")
    model_file = files.get("model") if isinstance(files, dict) else None
    digest = model_file.get("sha256") if isinstance(model_file, dict) else None
    return require_sha256(digest, "checkpoint layout files.model.sha256")


def require_source_tokenizer_fingerprint(payload, source):
    """Return the checkpoint-bound semantic tokenizer identity."""
    value = payload.get(TOKENIZER_FINGERPRINT_KEY)
    if value is None:
        raise ValueError(
            f"{source} has no {TOKENIZER_FINGERPRINT_KEY}; vocab_size equality is "
            "insufficient to establish token-id compatibility"
        )
    return require_sha256_fingerprint(value, f"{source} {TOKENIZER_FINGERPRINT_KEY}")


def read_layout(path):
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("schema") != "nanochat.checkpoint_layout.v1":
        raise ValueError(f"Unsupported layout schema: {payload.get('schema')!r}")
    tensors = payload.get("tensors")
    if not isinstance(tensors, list):
        raise ValueError(
            "Layout must include per-tensor records; rerun checkpoint_layout without --summary-only"
        )
    return payload


def tensor_by_name(layout):
    by_name = {}
    for tensor in layout.get("tensors", []):
        name = tensor.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid tensor record without a name: {tensor!r}")
        if name in by_name:
            raise ValueError(f"Duplicate tensor name in layout: {name}")
        by_name[name] = tensor
    return by_name


def layout_vocab_rows(layout, n_embd):
    """Validate and return the exact physical vocabulary rows in a layout."""
    by_name = tensor_by_name(layout)
    row_counts = {}
    for name in ("transformer.wte.weight", "lm_head.weight"):
        tensor = by_name.get(name)
        if tensor is None:
            raise ValueError(f"Checkpoint layout is missing required vocabulary tensor: {name}")
        shape = tensor.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in shape)
        ):
            raise ValueError(f"Checkpoint layout has invalid {name} shape: {shape!r}")
        if shape[1] != n_embd:
            raise ValueError(
                f"Checkpoint layout {name} width={shape[1]} does not match n_embd={n_embd}"
            )
        row_counts[name] = shape[0]
    if len(set(row_counts.values())) != 1:
        raise ValueError(
            "Checkpoint layout vocabulary tensor row mismatch: "
            + ", ".join(f"{name}={rows}" for name, rows in sorted(row_counts.items()))
        )
    return next(iter(row_counts.values()))


def model_config(layout):
    raw_config = layout.get("model_config")
    if not isinstance(raw_config, dict):
        raise ValueError("layout model_config must be an object")
    normalized = normalize_gpt_config_dict(raw_config)
    physical_rows = layout_vocab_rows(layout, normalized["n_embd"])
    expected_rows = resolve_padded_vocab_size(
        normalized["vocab_size"],
        normalized["pad_vocab_size_to"],
    )
    if physical_rows != expected_rows:
        raise ValueError(
            "Checkpoint layout vocabulary padding metadata disagrees with tensor shapes: "
            f"expected_rows={expected_rows}, layout_rows={physical_rows}"
        )
    return normalized


def normalize_target_config(config_payload, source="target config"):
    """Normalize a nanochat-native target config payload."""
    if not isinstance(config_payload, dict):
        raise ValueError(f"{source} must be an object")
    raw_config = config_payload.get("config")
    if not isinstance(raw_config, dict):
        raise ValueError(f"{source}.config must be an object")
    missing_core = sorted(REQUIRED_CORE_CONFIG_FIELDS - set(raw_config))
    if missing_core:
        raise ValueError(
            f"{source}.config is missing core GPTConfig fields: {', '.join(missing_core)}"
        )
    raw_architecture_config = {
        key: value for key, value in raw_config.items() if key in GPT_CONFIG_FIELD_NAMES
    }
    architecture_config = normalize_gpt_config_dict(raw_architecture_config)
    stored_padded_vocab_size = raw_config.get("padded_vocab_size")
    expected_padded_vocab_size = resolve_padded_vocab_size(
        architecture_config["vocab_size"],
        architecture_config["pad_vocab_size_to"],
    )
    if (
        "pad_vocab_size_to" not in raw_architecture_config
        and expected_padded_vocab_size != architecture_config["vocab_size"]
    ):
        raise ValueError(
            f"{source}.config predates authenticated vocabulary padding metadata; "
            "regenerate it from the checkpoint layout before conversion or packaging"
        )
    if stored_padded_vocab_size is not None and (
        isinstance(stored_padded_vocab_size, bool)
        or not isinstance(stored_padded_vocab_size, int)
        or stored_padded_vocab_size != expected_padded_vocab_size
    ):
        raise ValueError(
            f"{source}.config.padded_vocab_size={stored_padded_vocab_size!r} "
            "does not match the architecture-derived value "
            f"{expected_padded_vocab_size}"
        )
    normalized_payload = dict(config_payload)
    if "architecture_fingerprint" in normalized_payload:
        raise ValueError(f"{source}.architecture_fingerprint is unsupported")
    normalized_payload["config"] = {
        **raw_config,
        **architecture_config,
        "padded_vocab_size": expected_padded_vocab_size,
    }
    normalized_payload[TOKENIZER_FINGERPRINT_KEY] = require_source_tokenizer_fingerprint(
        config_payload,
        source,
    )
    for key in (SOURCE_CHECKPOINT_SHA256_KEY, SOURCE_LAYOUT_FINGERPRINT_KEY):
        normalized_payload[key] = require_sha256(config_payload.get(key), f"{source}.{key}")
    normalized_payload.update(
        normalize_checkpoint_lineage(
            config_payload,
            source=source,
        )
    )
    return normalized_payload


def conversion_lineage(layout):
    """Lineage for the converted artifact described by an export plan."""
    source = layout.get("source")
    model_tag = layout.get("model_tag")
    step = layout.get("step")
    if not isinstance(source, str) or not source:
        raise ValueError("checkpoint layout source must identify the conversion parent")
    if not isinstance(model_tag, str) or not model_tag:
        raise ValueError("checkpoint layout model_tag must identify the conversion parent")
    if step is None:
        raise ValueError("checkpoint layout step must identify the conversion parent")
    return {
        PARENT_CHECKPOINT_KEY: make_checkpoint_reference(
            source,
            model_tag,
            step,
            "sha256:" + source_checkpoint_sha256(layout),
        ),
        CONVERSION_METHOD_KEY: NATIVE_CONVERSION_METHOD,
    }


def config_int(config, key, default=None):
    value = config.get(key, default)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"model_config.{key} must be an integer, got {value!r}") from exc


def padded_vocab_size(layout, config=None):
    config = model_config(layout) if config is None else config
    physical_rows = layout_vocab_rows(layout, config_int(config, "n_embd"))
    vocab_size = config_int(config, "vocab_size")
    alignment = config_int(config, "pad_vocab_size_to")
    expected_rows = resolve_padded_vocab_size(vocab_size, alignment)
    if physical_rows != expected_rows:
        raise ValueError(
            "Checkpoint layout vocabulary rows disagree with model_config: "
            f"layout_rows={physical_rows}, expected_rows={expected_rows}"
        )
    return physical_rows


def nanochat_extension_config(layout, config=None):
    config = model_config(layout) if config is None else config
    mlp_activation = config.get("mlp_activation", "swiglu")
    return {
        "model_type": GPTConfig.MODEL_TYPE,
        "activation": "relu_squared" if mlp_activation == "relu2" else mlp_activation,
        "mlp_hidden_mult": config.get("mlp_hidden_mult"),
        "normalization": "functional_rms_norm_no_weights",
        "norm_eps": config["norm_eps"],
        "qk_norm": config.get("qk_norm", True),
        "rope_scaling": config.get("rope_scaling", "none"),
        "rope_scale": config.get("rope_scale", 1.0),
        "attention_pattern": config.get("attention_pattern", "full"),
        "local_attention_window": config.get("local_attention_window", 0),
        "global_attention_tokens": config.get("global_attention_tokens", 0),
        "rotary_base": config["rope_theta"],
    }


def target_config(layout, target_format, config=None):
    config = model_config(layout) if config is None else config
    n_embd = config_int(config, "n_embd")
    n_head = config_int(config, "n_head")
    head_dim = (n_embd // n_head) if n_embd and n_head else None
    padded_vocab = padded_vocab_size(layout, config=config)
    mlp_activation = config.get("mlp_activation", "swiglu")
    if n_embd:
        intermediate_size = (
            swiglu_hidden_size(n_embd, config.get("mlp_hidden_mult"))
            if mlp_activation == "swiglu"
            else 4 * n_embd
        )
    else:
        intermediate_size = None
    extensions = nanochat_extension_config(layout, config=config)
    lineage = conversion_lineage(layout)
    checkpoint_digest = source_checkpoint_sha256(layout)
    source_layout_digest = layout_fingerprint(layout)

    base = {
        "schema": "nanochat.target_config.v1",
        "target_format": target_format,
        "source_model_tag": layout.get("model_tag"),
        "source_step": layout.get("step"),
        TOKENIZER_FINGERPRINT_KEY: require_source_tokenizer_fingerprint(
            layout,
            "checkpoint layout",
        ),
        SOURCE_CHECKPOINT_SHA256_KEY: checkpoint_digest,
        SOURCE_LAYOUT_FINGERPRINT_KEY: source_layout_digest,
        **lineage,
        "strict_standard_compatible": False,
        "requires_custom_model": True,
        "compatibility_note": (
            "Native nanochat config; requires the nanochat model/runtime and is not a "
            "third-party standard model format."
        ),
    }
    base["config"] = {
        **config,
        "padded_vocab_size": padded_vocab,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "nanochat_extensions": extensions,
    }
    return normalize_target_config(base, source="generated target config")


def mapping(
    source, target, action="copy", status="standard", reason="", sources=None, target_shape=None
):
    item = {
        "status": status,
        "action": action,
        "target": target,
        "reason": reason,
    }
    if source is not None:
        item["source"] = source
    if sources is not None:
        item["sources"] = sources
    if target_shape is not None:
        item["target_shape"] = target_shape
    return item


def native_target_for(name, tensor=None):
    return mapping(
        name,
        name,
        reason="native nanochat checkpoint name",
        target_shape=shape_of(tensor) if tensor is not None else None,
    )


def shape_of(tensor):
    shape = tensor.get("shape")
    if isinstance(shape, list) and all(isinstance(dim, int) for dim in shape):
        return shape
    return None


def build_mappings(layout, target_format):
    if target_format not in TARGET_FORMATS:
        raise ValueError(
            f"Unknown target format {target_format!r}; valid: {sorted(TARGET_FORMATS)}"
        )
    by_name = tensor_by_name(layout)
    mappings = []

    for name in sorted(by_name):
        mappings.append(native_target_for(name, by_name[name]))
    return mappings


def count_statuses(mappings):
    counts = {}
    for item in mappings:
        status = item["status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


def plan_warnings(mappings):
    warnings = []
    statuses = count_statuses(mappings)
    if statuses.get("blocked", 0):
        warnings.append(
            "Some tensors have no mapping rule; do not run a tensor converter until these are resolved."
        )
    return warnings


def build_export_plan(layout, target_format="nanochat_native"):
    config = model_config(layout)
    mappings = build_mappings(layout, target_format)
    lineage = conversion_lineage(layout)
    checkpoint_digest = source_checkpoint_sha256(layout)
    source_layout_digest = layout_fingerprint(layout)
    statuses = count_statuses(mappings)
    blocked = statuses.get("blocked", 0)
    plan = {
        "schema": PLAN_SCHEMA,
        "generated_at": utc_now(),
        "target_format": target_format,
        "target_description": TARGET_FORMATS[target_format],
        "source": layout.get("source"),
        "model_tag": layout.get("model_tag"),
        "step": layout.get("step"),
        TOKENIZER_FINGERPRINT_KEY: require_source_tokenizer_fingerprint(
            layout,
            "checkpoint layout",
        ),
        SOURCE_CHECKPOINT_SHA256_KEY: checkpoint_digest,
        SOURCE_LAYOUT_FINGERPRINT_KEY: source_layout_digest,
        **lineage,
        "source_layout_schema": layout.get("schema"),
        "model_config": config,
        "target_config": target_config(layout, target_format, config=config),
        "summary": {
            "tensor_count": len(layout.get("tensors", [])),
            "mapping_count": len(mappings),
            "status_counts": statuses,
            "can_emit_weights": blocked == 0,
            "strict_standard_compatible": False,
            "requires_custom_model": True,
        },
        "warnings": plan_warnings(mappings),
        "mappings": mappings,
    }
    plan[EXPORT_PLAN_FINGERPRINT_KEY] = export_plan_fingerprint(plan)
    return plan


def resolve_layout_path(args):
    if args.layout and args.layout != "auto":
        return Path(args.layout), None
    checkpoint_path, _, model_tag, step = resolve_checkpoint(
        args.base_dir,
        args.source,
        model_tag=args.model_tag,
        step=args.step,
    )
    return checkpoint_exports_directory(checkpoint_path) / f"layout_{step:06d}.json", (
        checkpoint_path,
        model_tag,
        step,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Build an export mapping plan from nanochat checkpoint layout JSON"
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="",
        help="layout_*.json path; 'auto' resolves under the checkpoint tag exports directory",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=default_base_dir(),
        help="NANOCHAT_BASE_DIR for --layout auto",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="sft",
        choices=["base", "mid", "sft", "dpo", "rl"],
        help="checkpoint family for --layout auto",
    )
    parser.add_argument(
        "--model-tag", type=str, default=None, help="checkpoint model tag for --layout auto"
    )
    parser.add_argument(
        "--step",
        type=parse_checkpoint_step,
        default=None,
        help="checkpoint step (or best) for --layout auto",
    )
    parser.add_argument(
        "--target-format", choices=sorted(TARGET_FORMATS), default="nanochat_native"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="write plan JSON to this file; 'auto' writes next to layout",
    )
    parser.add_argument(
        "--config-output",
        type=str,
        default="",
        help="write only the generated target config to this file; 'auto' writes next to layout",
    )
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing plan/config outputs atomically"
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    layout_path, resolved = resolve_layout_path(args)
    early_step = args.step
    if early_step is None and resolved is not None:
        _, _, early_step = resolved
    if early_step is None and layout_path.stem.startswith("layout_"):
        raw_step = layout_path.stem.removeprefix("layout_")
        if raw_step.isdigit():
            early_step = int(raw_step)
    suffix = args.target_format.replace("_", "-")
    early_outputs = []
    for raw_output, prefix in (
        (args.output, "export_plan"),
        (args.config_output, "target_config"),
    ):
        if not raw_output:
            continue
        if raw_output != "auto":
            early_outputs.append(Path(raw_output))
        elif early_step is not None:
            early_outputs.append(
                layout_path.parent / f"{prefix}_{suffix}_{int(early_step):06d}.json"
            )
    validate_artifact_paths(
        inputs=(layout_path,),
        outputs=early_outputs,
        overwrite=args.overwrite,
    )
    layout = read_layout(layout_path)
    output_path = None
    if args.output:
        if args.output == "auto":
            step = layout.get("step")
            if step is None and resolved is not None:
                _, _, step = resolved
            filename = (
                f"export_plan_{suffix}_{int(step):06d}.json"
                if step is not None
                else f"export_plan_{suffix}.json"
            )
            output_path = layout_path.parent / filename
        else:
            output_path = Path(args.output)
    config_output_path = None
    if args.config_output:
        if args.config_output == "auto":
            step = layout.get("step")
            if step is None and resolved is not None:
                _, _, step = resolved
            filename = (
                f"target_config_{suffix}_{int(step):06d}.json"
                if step is not None
                else f"target_config_{suffix}.json"
            )
            config_output_path = layout_path.parent / filename
        else:
            config_output_path = Path(args.config_output)

    resolved_outputs = validate_artifact_paths(
        inputs=(layout_path,),
        outputs=tuple(path for path in (output_path, config_output_path) if path is not None),
        overwrite=args.overwrite,
    )
    resolved_iter = iter(resolved_outputs)
    if output_path is not None:
        output_path = next(resolved_iter)
    if config_output_path is not None:
        config_output_path = next(resolved_iter)

    plan = build_export_plan(layout, target_format=args.target_format)
    indent = 2 if args.pretty else None
    payload = json.dumps(plan, ensure_ascii=False, indent=indent, sort_keys=True)
    staged = []
    try:
        if output_path is not None:
            staged.append(
                (
                    stage_bytes(output_path, (payload + "\n").encode("utf-8")),
                    output_path,
                )
            )
        else:
            print(payload)
        if config_output_path is not None:
            config_payload = json.dumps(
                plan["target_config"],
                ensure_ascii=False,
                indent=indent,
                sort_keys=True,
            )
            staged.append(
                (
                    stage_bytes(config_output_path, (config_payload + "\n").encode("utf-8")),
                    config_output_path,
                )
            )
        if staged:
            publish_staged_artifacts(staged, overwrite=args.overwrite)
    except Exception:
        for temporary_path, _ in staged:
            temporary_path.unlink(missing_ok=True)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
