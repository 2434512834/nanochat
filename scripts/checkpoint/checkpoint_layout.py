"""
Inspect tensor layout of a native nanochat checkpoint.

This is the second layer of checkpoint export/import hygiene after
checkpoint_manifest.py. It loads a model_*.pt state_dict and records tensor
names, shapes, dtypes, parameter counts and coarse categories. Converters to
Native package/export checks should start from this layout instead of guessing names.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from nanochat.runtime.checkpoint_identity import (
    CONVERSION_METHOD_KEY,
    PARENT_CHECKPOINT_KEY,
)
from nanochat.runtime.checkpoint_manager import (
    BEST_LEGACY_VERSION_RE,
    TOKENIZER_FINGERPRINT_KEY,
    find_largest_model,
    find_last_step,
    normalize_gpt_config_for_state_dict,
    parse_checkpoint_step,
    resolve_checkpoint_artifact_paths,
    resolve_checkpoint_tag_directory,
    validate_checkpoint_model_structure,
)
from nanochat.runtime.checkpoint_metadata import normalize_checkpoint_metadata
from nanochat.fingerprints import require_sha256_fingerprint
from nanochat.model.gpt_config import GPTConfig
from scripts.checkpoint.checkpoint_manifest import (
    SOURCE_DIRS,
    atomic_write_text,
    default_base_dir,
    file_record,
    read_json,
    utc_now,
    validate_artifact_paths,
)

MODEL_RE = re.compile(r"model_(\d+)\.pt$")


def resolve_checkpoint(base_dir, source, model_tag=None, step=None):
    checkpoints_dir = Path(base_dir) / SOURCE_DIRS[source]
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir, step=step)
    tag_dir = Path(resolve_checkpoint_tag_directory(checkpoints_dir, model_tag))
    if step is None:
        step = find_last_step(tag_dir)
    model_path, meta_path, step = resolve_checkpoint_artifact_paths(tag_dir, step)
    model_path = Path(model_path)
    meta_path = Path(meta_path)
    return model_path, meta_path, model_tag, step


def checkpoint_tag_directory_for_artifact(checkpoint_path):
    """Return the stable tag directory for a numeric or immutable-best artifact."""
    checkpoint_path = Path(checkpoint_path)
    parent = checkpoint_path.parent
    if (
        parent.parent.name == "best_versions"
        and BEST_LEGACY_VERSION_RE.fullmatch(parent.name)
        and checkpoint_path.name in {"model.pt", "meta.json"}
    ):
        return parent.parent.parent
    return parent


def checkpoint_exports_directory(checkpoint_path):
    """Keep derived artifacts outside checkpoint files and best-version GC roots."""
    return checkpoint_tag_directory_for_artifact(checkpoint_path) / "exports"


def resolve_explicit_checkpoint_step(checkpoint_path, requested_step=None):
    """Bind an explicit artifact path to its immutable numeric step."""
    checkpoint_path = Path(checkpoint_path)
    numeric_match = MODEL_RE.fullmatch(checkpoint_path.name)
    best_match = (
        BEST_LEGACY_VERSION_RE.fullmatch(checkpoint_path.parent.name)
        if checkpoint_path.name == "model.pt"
        and checkpoint_path.parent.parent.name == "best_versions"
        else None
    )
    inferred = (
        int(numeric_match.group(1))
        if numeric_match is not None
        else int(best_match.group("step"))
        if best_match is not None
        else None
    )
    if requested_step == "best":
        if best_match is None:
            raise ValueError(
                "--step best with --checkpoint requires an immutable "
                "best_versions/<step>-<generation>/model.pt artifact"
            )
        return inferred
    if requested_step is not None and inferred is not None and requested_step != inferred:
        raise ValueError(
            "explicit checkpoint path step differs from --step: "
            f"path={inferred}, requested={requested_step}"
        )
    return inferred if requested_step is None else requested_step


def inferred_checkpoint_meta_path(checkpoint_path):
    """Return the conventional metadata sibling for an explicit model artifact."""
    checkpoint_path = Path(checkpoint_path)
    numeric_match = MODEL_RE.fullmatch(checkpoint_path.name)
    if numeric_match is not None:
        return checkpoint_path.with_name(f"meta_{numeric_match.group(1)}.json")
    if (
        checkpoint_path.name == "model.pt"
        and BEST_LEGACY_VERSION_RE.fullmatch(checkpoint_path.parent.name)
        and checkpoint_path.parent.parent.name == "best_versions"
    ):
        return checkpoint_path.with_name("meta.json")
    return None


def tensor_numel(tensor):
    if hasattr(tensor, "numel"):
        return int(tensor.numel())
    numel = 1
    for dim in getattr(tensor, "shape", ()):
        numel *= int(dim)
    return numel


def tensor_shape(tensor):
    return [int(dim) for dim in getattr(tensor, "shape", ())]


def tensor_dtype(tensor):
    return str(getattr(tensor, "dtype", type(tensor).__name__)).replace("torch.", "")


def tensor_nbytes(tensor):
    numel = tensor_numel(tensor)
    if hasattr(tensor, "element_size"):
        return numel * int(tensor.element_size())
    return None


def classify_tensor(name):
    if name == "transformer.wte.weight":
        return "token_embedding"
    if name == "lm_head.weight":
        return "lm_head"
    if name.startswith("transformer.h."):
        if ".attn." in name:
            return "attention"
        if ".mlp." in name:
            return "mlp"
        return "block"
    return "other"


def tensor_record(name, tensor):
    numel = tensor_numel(tensor)
    nbytes = tensor_nbytes(tensor)
    record = {
        "name": name,
        "category": classify_tensor(name),
        "shape": tensor_shape(tensor),
        "dtype": tensor_dtype(tensor),
        "numel": numel,
    }
    if nbytes is not None:
        record["bytes"] = nbytes
    return record


def summarize_state_dict(state_dict):
    tensors = [tensor_record(name, tensor) for name, tensor in sorted(state_dict.items())]
    dtype_counts = {}
    category_counts = {}
    total_params = 0
    total_bytes = 0
    known_bytes = True
    for record in tensors:
        total_params += record["numel"]
        dtype_counts[record["dtype"]] = dtype_counts.get(record["dtype"], 0) + record["numel"]
        category = record["category"]
        category_counts.setdefault(category, {"tensors": 0, "numel": 0, "bytes": 0})
        category_counts[category]["tensors"] += 1
        category_counts[category]["numel"] += record["numel"]
        if "bytes" in record:
            total_bytes += record["bytes"]
            category_counts[category]["bytes"] += record["bytes"]
        else:
            known_bytes = False
            category_counts[category].pop("bytes", None)
    summary = {
        "tensor_count": len(tensors),
        "total_params": total_params,
        "dtype_counts": dtype_counts,
        "category_counts": category_counts,
    }
    if known_bytes:
        summary["total_bytes"] = total_bytes
    return summary, tensors


def load_state_dict(path, map_location="cpu"):
    from nanochat.common import safe_torch_load

    return safe_torch_load(path, map_location=map_location)


def build_layout(
    checkpoint_path, meta_path=None, source=None, model_tag=None, step=None, summary_only=False
):
    checkpoint_path = Path(checkpoint_path)
    if model_tag is None:
        model_tag = checkpoint_path.parent.name
    checkpoint_record_before = file_record(checkpoint_path, include_sha256=True)
    meta_record_before = file_record(meta_path, include_sha256=True) if meta_path else None
    meta = {}
    raw_meta = {}
    meta_error = None
    if meta_path:
        raw_meta, meta_error = read_json(meta_path)
        raw_meta = raw_meta or {}
        meta = raw_meta
        if meta_error is None:
            meta = normalize_checkpoint_metadata(meta, source=str(meta_path))
            tokenizer_identity = meta.get(TOKENIZER_FINGERPRINT_KEY)
            if tokenizer_identity is not None:
                require_sha256_fingerprint(
                    tokenizer_identity,
                    f"{meta_path} {TOKENIZER_FINGERPRINT_KEY}",
                )
    state_dict = load_state_dict(checkpoint_path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Expected checkpoint state_dict to be a dict, got {type(state_dict).__name__}"
        )
    raw_model_config = raw_meta.get("model_config")
    if meta_error is None and isinstance(raw_model_config, dict):
        resolved_model_config = normalize_gpt_config_for_state_dict(
            raw_model_config,
            state_dict,
            source=str(checkpoint_path),
        )
        meta["model_config"] = resolved_model_config
        validate_checkpoint_model_structure(
            state_dict,
            GPTConfig(**resolved_model_config),
            source=str(checkpoint_path),
        )
    summary, tensors = summarize_state_dict(state_dict)
    checkpoint_record_after = file_record(checkpoint_path, include_sha256=True)
    meta_record_after = file_record(meta_path, include_sha256=True) if meta_path else None
    if checkpoint_record_before != checkpoint_record_after:
        raise RuntimeError("checkpoint changed while its tensor layout was being loaded")
    if meta_record_before != meta_record_after:
        raise RuntimeError("checkpoint metadata changed while its layout was being loaded")
    payload = {
        "schema": "nanochat.checkpoint_layout.v1",
        "generated_at": utc_now(),
        "source": source,
        "model_tag": model_tag,
        "step": step,
        "files": {
            # Export/conversion must bind to checkpoint content, not only to a
            # model tag and filename that another artifact could reuse.
            "model": checkpoint_record_after,
            "meta": meta_record_after,
        },
        "meta_error": meta_error,
        "model_config": meta.get("model_config"),
        TOKENIZER_FINGERPRINT_KEY: meta.get(TOKENIZER_FINGERPRINT_KEY),
        PARENT_CHECKPOINT_KEY: meta.get(PARENT_CHECKPOINT_KEY),
        CONVERSION_METHOD_KEY: meta.get(CONVERSION_METHOD_KEY),
        "user_config": meta.get("user_config"),
        "summary": summary,
    }
    if not summary_only:
        payload["tensors"] = tensors
    return payload


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Inspect tensor layout of a native nanochat checkpoint"
    )
    parser.add_argument(
        "--base-dir", type=str, default=default_base_dir(), help="NANOCHAT_BASE_DIR to inspect"
    )
    parser.add_argument(
        "--source", type=str, default="sft", choices=sorted(SOURCE_DIRS), help="checkpoint family"
    )
    parser.add_argument("--model-tag", type=str, default=None, help="checkpoint model tag")
    parser.add_argument(
        "--step", type=parse_checkpoint_step, default=None, help="checkpoint step (or best)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="explicit model_*.pt path; bypasses source/model-tag lookup",
    )
    parser.add_argument(
        "--meta", type=str, default="", help="explicit meta_*.json path with --checkpoint"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="write layout JSON to this path; 'auto' writes layout_<step>.json under the checkpoint tag exports directory",
    )
    parser.add_argument("--summary-only", action="store_true", help="omit per-tensor records")
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing layout atomically"
    )
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        meta_path = Path(args.meta) if args.meta else inferred_checkpoint_meta_path(checkpoint_path)
        source = args.source
        model_tag = args.model_tag or checkpoint_tag_directory_for_artifact(checkpoint_path).name
        try:
            step = resolve_explicit_checkpoint_step(checkpoint_path, args.step)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        checkpoint_path, meta_path, model_tag, step = resolve_checkpoint(
            args.base_dir,
            args.source,
            model_tag=args.model_tag,
            step=args.step,
        )
        source = args.source
    output_path = None
    if args.output:
        if args.output == "auto":
            if step is None:
                parser.error("--output auto requires a known checkpoint step")
            output_path = checkpoint_exports_directory(checkpoint_path) / f"layout_{step:06d}.json"
        else:
            output_path = Path(args.output)
        (output_path,) = validate_artifact_paths(
            inputs=(checkpoint_path, meta_path),
            outputs=(output_path,),
            overwrite=args.overwrite,
        )
    layout = build_layout(
        checkpoint_path,
        meta_path=meta_path,
        source=source,
        model_tag=model_tag,
        step=step,
        summary_only=args.summary_only,
    )
    indent = 2 if args.pretty else None
    payload = json.dumps(layout, ensure_ascii=False, indent=indent)
    if args.output:
        atomic_write_text(
            output_path,
            payload + "\n",
            overwrite=args.overwrite,
        )
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
