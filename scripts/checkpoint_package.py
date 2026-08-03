"""
Package converted nanochat checkpoints into a distributable directory.

This script does not convert tensors. It gathers the native state_dict, target
config, conversion metadata, export plan and a complete tokenizer bundle into a
verified nanochat-native distribution layout.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from nanochat.checkpoint_manager import (
    CONVERSION_METHOD_KEY,
    PARENT_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    normalize_checkpoint_lineage,
    normalize_gpt_config_for_state_dict,
    parse_checkpoint_step,
    validate_checkpoint_lineage,
    validate_checkpoint_model_structure,
)
from nanochat.fingerprints import (
    strict_json_loads,
    tokenizer_artifact_fingerprint,
    tokenizer_fingerprint,
)
from nanochat.gpt_config import GPTConfig
from nanochat.tokenizer import (
    TOKEN_BYTES_FILE,
    load_tokenizer_from_dir,
)
from nanochat.tokenizer import (
    resolve_tokenizer_dir as resolve_runtime_tokenizer_dir,
)
from scripts.checkpoint_convert import (
    CONVERSION_REPORT_FINGERPRINT_KEY,
    CONVERTED_CHECKPOINT_SHA256_KEY,
    normalize_conversion_report,
    normalize_export_plan,
    suffix_for,
    validate_source_checkpoint_record,
)
from scripts.checkpoint_export_plan import (
    EXPORT_PLAN_FINGERPRINT_KEY,
    GPT_CONFIG_FIELD_NAMES,
    SOURCE_CHECKPOINT_SHA256_KEY,
    SOURCE_LAYOUT_FINGERPRINT_KEY,
    normalize_target_config,
)
from scripts.checkpoint_layout import (
    checkpoint_exports_directory,
    checkpoint_tag_directory_for_artifact,
    resolve_checkpoint,
    resolve_explicit_checkpoint_step,
)
from scripts.checkpoint_manifest import (
    canonical_payload_sha256,
    default_base_dir,
    file_record,
    sha256_file,
    utc_now,
)

PACKAGE_SCHEMA = "nanochat.checkpoint_package.v2"
PACKAGE_FINGERPRINT_KEY = "package_fingerprint"

TARGET_FILENAMES = {
    "nanochat_native": {
        "weights": "model.pt",
        "config": "config.json",
    },
}

TOKENIZER_SIDECARS = (
    "mergeable_ranks.json",
    "special_tokens.json",
    "tokenizer_meta.json",
    TOKEN_BYTES_FILE,
)


def required_tokenizer_sidecars(tokenizer_dir):
    """Resolve the complete runtime file set from strict tokenizer metadata."""
    tokenizer_dir = Path(tokenizer_dir)
    metadata_path = tokenizer_dir / "tokenizer_meta.json"
    metadata = strict_json_loads(metadata_path.read_bytes(), source=metadata_path)
    if not isinstance(metadata, dict):
        raise ValueError(f"{metadata_path} must contain an object")
    return TOKENIZER_SIDECARS


def read_json(path):
    path = Path(path)
    return strict_json_loads(path.read_bytes(), source=path)


def write_json(path, payload, pretty=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    indent = 2 if pretty else None
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def json_native(payload):
    """Normalize JSON-serializable Python containers before strict comparisons."""
    return json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def target_filenames(target_format):
    try:
        return TARGET_FILENAMES[target_format]
    except KeyError as exc:
        raise ValueError(
            f"Unknown target format {target_format!r}; valid: {sorted(TARGET_FILENAMES)}"
        ) from exc


def resolve_output_dir(raw_output_dir, checkpoint_path, target_format, step):
    if raw_output_dir and raw_output_dir != "auto":
        return Path(raw_output_dir)
    suffix = suffix_for(target_format)
    if step is not None:
        return checkpoint_exports_directory(checkpoint_path) / f"package_{suffix}_{int(step):06d}"
    return checkpoint_exports_directory(checkpoint_path) / f"package_{suffix}"


def resolve_converted_path(raw_converted, checkpoint_path, target_format, step):
    if raw_converted and raw_converted != "auto":
        return Path(raw_converted)
    suffix = suffix_for(target_format)
    if step is not None:
        return (
            checkpoint_exports_directory(checkpoint_path) / f"converted_{suffix}_{int(step):06d}.pt"
        )
    return checkpoint_exports_directory(checkpoint_path) / f"converted_{suffix}.pt"


def resolve_config_path(raw_config, converted_path):
    if raw_config and raw_config != "auto":
        return Path(raw_config)
    return Path(converted_path).with_suffix(".config.json")


def resolve_report_path(raw_report, converted_path):
    if raw_report and raw_report != "auto":
        return Path(raw_report)
    return Path(converted_path).with_suffix(".conversion.json")


def resolve_plan_path(raw_plan, checkpoint_path, target_format, step):
    if raw_plan and raw_plan != "auto":
        return Path(raw_plan)
    suffix = suffix_for(target_format)
    checkpoint_dir = checkpoint_exports_directory(checkpoint_path)
    if step is not None:
        return checkpoint_dir / f"export_plan_{suffix}_{int(step):06d}.json"
    return checkpoint_dir / f"export_plan_{suffix}.json"


def resolve_tokenizer_dir(raw_tokenizer_dir, base_dir):
    if not raw_tokenizer_dir:
        return None
    if raw_tokenizer_dir == "auto":
        return Path(resolve_runtime_tokenizer_dir(base_dir))
    return Path(resolve_runtime_tokenizer_dir(raw_tokenizer_dir))


def package_file_record(path, package_dir):
    record = file_record(path, include_sha256=True)
    if record.get("exists"):
        record["path"] = str(Path(path).relative_to(package_dir))
    return record


def copy_required(src, dst, package_dir):
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(f"Required package input is missing: {src}")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return package_file_record(dst, package_dir)


def copy_tokenizer_sidecars(tokenizer_dir, package_dir, *, filenames=None):
    if tokenizer_dir is None:
        raise ValueError("a complete tokenizer directory is required for packaging")
    records = {}
    tokenizer_dir = Path(tokenizer_dir)
    if filenames is None:
        filenames = required_tokenizer_sidecars(tokenizer_dir)
    for filename in filenames:
        source = tokenizer_dir / filename
        if not source.is_file():
            raise FileNotFoundError(f"Required tokenizer sidecar is missing: {source}")
        records[filename] = copy_required(
            source,
            Path(package_dir) / "tokenizer" / filename,
            package_dir,
        )
    return records


def validate_converted_weights(converted_path, config_payload):
    """Reject a converted artifact whose physical vocab layout disagrees with config."""
    from nanochat.common import safe_torch_load

    payload = safe_torch_load(converted_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Converted checkpoint must load to a dict, got {type(payload).__name__}")
    state_dict = payload.get("state_dict", payload)
    if not isinstance(state_dict, dict):
        raise TypeError("Converted checkpoint state_dict must be an object")
    raw_config = config_payload["config"]
    architecture_config = {
        key: raw_config[key] for key in GPT_CONFIG_FIELD_NAMES if key in raw_config
    }
    resolved_config = normalize_gpt_config_for_state_dict(
        architecture_config,
        state_dict,
        source=str(converted_path),
    )
    validate_checkpoint_model_structure(
        state_dict,
        GPTConfig(**resolved_config),
        source=str(converted_path),
    )
    return resolved_config


def build_readme(manifest):
    warnings = manifest.get("warnings") or []
    lines = [
        "# nanochat checkpoint package",
        "",
        f"- target_format: `{manifest.get('target_format')}`",
        f"- model_tag: `{manifest.get('model_tag')}`",
        f"- step: `{manifest.get('step')}`",
        f"- conversion_method: `{manifest.get(CONVERSION_METHOD_KEY, '')}`",
        f"- parent_checkpoint: `{json.dumps(manifest.get(PARENT_CHECKPOINT_KEY), sort_keys=True)}`",
        f"- weights: `{manifest.get('files', {}).get('weights', {}).get('path', '')}`",
        f"- config: `{manifest.get('files', {}).get('config', {}).get('path', '')}`",
        "",
        "This is a verified nanochat-native distribution artifact.",
        "It requires the nanochat model/runtime and is not a standard third-party model package.",
        "The repository's chat_cli and serve_http entrypoints load checkpoint trees, not this package directory directly.",
    ]
    if warnings:
        lines.extend(["", "Warnings:"])
        for warning in warnings:
            lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)


def verify_staged_package_files(package_dir, files):
    """Re-hash every required staged artifact before publishing the directory."""
    package_dir = Path(package_dir)

    def verify_record(label, record):
        if not isinstance(record, dict) or not record.get("exists"):
            raise RuntimeError(f"package manifest has an invalid required file record: {label}")
        path = package_dir / record["path"]
        if not path.is_file():
            raise FileNotFoundError(f"staged package file is missing: {path}")
        if path.stat().st_size != record.get("bytes"):
            raise RuntimeError(f"staged package file size changed: {path}")
        actual = sha256_file(path)
        if actual != record.get("sha256"):
            raise RuntimeError(f"staged package file SHA-256 changed: {path}")

    for name, record in files.items():
        if name == "tokenizer":
            expected_sidecars = set(required_tokenizer_sidecars(package_dir / "tokenizer"))
            if set(record) != expected_sidecars:
                raise RuntimeError("staged package tokenizer sidecars are incomplete")
            for filename, tokenizer_record in record.items():
                verify_record(f"tokenizer/{filename}", tokenizer_record)
        else:
            verify_record(name, record)


def package_checkpoint(
    converted_path,
    config_path,
    output_dir,
    target_format,
    plan_path=None,
    conversion_report_path=None,
    tokenizer_dir=None,
    source_checkpoint_path=None,
    model_tag=None,
    step=None,
    pretty=False,
):
    names = target_filenames(target_format)
    output_dir = Path(output_dir)
    converted_path = Path(converted_path)
    config_path = Path(config_path)
    if not converted_path.is_file():
        raise FileNotFoundError(f"Required package input is missing: {converted_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Required package input is missing: {config_path}")
    if output_dir.exists():
        raise FileExistsError(
            f"Package output already exists; refusing to merge or overwrite it: {output_dir}"
        )
    if source_checkpoint_path is None:
        raise ValueError("source_checkpoint_path is required for verified packaging")
    source_checkpoint_path = Path(source_checkpoint_path)
    if not source_checkpoint_path.is_file():
        raise FileNotFoundError(f"Source checkpoint is missing: {source_checkpoint_path}")
    if not plan_path or not Path(plan_path).is_file():
        raise FileNotFoundError(f"Verified export plan is required: {plan_path}")
    if not conversion_report_path or not Path(conversion_report_path).is_file():
        raise FileNotFoundError(f"Verified conversion report is required: {conversion_report_path}")
    if tokenizer_dir is None:
        raise ValueError("a complete tokenizer directory is required for packaging")
    tokenizer_dir = Path(tokenizer_dir)
    tokenizer_sidecars = required_tokenizer_sidecars(tokenizer_dir)
    missing_sidecars = [
        str(tokenizer_dir / filename)
        for filename in tokenizer_sidecars
        if not (tokenizer_dir / filename).is_file()
    ]
    if missing_sidecars:
        raise FileNotFoundError(
            "Required tokenizer sidecars are missing: " + ", ".join(missing_sidecars)
        )
    tokenizer_source_hashes = {
        filename: sha256_file(tokenizer_dir / filename) for filename in tokenizer_sidecars
    }
    tokenizer_semantic_digest = tokenizer_fingerprint(tokenizer_dir)
    tokenizer_artifact_digest = tokenizer_artifact_fingerprint(tokenizer_dir)
    # Parse the tokenizer and validate token_bytes against the exact vocabulary;
    # mere filename presence is not a usable distribution contract.
    tokenizer, _token_bytes = load_tokenizer_from_dir(tokenizer_dir)
    authenticated_files = tokenizer.sidecar_identity["files"]
    if set(authenticated_files) != set(tokenizer_sidecars):
        raise RuntimeError("tokenizer runtime file set changed while it was validated")
    if any(
        sha256_file(tokenizer_dir / filename) != tokenizer_source_hashes[filename]
        for filename in tokenizer_sidecars
    ):
        raise RuntimeError("tokenizer artifacts changed while they were being validated")
    if (
        tokenizer_fingerprint(tokenizer_dir) != tokenizer_semantic_digest
        or tokenizer_artifact_fingerprint(tokenizer_dir) != tokenizer_artifact_digest
    ):
        raise RuntimeError("tokenizer identity changed while it was being validated")

    config_payload = normalize_target_config(read_json(config_path), source=str(config_path))
    expected_tokenizer_fingerprint = config_payload[TOKENIZER_FINGERPRINT_KEY]
    actual_tokenizer_fingerprint = "sha256:" + tokenizer_semantic_digest
    if actual_tokenizer_fingerprint != expected_tokenizer_fingerprint:
        raise ValueError(
            "Tokenizer fingerprint does not match the source checkpoint: "
            f"checkpoint={expected_tokenizer_fingerprint}, tokenizer={actual_tokenizer_fingerprint}"
        )
    tokenizer_vocab_size = tokenizer.get_vocab_size()
    model_vocab_size = config_payload["config"]["vocab_size"]
    if tokenizer_vocab_size != model_vocab_size:
        raise ValueError(
            "Tokenizer vocabulary size does not match the source checkpoint config: "
            f"tokenizer={tokenizer_vocab_size}, model={model_vocab_size}"
        )
    config_target_format = config_payload.get("target_format")
    if config_target_format and config_target_format != target_format:
        raise ValueError(
            f"Target config format {config_target_format!r} does not match requested {target_format!r}"
        )
    lineage = normalize_checkpoint_lineage(config_payload, source=str(config_path))
    raw_conversion_report = read_json(conversion_report_path)
    if not isinstance(raw_conversion_report.get("target_config"), dict):
        raise ValueError("Conversion report must embed its verified target_config")
    conversion_report = normalize_conversion_report(
        raw_conversion_report,
        source=str(conversion_report_path),
    )
    validate_checkpoint_lineage(
        conversion_report,
        expected=lineage,
        source=str(conversion_report_path),
    )
    export_plan = normalize_export_plan(read_json(plan_path), source=str(plan_path))
    validate_checkpoint_lineage(
        export_plan,
        expected=lineage,
        source=str(plan_path),
    )
    if export_plan["target_config"] != config_payload:
        raise ValueError("Target config does not exactly match the verified export plan")
    if conversion_report["target_config"] != config_payload:
        raise ValueError("Conversion report target config does not exactly match export plan")
    for artifact_name, artifact in (
        ("target config", config_payload),
        ("conversion report", conversion_report),
    ):
        if artifact[SOURCE_CHECKPOINT_SHA256_KEY] != export_plan[SOURCE_CHECKPOINT_SHA256_KEY]:
            raise ValueError(f"{artifact_name} source checkpoint digest does not match export plan")
        if artifact[SOURCE_LAYOUT_FINGERPRINT_KEY] != export_plan[SOURCE_LAYOUT_FINGERPRINT_KEY]:
            raise ValueError(
                f"{artifact_name} source layout fingerprint does not match export plan"
            )
    if conversion_report[EXPORT_PLAN_FINGERPRINT_KEY] != export_plan[EXPORT_PLAN_FINGERPRINT_KEY]:
        raise ValueError("Conversion report export plan fingerprint does not match export plan")
    for artifact_name, artifact_format in (
        ("export plan", export_plan.get("target_format")),
        ("conversion report", conversion_report.get("target_format")),
    ):
        if artifact_format and artifact_format != target_format:
            raise ValueError(
                f"{artifact_name} format {artifact_format!r} does not match requested {target_format!r}"
            )
    if model_tag is not None and model_tag != export_plan.get("model_tag"):
        raise ValueError("requested model_tag does not match the verified export plan")
    if step is not None and step != export_plan.get("step"):
        raise ValueError("requested step does not match the verified export plan")

    warnings = conversion_report.get("warnings") or export_plan.get("warnings") or []
    source_checkpoint_record = validate_source_checkpoint_record(
        source_checkpoint_path,
        export_plan,
        source="package source checkpoint",
    )
    source_checkpoint_digest = source_checkpoint_record["sha256"]
    converted_checkpoint_digest = sha256_file(converted_path)
    if converted_checkpoint_digest != conversion_report[CONVERTED_CHECKPOINT_SHA256_KEY]:
        raise ValueError(
            "Converted checkpoint SHA-256 does not match the verified conversion report"
        )
    validate_converted_weights(converted_path, config_payload)
    if sha256_file(converted_path) != converted_checkpoint_digest:
        raise RuntimeError("converted checkpoint changed while it was being validated")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=output_dir.parent,
        )
    )
    try:
        config_destination = staging_dir / names["config"]
        write_json(config_destination, config_payload, pretty=pretty)
        files = {
            "weights": copy_required(converted_path, staging_dir / names["weights"], staging_dir),
            "config": package_file_record(config_destination, staging_dir),
            "export_plan": copy_required(plan_path, staging_dir / "export_plan.json", staging_dir),
            "conversion_report": copy_required(
                conversion_report_path,
                staging_dir / "conversion_report.json",
                staging_dir,
            ),
            "tokenizer": copy_tokenizer_sidecars(
                tokenizer_dir,
                staging_dir,
                filenames=tokenizer_sidecars,
            ),
        }
        if files["weights"]["sha256"] != converted_checkpoint_digest:
            raise RuntimeError("converted checkpoint changed while it was copied into staging")
        for filename, expected_digest in tokenizer_source_hashes.items():
            if files["tokenizer"][filename]["sha256"] != expected_digest:
                raise RuntimeError(f"tokenizer sidecar changed while it was copied: {filename}")
        staged_plan = normalize_export_plan(
            read_json(staging_dir / "export_plan.json"),
            source="staged export plan",
        )
        staged_report = normalize_conversion_report(
            read_json(staging_dir / "conversion_report.json"),
            source="staged conversion report",
        )
        if staged_plan != export_plan:
            raise RuntimeError("export plan changed while it was copied into staging")
        if staged_report != conversion_report:
            raise RuntimeError("conversion report changed while it was copied into staging")
        load_tokenizer_from_dir(staging_dir / "tokenizer")
        if tokenizer_fingerprint(staging_dir / "tokenizer") != tokenizer_semantic_digest:
            raise RuntimeError("staged tokenizer semantic fingerprint does not match source")
        if tokenizer_artifact_fingerprint(staging_dir / "tokenizer") != tokenizer_artifact_digest:
            raise RuntimeError("staged tokenizer artifact fingerprint does not match source")
        manifest = {
            "schema": PACKAGE_SCHEMA,
            "generated_at": utc_now(),
            "target_format": target_format,
            "model_tag": export_plan.get("model_tag"),
            "step": export_plan.get("step"),
            "model_config": config_payload["config"],
            TOKENIZER_FINGERPRINT_KEY: expected_tokenizer_fingerprint,
            SOURCE_CHECKPOINT_SHA256_KEY: source_checkpoint_digest,
            SOURCE_LAYOUT_FINGERPRINT_KEY: export_plan[SOURCE_LAYOUT_FINGERPRINT_KEY],
            EXPORT_PLAN_FINGERPRINT_KEY: export_plan[EXPORT_PLAN_FINGERPRINT_KEY],
            CONVERTED_CHECKPOINT_SHA256_KEY: converted_checkpoint_digest,
            CONVERSION_REPORT_FINGERPRINT_KEY: conversion_report[CONVERSION_REPORT_FINGERPRINT_KEY],
            "tokenizer_artifact_fingerprint": tokenizer_artifact_digest,
            **lineage,
            "source_checkpoint": str(source_checkpoint_path),
            "strict_standard_compatible": False,
            "requires_custom_model": True,
            "repository_runtime_loadable": False,
            "files": files,
            "target_config": config_payload,
            "warnings": warnings,
        }
        readme_path = staging_dir / "README.md"
        readme_path.write_text(build_readme(manifest), encoding="utf-8")
        files["readme"] = package_file_record(readme_path, staging_dir)
        manifest = json_native(manifest)
        manifest[PACKAGE_FINGERPRINT_KEY] = canonical_payload_sha256(
            manifest,
            exclude=(PACKAGE_FINGERPRINT_KEY,),
        )
        verify_staged_package_files(staging_dir, files)
        if file_record(source_checkpoint_path, include_sha256=True) != source_checkpoint_record:
            raise RuntimeError("source checkpoint changed while the package was being staged")
        manifest_path = staging_dir / "package_manifest.json"
        write_json(manifest_path, manifest, pretty=pretty)
        if read_json(manifest_path) != manifest:
            raise RuntimeError("staged package manifest failed round-trip validation")
        staging_dir.rename(output_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return manifest


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Package converted nanochat checkpoint files into a model directory"
    )
    parser.add_argument(
        "--base-dir", type=str, default=default_base_dir(), help="NANOCHAT_BASE_DIR for auto paths"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="sft",
        choices=["base", "mid", "sft", "dpo", "rl"],
        help="checkpoint family for auto paths",
    )
    parser.add_argument(
        "--model-tag", type=str, default=None, help="checkpoint model tag for auto paths"
    )
    parser.add_argument(
        "--step",
        type=parse_checkpoint_step,
        default=None,
        help="checkpoint step (or best) for auto paths",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="explicit source model_*.pt path for auto path resolution",
    )
    parser.add_argument(
        "--target-format", choices=sorted(TARGET_FILENAMES), default="nanochat_native"
    )
    parser.add_argument("--converted", type=str, default="auto", help="converted checkpoint path")
    parser.add_argument("--config", type=str, default="auto", help="target config JSON path")
    parser.add_argument("--plan", type=str, default="auto", help="export plan JSON path")
    parser.add_argument(
        "--conversion-report", type=str, default="auto", help="conversion report JSON path"
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=str,
        default="auto",
        help="required complete tokenizer artifact directory; 'auto' resolves the default tokenizer directory",
    )
    parser.add_argument("--output-dir", type=str, default="auto", help="package output directory")
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON manifest")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        model_tag = args.model_tag or checkpoint_tag_directory_for_artifact(checkpoint_path).name
        try:
            step = resolve_explicit_checkpoint_step(checkpoint_path, args.step)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        checkpoint_path, _, model_tag, step = resolve_checkpoint(
            args.base_dir,
            args.source,
            model_tag=args.model_tag,
            step=args.step,
        )
    converted_path = resolve_converted_path(
        args.converted, checkpoint_path, args.target_format, step
    )
    config_path = resolve_config_path(args.config, converted_path)
    report_path = resolve_report_path(args.conversion_report, converted_path)
    plan_path = resolve_plan_path(args.plan, checkpoint_path, args.target_format, step)
    tokenizer_dir = resolve_tokenizer_dir(args.tokenizer_dir, args.base_dir)
    output_dir = resolve_output_dir(args.output_dir, checkpoint_path, args.target_format, step)
    manifest = package_checkpoint(
        converted_path=converted_path,
        config_path=config_path,
        output_dir=output_dir,
        target_format=args.target_format,
        plan_path=plan_path,
        conversion_report_path=report_path,
        tokenizer_dir=tokenizer_dir,
        source_checkpoint_path=checkpoint_path,
        model_tag=model_tag,
        step=step,
        pretty=args.pretty,
    )
    print(f"packaged {manifest['target_format']} checkpoint -> {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
