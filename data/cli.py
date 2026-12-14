"""Inspect, validate, and convert local datasets."""

import argparse
from collections.abc import Mapping
from contextlib import closing
from itertools import islice
import json
from pathlib import Path
import sys

import yaml

from data.dataset_reader import detect_format, iter_records
from data.parquet.convert_to_parquet import DatasetFormatError, convert_datasets, iter_dataset_sources
from data.parquet.quality import (
    audit_split_contamination, near_duplicate_full_scan, near_duplicate_review,
    sample_quality_review, summarize_quality,
    summarize_quality_review_labels, verify_manifest,
)
from data.parquet.token_cache import build_token_cache, verify_token_cache, benchmark_token_cache


DEFAULT_CONFIG = Path(__file__).resolve().parent / "parquet" / "datasets.example.yaml"
DEFAULT_DATASET_PATH = Path("/mnt/d/LLM数据集")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/data/nanochat")
MAX_REPORTED_ERRORS = 10
MAX_PREVIEW_CHARS = 200


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _load_config(path):
    with path.expanduser().open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, Mapping):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def _input_config(config_path, dataset_path):
    if config_path is not None:
        return _load_config(config_path)

    config = _load_config(DEFAULT_CONFIG)
    if dataset_path is None:
        return config

    directory = dataset_path.expanduser().resolve()
    if not directory.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {directory}")

    # Keep the preset for a corpus root containing its configured datasets.
    presets = config["datasets"]
    if all((directory / preset["path"]).is_dir() for preset in presets):
        return config
    if len(presets) == 1:
        preset = presets[0]
        split_files = preset.get("split_files", {})
        has_split_files = bool(split_files) and all(
            any(path.is_file() for path in directory.rglob(filename))
            for filename in split_files.values()
        )
        if directory.name == Path(preset["path"]).name or has_split_files:
            return {**config, "datasets": [{**preset, "path": "."}]}
    return {"datasets": [{"name": directory.name or "dataset", "path": "."}]}


def _source_info(dataset_name, split, path, options):
    return {
        "dataset": dataset_name,
        "split": split,
        "path": str(path),
        "format": detect_format(path, options.get("format")),
    }


def _inspect(sources, sample_size):
    report = []
    for dataset_name, split, path, options in sources:
        info = _source_info(dataset_name, split, path, options)
        with closing(iter_records(path, options)) as records:
            sample_records = list(islice(records, sample_size))

        samples = []
        for record in sample_records:
            raw = record.raw
            sample = {
                "position": record.position,
                "record_type": type(raw).__name__,
                "preview": (record.text if record.text is not None else repr(raw))[:MAX_PREVIEW_CHARS],
            }
            if isinstance(raw, Mapping):
                sample["fields"] = {str(key): type(value).__name__ for key, value in raw.items()}
            if record.error:
                sample["error"] = record.error
            samples.append(sample)

        info["samples"] = samples
        info["status"] = "error" if not sample_records or any(record.fatal for record in sample_records) else "sampled"
        report.append(info)
    return report


def _validate(sources):
    report = []
    for dataset_name, split, path, options in sources:
        info = _source_info(dataset_name, split, path, options)
        valid_rows = 0
        invalid_rows = 0
        source_errors = 0
        errors = []
        for record in iter_records(path, options):
            if record.text is not None and not record.error:
                valid_rows += 1
                continue
            if record.fatal:
                source_errors += 1
            else:
                invalid_rows += 1
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append({"position": record.position, "error": record.error or "No text to export"})

        if not (valid_rows or invalid_rows or source_errors):
            errors.append({"position": None, "error": "The source contains no records"})
        info.update({
            "valid_records": valid_rows,
            "invalid_records": invalid_rows,
            "source_errors": source_errors,
            "errors": errors,
            "status": "valid" if valid_rows and not (invalid_rows or source_errors) else "error",
        })
        report.append(info)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="Dataset configuration YAML (defaults to the LCCC preset)")
    common.add_argument(
        "--dataset-path", type=Path,
        help=f"Directory to scan recursively or root for relative YAML paths (default: {DEFAULT_DATASET_PATH})",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_parser = commands.add_parser("inspect", parents=[common], help="Show structure and sample records")
    inspect_parser.add_argument("--sample-size", type=_positive_int, default=3, help="Records to sample per file")
    commands.add_parser("validate", parents=[common], help="Check every source record and report errors")
    convert_parser = commands.add_parser("convert", parents=[common], help="Write split Parquet datasets")
    convert_parser.add_argument(
        "--output-dir", type=Path, help=f"Output root, overriding YAML (default: {DEFAULT_OUTPUT_DIR})",
    )
    convert_parser.add_argument("--workers", type=_positive_int, default=1, help="Number of conversion processes")
    convert_parser.add_argument("--reuse-existing", action="store_true", help="Verify source bytes, settings and output before reusing")
    convert_parser.add_argument("--rebuild", action="store_true", help="Force a new explicitly named --output-dir; never overwrite an existing version")
    convert_parser.add_argument(
        "--preserve-turns", action="store_true",
        help="Also write the original dialogue turns for datasets with record_type: dialogue_turns",
    )
    verify_parser = commands.add_parser("verify", help="Read and verify every Parquet shard against its manifest")
    verify_parser.add_argument("--dataset-dir", required=True, type=Path, help="Converted dataset directory containing manifest.json")
    verify_parser.add_argument("--reject-cross-split", action="store_true", help="Fail if the exact duplicate audit found cross-split repeats")
    near_parser = commands.add_parser("near-duplicates", help="Candidate report for manual cross-split review")
    near_parser.add_argument("--dataset-dir", required=True, type=Path)
    near_parser.add_argument("--threshold", type=float, default=0.85)
    near_parser.add_argument("--full-scan", action="store_true",
                             help="Stream train against a bounded val/test prefix index; abort on resource limits")
    near_parser.add_argument("--max-docs", type=_positive_int)
    near_parser.add_argument("--max-pairs", type=_positive_int, default=1000)
    near_parser.add_argument("--min-chars", type=_positive_int)
    near_parser.add_argument("--max-chars", type=_positive_int)
    near_parser.add_argument("--max-index-docs", type=_positive_int, default=50000)
    near_parser.add_argument("--max-index-postings", type=_positive_int, default=5000000)
    near_parser.add_argument("--max-index-shingles", type=_positive_int, default=5000000)
    near_parser.add_argument("--max-candidate-comparisons", type=_positive_int, default=10000000)
    split_parser = commands.add_parser("split-audit", help="Verify split integrity and human near-duplicate review")
    split_parser.add_argument("--dataset-dir", required=True, type=Path)
    split_parser.add_argument("--review-file", type=Path, help="JSONL candidate pairs with decision=distinct/leakage")
    split_parser.add_argument("--output", type=Path, help="Write a machine-readable audit report")
    summary_parser = commands.add_parser("quality-summary", help="Report domain mix before and after cleaning")
    summary_parser.add_argument("--output-dir", required=True, type=Path, help="One dataset directory or its containing output directory")
    review_parser = commands.add_parser("quality-review", help="Stratified accepted/rejected sample for human quality review")
    review_parser.add_argument("--dataset-dir", required=True, type=Path)
    review_parser.add_argument("--output", required=True, type=Path, help="Review JSONL; add should_keep=true/false by hand")
    review_parser.add_argument("--per-group", type=_positive_int, default=20, help="Maximum rows per domain and decision")
    review_parser.add_argument("--seed", type=int, default=42)
    review_parser.add_argument("--include-accepted-text", action="store_true", help="Include accepted text; rejected rows retain hashes and source position")
    labels_parser = commands.add_parser("quality-review-labels", help="Summarize human quality review labels")
    labels_parser.add_argument("--review-file", required=True, type=Path, help="JSONL with should_keep=true/false/null")
    cache_build = commands.add_parser("token-cache-build", help="Build versioned offline Token ID shards")
    cache_build.add_argument("--dataset-dir", required=True, type=Path)
    cache_build.add_argument("--output-dir", required=True, type=Path)
    cache_build.add_argument("--tokenizer-dir", required=True, type=Path)
    cache_build.add_argument("--batch-size", type=_positive_int, default=256)
    cache_build.add_argument("--tokenizer-threads", type=_positive_int, default=8)
    cache_verify = commands.add_parser("token-cache-verify", help="Verify cache bytes and source/tokenizer versions")
    cache_verify.add_argument("--cache-dir", required=True, type=Path)
    cache_verify.add_argument("--dataset-dir", required=True, type=Path)
    cache_verify.add_argument("--tokenizer-dir", required=True, type=Path)
    cache_bench = commands.add_parser("token-cache-benchmark", help="Compare CPU source encoding and cache read")
    cache_bench.add_argument("--cache-dir", required=True, type=Path)
    cache_bench.add_argument("--dataset-dir", required=True, type=Path)
    cache_bench.add_argument("--tokenizer-dir", required=True, type=Path)
    cache_bench.add_argument("--repeats", type=_positive_int, default=3)
    for cache_command in (cache_build, cache_verify, cache_bench):
        cache_command.add_argument("--tokenizer-sha256", help="Independently trusted tokenizer snapshot SHA-256")
    args = parser.parse_args(argv)

    try:
        if args.command == "verify":
            report = verify_manifest(args.dataset_dir, reject_cross_split=args.reject_cross_split)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command == "near-duplicates":
            if args.full_scan:
                if args.min_chars not in (None, 1):
                    raise ValueError("--full-scan must include short texts; --min-chars must be 1")
                report = near_duplicate_full_scan(
                    args.dataset_dir, threshold=args.threshold,
                    max_docs=args.max_docs or 10_000_000, max_pairs=args.max_pairs,
                    max_chars=args.max_chars or 100_000,
                    max_index_docs=args.max_index_docs,
                    max_index_postings=args.max_index_postings,
                    max_index_shingles=args.max_index_shingles,
                    max_candidate_comparisons=args.max_candidate_comparisons,
                )
            else:
                report = near_duplicate_review(
                    args.dataset_dir, threshold=args.threshold,
                    max_docs=args.max_docs or 1000, max_pairs=args.max_pairs,
                    min_chars=args.min_chars or 20, max_chars=args.max_chars or 10000,
                )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command == "split-audit":
            report = audit_split_contamination(args.dataset_dir, review_file=args.review_file)
            serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
            if args.output:
                with args.output.open("x", encoding="utf-8") as stream:
                    stream.write(serialized)
            print(serialized, end="")
            return 0 if report["passed"] else 1
        if args.command == "quality-summary":
            report = summarize_quality(args.output_dir)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command == "quality-review":
            report = sample_quality_review(
                args.dataset_dir, args.output, per_group=args.per_group,
                seed=args.seed, include_accepted_text=args.include_accepted_text,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command == "quality-review-labels":
            report = summarize_quality_review_labels(args.review_file)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.command in ("token-cache-build", "token-cache-verify", "token-cache-benchmark"):
            from nanochat.tokenizer import RustBPETokenizer
            tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir, expected_sha256=args.tokenizer_sha256)
            if args.command == "token-cache-build":
                manifest = build_token_cache(
                    args.dataset_dir, args.output_dir, tokenizer,
                    batch_size=args.batch_size, tokenizer_threads=args.tokenizer_threads,
                )
                report = {
                    "cache_fingerprint": manifest["cache_fingerprint"],
                    "splits": {name: {"documents": value["documents"], "tokens": value["tokens"]}
                               for name, value in manifest["splits"].items()},
                }
            elif args.command == "token-cache-verify":
                report = verify_token_cache(args.cache_dir, args.dataset_dir, tokenizer)
            else:
                report = benchmark_token_cache(args.cache_dir, args.dataset_dir, tokenizer, repeats=args.repeats)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        config = _input_config(args.config, args.dataset_path)
        dataset_path = args.dataset_path or DEFAULT_DATASET_PATH
        if args.command == "convert":
            if args.rebuild and (args.output_dir is None or args.reuse_existing):
                raise ValueError("--rebuild requires a new explicit --output-dir and cannot combine with --reuse-existing")
            output_dir = args.output_dir
            if output_dir is None:
                output_dir = config.get("output_dir", DEFAULT_OUTPUT_DIR)
            if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
                raise ValueError("output_dir must be a non-empty path")
            report = convert_datasets(
                config, dataset_path, output_dir, workers=args.workers, preserve_turns=args.preserve_turns,
                reuse_existing=args.reuse_existing,
            )
            exit_code = 0
        else:
            sources = iter_dataset_sources(config, dataset_path)
            report = _inspect(sources, args.sample_size) if args.command == "inspect" else _validate(sources)
            exit_code = int(any(info["status"] == "error" for info in report))
    except DatasetFormatError as error:
        print(error, file=sys.stderr)
        return 1
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Dataset {args.command} failed: {error}", file=sys.stderr)
        return 1

    formatted = json.dumps(report, ensure_ascii=False, indent=2)
    print(formatted.encode("utf-8", errors="backslashreplace").decode("utf-8"))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
