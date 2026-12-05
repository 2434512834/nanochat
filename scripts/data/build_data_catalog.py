"""Build an auditable document catalog and fail-closed training manifest.

Examples:

Diagnostic dry run (never writes an artifact)::

    python -m scripts.data.build_data_catalog \
      --root /data/nanochat \
      --input corpus/train.jsonl \
      --benchmark MMLU=benchmarks/mmlu.jsonl \
      --allow-license Apache-2.0 \
      --dry-run

Formal frozen output::

    python -m scripts.data.build_data_catalog \
      --root /data/nanochat \
      --input corpus/train.jsonl \
      --benchmark MMLU=benchmarks/mmlu.jsonl \
      --allow-license Apache-2.0 \
      --required-language zh --required-language en \
      --required-domain general --required-domain code \
      --min-training-documents 1000000 --min-training-tokens 1000000000 \
      --tokenizer-dir tokenizer \
      --freeze --output manifests/training-catalog.json

All data and generated artifacts must live outside the source repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nanochat.data_quality.data_catalog import (
    DATA_CATALOG_JSON_SCHEMA,
    TRAINING_MANIFEST_JSON_SCHEMA,
    BenchmarkSource,
    CatalogFields,
    CatalogPolicy,
    CatalogSource,
    build_data_catalog,
    catalog_summary,
    validate_data_catalog,
)
from nanochat.fingerprints import is_sha256_fingerprint
from nanochat.report_artifacts import atomic_write_json, ensure_distinct_paths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="",
        help="explicit logical root containing every corpus and benchmark input",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="corpus JSONL under --root; repeat for multiple sources",
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="benchmark JSONL under --root; repeat for contamination coverage",
    )
    parser.add_argument("--output", default="", help="catalog JSON output outside this repo")
    parser.add_argument(
        "--tokenizer-dir",
        default="",
        help="authenticated RustBPE tokenizer directory used for realized token counts",
    )
    parser.add_argument(
        "--allow-license",
        action="append",
        default=[],
        help="exact case-insensitive training-license allowlist entry; repeat as needed",
    )
    parser.add_argument(
        "--training-split",
        action="append",
        default=[],
        help="split admitted to the formal training manifest; default: train",
    )
    parser.add_argument(
        "--required-language",
        action="append",
        default=[],
        help="language label required in admitted training data; repeat as needed",
    )
    parser.add_argument(
        "--required-domain",
        action="append",
        default=[],
        help="domain label required in admitted training data; repeat as needed",
    )
    parser.add_argument("--min-training-documents", type=int, default=1)
    parser.add_argument("--min-training-tokens", type=int, default=1)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--provenance-field", default="provenance")
    parser.add_argument("--license-field", default="license")
    parser.add_argument("--language-field", default="language")
    parser.add_argument("--domain-field", default="domain")
    parser.add_argument("--split-field", default="split")
    parser.add_argument("--benchmark-text-field", default="text")
    parser.add_argument("--near-dup-ngram-size", type=int, default=5)
    parser.add_argument("--near-dup-hamming", type=int, default=12)
    parser.add_argument("--near-dup-shingle-size", type=int, default=5)
    parser.add_argument("--near-dup-jaccard-threshold", type=float, default=0.80)
    parser.add_argument("--contamination-ngram-size", type=int, default=13)
    parser.add_argument("--contamination-min-overlap", type=int, default=8)
    parser.add_argument("--contamination-threshold", type=float, default=0.80)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="emit only an eligible immutable formal catalog; disables overwrite",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="scan and print a bounded summary without writing --output",
    )
    parser.add_argument("--overwrite", action="store_true", help="diagnostic outputs only")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument(
        "--print-schema",
        choices=("catalog", "training-manifest"),
        default="",
        help="print the selected JSON Schema and exit without reading data",
    )
    args = parser.parse_args(argv)

    if args.print_schema:
        return args
    if not args.root:
        parser.error("--root is required")
    if not args.input:
        parser.error("at least one --input is required")
    if args.dry_run and args.output:
        parser.error("--dry-run must not be combined with --output")
    if not args.dry_run and not args.output:
        parser.error("--output is required unless --dry-run is used")
    if args.freeze and args.overwrite:
        parser.error("--freeze conflicts with --overwrite")
    if args.freeze:
        if not args.tokenizer_dir:
            parser.error("--freeze requires --tokenizer-dir")
        if not args.benchmark:
            parser.error("--freeze requires at least one --benchmark")
        if not args.allow_license:
            parser.error("--freeze requires at least one --allow-license")
        if not args.required_language:
            parser.error("--freeze requires at least one --required-language")
        if not args.required_domain:
            parser.error("--freeze requires at least one --required-domain")
    return args


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _logical_input(root: Path, raw_path: str, *, label: str):
    lexical = Path(raw_path).expanduser()
    if not lexical.is_absolute():
        lexical = root / lexical
    lexical = lexical.absolute()
    if lexical.is_symlink():
        raise ValueError(f"{label} must not be a symbolic link: {lexical}")
    resolved = lexical.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"{label} must be a regular file: {resolved}")
    if not _is_within(resolved, root):
        raise ValueError(f"{label} escapes --root: {resolved}")
    logical = resolved.relative_to(root).as_posix()
    if not logical or logical == ".":
        raise ValueError(f"{label} has no logical path below --root")
    return resolved, logical


def _parse_benchmark(value):
    if not isinstance(value, str) or "=" not in value:
        raise ValueError("--benchmark must use NAME=PATH")
    name, raw_path = value.split("=", 1)
    name = name.strip()
    raw_path = raw_path.strip()
    if not name or not raw_path:
        raise ValueError("--benchmark must use non-empty NAME=PATH")
    return name, raw_path


def _load_token_counter(tokenizer_dir):
    if not tokenizer_dir:
        return None, None
    from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir

    tokenizer = load_tokenizer_from_dir(tokenizer_dir)[0]
    fingerprint = tokenizer.semantic_fingerprint
    if not is_sha256_fingerprint(fingerprint):
        raise RuntimeError("loaded tokenizer has no authenticated semantic fingerprint")

    def count_tokens(text):
        # Corpus text is payload, not protocol.  Added-token spellings must not
        # silently become control tokens during governance accounting.
        return len(tokenizer.encode_ordinary(text))

    return count_tokens, fingerprint


def _reject_repo_output(path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    lexical = Path(path).expanduser().absolute()
    resolved = lexical.resolve(strict=False)
    if _is_within(lexical, repo_root) or _is_within(resolved, repo_root):
        raise ValueError(
            "catalog output is project data and must stay outside the source repository: "
            f"{lexical}"
        )


def _schema_payload(name):
    return DATA_CATALOG_JSON_SCHEMA if name == "catalog" else TRAINING_MANIFEST_JSON_SCHEMA


def main(argv=None):
    args = parse_args(argv)
    if args.print_schema:
        print(json.dumps(_schema_payload(args.print_schema), ensure_ascii=False, indent=2))
        return 0

    root = Path(args.root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"--root must be a directory: {root}")
    source_specs = []
    distinct_paths = {}
    for index, raw_path in enumerate(args.input):
        path, logical = _logical_input(root, raw_path, label=f"input {index}")
        source_specs.append(CatalogSource(path=path, logical_path=logical))
        distinct_paths[f"input {index}"] = path

    benchmark_specs = []
    for index, value in enumerate(args.benchmark):
        name, raw_path = _parse_benchmark(value)
        path, logical = _logical_input(root, raw_path, label=f"benchmark {name}")
        benchmark_specs.append(BenchmarkSource(name=name, path=path, logical_path=logical))
        distinct_paths[f"benchmark {index} ({name})"] = path

    output_path = None
    if args.output:
        output_path = Path(args.output).expanduser()
        _reject_repo_output(output_path)
        distinct_paths["output"] = output_path
    ensure_distinct_paths(distinct_paths)

    tokenizer_dir = ""
    if args.tokenizer_dir:
        tokenizer_dir_path = Path(args.tokenizer_dir).expanduser()
        if not tokenizer_dir_path.is_absolute():
            tokenizer_dir_path = root / tokenizer_dir_path
        tokenizer_dir = str(tokenizer_dir_path.resolve(strict=True))
    token_counter, tokenizer_fingerprint = _load_token_counter(tokenizer_dir)
    fields = CatalogFields(
        text=args.text_field,
        document_id=args.id_field,
        provenance=args.provenance_field,
        license=args.license_field,
        language=args.language_field,
        domain=args.domain_field,
        split=args.split_field,
    )
    policy = CatalogPolicy(
        training_splits=tuple(args.training_split or ("train",)),
        allowed_licenses=tuple(args.allow_license),
        required_languages=tuple(args.required_language),
        required_domains=tuple(args.required_domain),
        min_training_documents=args.min_training_documents,
        min_training_tokens=args.min_training_tokens,
        near_duplicate_ngram_size=args.near_dup_ngram_size,
        near_duplicate_simhash_hamming=args.near_dup_hamming,
        near_duplicate_shingle_size=args.near_dup_shingle_size,
        near_duplicate_jaccard_threshold=args.near_dup_jaccard_threshold,
        contamination_ngram_size=args.contamination_ngram_size,
        contamination_min_overlap=args.contamination_min_overlap,
        contamination_threshold=args.contamination_threshold,
    )
    catalog = build_data_catalog(
        source_specs,
        benchmark_sources=benchmark_specs,
        fields=fields,
        benchmark_text_field=args.benchmark_text_field,
        policy=policy,
        token_counter=token_counter,
        tokenizer_fingerprint=tokenizer_fingerprint,
        frozen=args.freeze,
    )
    summary = catalog_summary(catalog)
    eligible = bool(catalog["training_manifest"]["formal_training_allowed"])

    if args.freeze and not eligible:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 2
    if args.freeze:
        validate_data_catalog(
            catalog,
            require_frozen=True,
            require_training_eligible=True,
        )
    if not args.dry_run:
        assert output_path is not None
        atomic_write_json(
            output_path,
            catalog,
            pretty=args.pretty,
            overwrite=args.overwrite,
        )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if eligible else 2


if __name__ == "__main__":
    raise SystemExit(main())
