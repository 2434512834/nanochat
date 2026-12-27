"""Verify local corpus evidence and publish a separate training lineage manifest."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import yaml

from data.dataset_reader import iter_records
from data.parquet.convert_to_parquet import _conversion_fingerprint, _plan_datasets, _source_fingerprint_for_plan
from data.parquet.quality import FULL_SCAN_METHOD, audit_split_contamination, sha256_file
from eval.fixed_scoring import load_suite, scan_unseen_train_hashes
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_routes.admission import parse_training_row


def _bound_file(root, record):
    path = (root / record["path"]).resolve()
    digest = sha256_file(path)
    if digest != record.get("sha256"):
        raise ValueError(f"Stale or missing expected SHA256 for {path}")
    return path, digest


def build_lineage(dataset_dir, source_root, config_path, tokenizer_dir, evidence_path, *, review_file=None):
    dataset_dir, config_path, evidence_path = map(Path, (dataset_dir, config_path, evidence_path))
    config_bytes = config_path.read_bytes()
    manifest_path = dataset_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = parse_training_row(manifest_bytes)
    evidence_bytes = evidence_path.read_bytes()
    evidence = parse_training_row(evidence_bytes)
    if (type(evidence.get("schema_version")) is not int or evidence["schema_version"] != 1
            or evidence.get("dataset_id") != manifest.get("name")):
        raise ValueError("Lineage evidence does not match the dataset")
    if not re.fullmatch(r"[a-f0-9]{40}", str(evidence.get("processing_commit", ""))):
        raise ValueError("Lineage requires the declared processing Git commit")
    processed_at = datetime.fromisoformat(evidence["processed_at"])
    if processed_at.tzinfo is None:
        raise ValueError("Processing time requires a timezone")
    if type(evidence.get("preserve_turns")) is not bool:
        raise ValueError("Declare the converter preserve_turns setting")
    plans = [plan for plan in _plan_datasets(yaml.safe_load(config_bytes), source_root)
             if plan.name == manifest["name"]]
    if len(plans) != 1:
        raise ValueError("Expected one matching conversion plan")
    plan, = plans
    if (_conversion_fingerprint(plan, evidence["preserve_turns"]) != manifest.get("conversion_fingerprint")
            or _source_fingerprint_for_plan(plan) != manifest.get("source_fingerprint")):
        raise ValueError("Conversion configuration or raw source bytes differ from the dataset manifest")

    sources = evidence["sources"]
    source_records = manifest["files"]
    names = {record["source_file"] for record in source_records}
    if (not isinstance(sources, dict) or set(sources) != names or len(source_records) != len(names)
            or set(manifest["splits"]) != {"train", "val", "test"}):
        raise ValueError("Lineage requires every raw source and all three splits")
    local_sources = {(path.relative_to(plan.path).as_posix() if plan.path.is_dir() else path.name): path
                     for _, path in plan.files}
    if set(local_sources) != names:
        raise ValueError("Raw source inventory differs from the conversion manifest")
    raw = []
    for record in source_records:
        name = record["source_file"]
        citation = sources[name]
        if not isinstance(citation, dict) or any(type(citation.get(field)) is not str or not citation[field].strip()
                                                for field in ("origin", "version", "license")):
            raise ValueError(f"Missing origin, version or license declaration for {name}")
        path = local_sources[name]
        if (sha256_file(path) != record["source_sha256"] or path.stat().st_size != record["source_size_bytes"]
                or type(record.get("rows_read")) is not int or record["rows_read"] < 1):
            raise ValueError(f"Invalid converted source evidence for {name}")
        rows = sum(1 for _ in iter_records(path, plan.options))
        if rows != record["rows_read"]:
            raise ValueError(f"Raw record count differs from the conversion manifest for {name}")
        raw.append(dict(source_file=name, sha256=record["source_sha256"], bytes=record["source_size_bytes"],
                        rows=rows, **{key: citation[key] for key in ("origin", "version", "license")}))
    if sum(row["rows"] for row in raw) != manifest["rows_read"]:
        raise ValueError("Raw record counts differ from the conversion manifest")

    audit = audit_split_contamination(dataset_dir, review_file=review_file)
    if audit["status"] != "pass" or audit["near_method"] != FULL_SCAN_METHOD:
        raise ValueError("Lineage requires a passing current full near-duplicate and split audit")
    sealed_path, sealed_sha = _bound_file(evidence_path.parent, evidence["sealed_suite"])
    for name in ("zh_capability_dev_v1.jsonl", "zh_transfer_dev_v1.jsonl"):
        development = Path(__file__).resolve().parents[1] / "eval" / name
        if development.is_file() and sha256_file(development) == sealed_sha:
            raise ValueError("A development suite cannot serve as sealed evidence")
    cases, _ = load_suite(sealed_path, expected_sha256=sealed_sha)
    overlap = scan_unseen_train_hashes(cases, dataset_dirs=[dataset_dir])
    if not overlap["unseen_cases_checked"]:
        raise ValueError("Sealed evidence has no unseen examples with source hashes")

    tokenizer_sha = evidence["tokenizer_sha256"]
    tokenizer = RustBPETokenizer.from_directory(tokenizer_dir, expected_sha256=tokenizer_sha)
    tokens = {}
    for split, info in manifest["splits"].items():
        tokens[split] = 0
        for shard in info["shards"]:
            parquet = pq.ParquetFile(dataset_dir / shard)
            for batch in parquet.iter_batches(batch_size=128, columns=["text"]):
                tokens[split] += sum(map(len, tokenizer.encode(batch.column(0).to_pylist(), num_threads=1)))
        if tokens[split] == 0:
            raise ValueError(f"Empty token evidence for {split}")
    for shard, entry in manifest["shard_integrity"].items():
        if sha256_file(dataset_dir / shard) != entry["sha256"]:
            raise ValueError(f"Shard changed during lineage verification: {shard}")
    if (manifest_path.read_bytes() != manifest_bytes or config_path.read_bytes() != config_bytes
            or evidence_path.read_bytes() != evidence_bytes or sha256_file(sealed_path) != sealed_sha
            or _source_fingerprint_for_plan(plan) != manifest["source_fingerprint"]):
        raise ValueError("Lineage inputs changed during verification")
    parent = evidence["parent_manifest"]
    if parent is not None:
        _, parent = _bound_file(evidence_path.parent, parent)
    return dict(schema_version=1, dataset_id=manifest["name"], sources=raw,
                source_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                declarations_sha256=hashlib.sha256(evidence_bytes).hexdigest(),
                cleaning_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                cleaning_fingerprint=manifest["cleaning_fingerprint"],
                ruleset_version=manifest["quality_report"]["ruleset_version"],
                deduplication=dict(policy=manifest["duplicate_policy"], normalization=manifest["normalization_version"],
                                   exact=manifest["quality_report"]["exact_duplicates"]),
                conversion_fingerprint=manifest["conversion_fingerprint"], splits=manifest["splits"],
                shard_integrity=manifest["shard_integrity"], tokenizer_sha256=tokenizer_sha,
                tokens_without_boundaries=tokens, split_audit=audit, sealed_suite_sha256=sealed_sha,
                sealed_exact_overlap=overlap, declared_processing_commit=evidence["processing_commit"],
                declared_processed_at=processed_at.isoformat(), parent_manifest_sha256=parent)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-dir", "source-root", "config", "tokenizer-dir", "evidence", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--review-file", type=Path)
    args = parser.parse_args(argv)
    try:
        result = build_lineage(args.dataset_dir, args.source_root, args.config, args.tokenizer_dir,
                               args.evidence, review_file=args.review_file)
        result["verified_at"] = datetime.now(timezone.utc).isoformat()
        with TemporaryDirectory(dir=args.output.parent) as temp:
            staged = Path(temp) / "lineage.json"
            staged.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.link(staged, args.output)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
