"""Make a bounded LCCC engineering sample from accepted ModelScope Parquet."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_split(source, destination, split, limit, tokenizer, seen):
    rows = []
    tokens = 0
    schema = None
    for path in sorted((source / split).glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow if schema is None else schema
        if parquet.schema_arrow != schema:
            raise ValueError(f"Inconsistent accepted {split} schema: {path}")
        for batch in parquet.iter_batches(batch_size=min(limit, 1024)):
            for row in batch.to_pylist():
                key = row["normalized_sha256"]
                if key in seen:
                    raise ValueError(f"Accepted source overlaps a selected split: {key}")
                if not row["text"].strip() or not row["turns"]:
                    raise ValueError(f"Invalid accepted {split} row")
                seen.add(key)
                rows.append(row)
                tokens += len(tokenizer.encode(row["text"]))
                if len(rows) == limit:
                    break
            if len(rows) == limit:
                break
        if len(rows) == limit:
            break
    if len(rows) != limit:
        raise ValueError(f"Accepted {split} has only {len(rows)} of {limit} requested rows")
    directory = destination / split
    directory.mkdir()
    output = directory / "part-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output, compression="zstd")
    return {
        "rows": len(rows), "text_tokens_without_bos": tokens,
        "first_source_file": rows[0]["source_file"],
        "first_source_position": rows[0]["source_position"],
        "last_source_file": rows[-1]["source_file"],
        "last_source_position": rows[-1]["source_position"],
        "parquet_sha256": sha256_file(output), "parquet_bytes": output.stat().st_size,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted-dataset", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=1024)
    parser.add_argument("--val-rows", type=int, default=128)
    parser.add_argument("--test-rows", type=int, default=128)
    parser.add_argument("--modelscope-revision", required=True)
    parser.add_argument("--source-archive-sha256", required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if min(args.train_rows, args.val_rows, args.test_rows) < 1:
        parser.error("Every split needs at least one row")
    source_manifest = args.accepted_dataset / "manifest.json"
    if not source_manifest.is_file():
        parser.error("Accepted source needs its conversion manifest")
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir)
    seen = set()
    args.output.mkdir(parents=True)
    splits = {}
    for split, limit in (("train", args.train_rows), ("val", args.val_rows),
                         ("test", args.test_rows)):
        splits[split] = select_split(args.accepted_dataset, args.output, split, limit, tokenizer, seen)
    report = {
        "purpose": "small real-data engineering acceptance, not pretraining quality",
        "source": "ModelScope OmniData/LCCC raw/LCCC-base-split.zip",
        "revision": args.modelscope_revision,
        "source_archive_sha256": args.source_archive_sha256,
        "accepted_manifest_sha256": sha256_file(source_manifest),
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "selection": "first admitted rows in deterministic shard and row order",
        "cross_split_normalized_sha256_overlap": 0,
        "splits": splits,
    }
    (args.output / "acceptance_subset.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
