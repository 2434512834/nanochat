"""Store the original LCCC-Base splits for nanochat without cleaning or deduplication."""

import argparse
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import ijson
import pyarrow as pa
import pyarrow.parquet as pq

SPLITS = {"train": ("train", 6820506), "val": ("valid", 20000), "test": ("test", 10000)}
SCHEMA = pa.schema([("text", pa.string()), ("turns", pa.list_(pa.string())), ("sample_id", pa.string())])


def convert(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=output.name + ".staging-") as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        _write_splits(source, staging)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)


def _write_splits(source, staging):
    counts = {}
    for split, (suffix, expected) in SPLITS.items():
        directory = staging / split
        directory.mkdir()
        count = 0
        with (source / f"LCCC-base_{suffix}.json").open("rb") as stream:
            rows = ijson.items(stream, "item")
            for shard in range((expected + 99999) // 100000):
                with pq.ParquetWriter(directory / f"{shard:05d}.parquet", SCHEMA) as writer:
                    remaining = min(100000, expected - count)
                    while remaining:
                        turns = list(islice(rows, min(8192, remaining)))
                        if not turns:
                            raise ValueError(f"{split} has fewer rows than expected")
                        if any(not isinstance(row, list) or not all(isinstance(turn, str) for turn in row)
                               for row in turns):
                            raise ValueError(f"Unexpected record schema in {split} at or after row {count}")
                        ids = [f"{split}:{i}" for i in range(count, count + len(turns))]
                        table = pa.Table.from_arrays(
                            [pa.array(["\n".join(row) for row in turns]), pa.array(turns, type=SCHEMA[1].type),
                             pa.array(ids)], schema=SCHEMA)
                        writer.write_table(table, row_group_size=512)
                        count += len(turns)
                        remaining -= len(turns)
                if (shard + 1) % 10 == 0:
                    print(f"{split}: {count:,}/{expected:,}", flush=True)
            sentinel = object()
            if next(rows, sentinel) is not sentinel:
                raise ValueError(f"{split} has extra rows")
        counts[split] = count
        print(f"{split}: {count:,} original rows", flush=True)
    (staging / "original_split_counts.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
