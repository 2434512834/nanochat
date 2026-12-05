"""Convert local multi-domain RLVR tasks to RL Parquet."""

import argparse
import os
from pathlib import Path

from data.parquet_records import iter_records as iter_parquet_records
from data.parquet_records import write_records
from data.raw_records import (
    JSON_WRAPPERS,
    decode_csv_fields,
    iter_structured_rows,
    unique_json_wrapper,
)
from nanochat.fingerprints import file_stat_identity
from nanochat.report_artifacts import ensure_distinct_paths


def iter_input(path):
    suffix = path.suffix.lower()
    identity = file_stat_identity(path.stat())
    with path.open("rb") as raw:
        if file_stat_identity(os.fstat(raw.fileno())) != identity:
            raise RuntimeError(f"{path}: source changed before conversion")
        if suffix == ".parquet":
            yield from iter_parquet_records(raw, stage="rl", source=path, allow_raw=True)
        else:
            for source, row in iter_structured_rows(
                path, raw=raw, wrappers=JSON_WRAPPERS,
                select_wrapper=lambda row: unique_json_wrapper(row, source=path) if "domain" not in row else None,
            ):
                if suffix == ".csv":
                    decode_csv_fields(row, ("verifier", "process_checks", "metadata"), source=source)
                yield source, row
        if file_stat_identity(os.fstat(raw.fileno())) != identity or file_stat_identity(path.stat()) != identity:
            raise RuntimeError(f"{path}: source changed during conversion")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Multi-domain RLVR JSON, JSONL, CSV or Parquet file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    ensure_distinct_paths({"input": args.input, "output": args.output})
    from nanochat.data_quality.multidomain import iter_normalized_records

    rows = iter_normalized_records(iter_input(args.input), path=args.input)
    count = write_records(args.output, rows, stage="rl", overwrite=args.overwrite)
    print(f"Wrote {count:,} RLVR task records to {args.output}")


if __name__ == "__main__":
    main()
