"""Convert local multi-domain RLVR tasks to RL Parquet."""

import argparse
from pathlib import Path

from data.parquet_records import write_records
from nanochat.report_artifacts import ensure_distinct_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Multi-domain RLVR JSONL file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    ensure_distinct_paths({"input": args.input, "output": args.output})
    from nanochat.data_quality.multidomain import load_records

    rows = load_records(args.input)
    count = write_records(args.output, rows, stage="rl", overwrite=args.overwrite)
    print(f"Wrote {count:,} RLVR task records to {args.output}")


if __name__ == "__main__":
    main()
