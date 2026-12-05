"""Convert local supervised fine-tuning conversations to SFT Parquet."""

import argparse
from pathlib import Path

from data.parquet_records import write_records
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.data_quality.text_cleaning import DEFAULT_SFT_TEXT_PROFILE, TEXT_PROFILES
from nanochat.report_artifacts import ensure_distinct_paths


def check_content_safety(row, *, source):
    for message in row["messages"]:
        for field in ("content", "reasoning_content"):
            if field not in message:
                continue
            for finding in scan_text_safety(message[field]):
                if finding.category in BLOCKING_CATEGORIES or finding.severity in BLOCKING_SEVERITIES:
                    raise ValueError(f"{source}: SFT {field} blocked by content safety ({finding.label})")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="SFT JSON, JSONL, CSV or Parquet file or directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--format", choices=("auto", "messages", "sharegpt", "prompt_completion"), default="auto"
    )
    parser.add_argument("--text-profile", choices=TEXT_PROFILES, default=DEFAULT_SFT_TEXT_PROFILE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    ensure_distinct_paths({"input": args.input, "output": args.output})
    from data.sft.records import iter_records
    from nanochat.post_training.sft_records import normalize_record

    rows = (
        check_content_safety(
            normalize_record(row, fmt=args.format, source=source, text_profile=args.text_profile),
            source=source,
        )
        for source, row in iter_records(
            args.input, exclude_path=args.output.resolve(), allow_raw_parquet=True,
        )
    )
    count = write_records(args.output, rows, stage="sft", overwrite=args.overwrite)
    print(f"Wrote {count:,} SFT records to {args.output}")


if __name__ == "__main__":
    main()
