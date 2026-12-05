"""Run heuristic data-poisoning and backdoor-trigger scans on JSONL."""

from __future__ import annotations

import argparse

from nanochat.data_quality.data_poisoning import detect_semantic_poisoning
from tasks.eval_artifacts import atomic_write_json, parse_jsonl_bytes, stable_file_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description="Heuristic JSONL data-poisoning audit")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--claim-key", default="claim")
    parser.add_argument("--source-key", default="source")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--source-concentration-threshold", type=float, default=0.8)
    parser.add_argument(
        "--fail-on-warning", action="store_true",
        help="Exit with status 2 when the scan reports a warning",
    )
    parser.add_argument(
        "--fail-on-inconclusive", action="store_true",
        help="Exit with status 2 when the scan is inconclusive",
    )
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    data, identity = stable_file_snapshot(args.input)
    records = []
    for line_number, row in parse_jsonl_bytes(data, source=args.input):
        if not isinstance(row, dict):
            raise ValueError(f"{args.input}:{line_number}: row must be an object")
        records.append(row)
    report = detect_semantic_poisoning(
        records,
        text_key=args.text_key,
        claim_key=args.claim_key,
        source_key=args.source_key,
        min_cluster_size=args.min_cluster_size,
        source_concentration_threshold=args.source_concentration_threshold,
    )
    report["input"] = identity
    atomic_write_json(args.output, report, pretty=args.pretty, overwrite=args.overwrite)
    if (args.fail_on_warning and report["status"] == "warning") or (
        args.fail_on_inconclusive and report["status"] == "inconclusive"
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
