"""Convert rejection-sampling rollout candidates into SFT JSONL."""

from __future__ import annotations

import argparse
import json

from tasks.eval_artifacts import (
    atomic_write_json,
    atomic_write_text,
    ensure_distinct_paths,
    parse_jsonl_bytes,
    stable_file_snapshot,
)
from nanochat.post_training.rejection_distillation import build_distilled_sft_dataset, records_to_jsonl


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build SFT data from rejection-sampling rollouts")
    parser.add_argument("--input", required=True, help="JSONL with prompt/messages and candidates")
    parser.add_argument("--output", required=True, help="distilled SFT JSONL")
    parser.add_argument("--report-output", default="", help="optional JSON report")
    parser.add_argument("--source-kind", choices=["teacher", "student"])
    parser.add_argument("--source-model", help="immutable teacher revision or student checkpoint ID")
    parser.add_argument(
        "--selector",
        choices=["majority", "confidence", "verifier", "prm", "hybrid"],
        default="hybrid",
    )
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument("--require-verifier", action="store_true")
    parser.add_argument("--verify-candidates", action="store_true", help="execute each row's declared verifier")
    parser.add_argument("--verifier-threshold", type=float, default=1.0)
    parser.add_argument("--no-dedupe", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.source_kind) != bool(args.source_model and args.source_model.strip()):
        parser.error("--source-kind and --source-model must be supplied together")

    paths = {"input": args.input, "output": args.output}
    if args.report_output:
        paths["report output"] = args.report_output
    ensure_distinct_paths(paths)

    data, identity = stable_file_snapshot(args.input)
    parsed = parse_jsonl_bytes(data, source=args.input)
    rows = []
    for line_number, row in parsed:
        if not isinstance(row, dict):
            raise ValueError(f"{args.input}:{line_number}: row must be a JSON object")
        rows.append(row)
    records, report = build_distilled_sft_dataset(
        rows,
        selector=args.selector,
        length_penalty=args.length_penalty,
        require_verifier=args.require_verifier,
        verifier_threshold=args.verifier_threshold,
        verify_candidates=args.verify_candidates,
        dedupe=not args.no_dedupe,
        generation_source=(
            {"kind": args.source_kind, "model": args.source_model.strip()}
            if args.source_kind else None
        ),
    )
    report["input"] = identity
    atomic_write_text(args.output, records_to_jsonl(records), overwrite=args.overwrite)
    if args.report_output:
        atomic_write_json(args.report_output, report, pretty=args.pretty, overwrite=args.overwrite)
    else:
        print(
            json.dumps(
                report, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True
            )
        )


if __name__ == "__main__":
    main()
