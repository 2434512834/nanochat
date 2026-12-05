"""Convert rejection-sampling rollout candidates into SFT JSONL."""

from __future__ import annotations

import argparse
import json
from tempfile import TemporaryFile

from tasks.eval_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
)
from nanochat.fingerprints import require_unchanged_file_snapshot, stable_file_identity, strict_json_loads
from nanochat.post_training.rejection_distillation import build_distilled_sft_dataset
from nanochat.report_artifacts import atomic_write_jsonl


def _read_rows(handle, path):
    for line_number, line in enumerate(handle, 1):
        if not line.strip():
            continue
        source = f"{path}:{line_number}"
        row = strict_json_loads(line, source=source)
        if not isinstance(row, dict):
            raise ValueError(f"{source}: row must be a JSON object")
        yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build SFT data from rejection-sampling rollouts")
    parser.add_argument("--input", required=True, help="JSONL with prompt/messages and candidates")
    parser.add_argument("--output", required=True, help="distilled SFT JSONL")
    parser.add_argument("--report-output", default="", help="optional JSON report")
    parser.add_argument(
        "--selector",
        choices=["majority", "confidence", "verifier", "prm", "hybrid"],
        default="hybrid",
    )
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument("--require-verifier", action="store_true")
    parser.add_argument("--verifier-threshold", type=float, default=1.0)
    parser.add_argument("--no-dedupe", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    paths = {"input": args.input, "output": args.output}
    if args.report_output:
        paths["report output"] = args.report_output
    ensure_distinct_paths(paths)

    with TemporaryFile() as snapshot:
        identity = stable_file_identity(args.input, copy_to=snapshot)
        snapshot.seek(0)
        records, report = build_distilled_sft_dataset(
            _read_rows(snapshot, args.input),
            selector=args.selector,
            length_penalty=args.length_penalty,
            require_verifier=args.require_verifier,
            verifier_threshold=args.verifier_threshold,
            dedupe=not args.no_dedupe,
        )
    require_unchanged_file_snapshot(args.input, identity)
    report["input"] = identity
    atomic_write_jsonl(args.output, records, overwrite=args.overwrite)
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
