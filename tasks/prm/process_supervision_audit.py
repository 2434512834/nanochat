"""Audit step-level process-supervision JSONL before PRM training."""

import argparse
import json
from pathlib import Path

from tasks.eval_artifacts import atomic_write_json
from nanochat.post_training.process_reward import audit_process_records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit PRM step-level supervision data")
    parser.add_argument("--input", required=True, help="process-supervision JSONL")
    parser.add_argument("--output", default="", help="write JSON audit report")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    report = audit_process_records(args.input)
    report["source"] = str(Path(args.input).resolve(strict=False))
    if args.output:
        atomic_write_json(args.output, report, pretty=args.pretty, overwrite=args.overwrite)
    else:
        print(
            json.dumps(
                report, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True
            )
        )


if __name__ == "__main__":
    main()
