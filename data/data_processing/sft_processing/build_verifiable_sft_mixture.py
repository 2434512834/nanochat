"""Build a high-quality verifiable local SFT mixture JSONL."""

import argparse
import json

from tasks.eval_artifacts import atomic_write_json, atomic_write_text, ensure_distinct_paths
from nanochat.report_artifacts import records_to_jsonl
from nanochat.post_training.verifiable_sft_mix import build_verifiable_sft_mixture, load_verifiable_sft_config


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build verifiable SFT mixture from local JSON/JSONL sources"
    )
    parser.add_argument("--config", required=True, help="verifiable SFT mixture config JSON")
    parser.add_argument("--output", required=True, help="SFT JSONL output")
    parser.add_argument("--report-output", default="", help="optional JSON report output")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    paths = {"config": args.config, "output": args.output}
    if args.report_output:
        paths["report output"] = args.report_output
    ensure_distinct_paths(paths)

    records, report = build_verifiable_sft_mixture(load_verifiable_sft_config(args.config))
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
