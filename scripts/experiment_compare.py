"""Compare paired ablation records from a frozen JSON run manifest."""

import argparse
import json
from pathlib import Path

from nanochat.experiment_comparison import compare_paired_runs, promotion_decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--changed-factor", required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--promotion-seeds", type=int, nargs="+")
    parser.add_argument("--direction", choices=("higher", "lower"))
    parser.add_argument("--min-gain", type=float)
    parser.add_argument("--max-candidate-seconds", type=float)
    args = parser.parse_args()
    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    controls = dict(changed_factor=args.changed_factor, metric=args.metric)
    promotion = dict(seeds=args.promotion_seeds, direction=args.direction,
                     min_gain=args.min_gain, max_candidate_seconds=args.max_candidate_seconds)
    if all(value is None for value in promotion.values()):
        report = compare_paired_runs(records, **controls)
    else:
        if any(value is None for value in promotion.values()):
            parser.error("Promotion requires seeds, direction, minimum gain and maximum candidate device-seconds")
        report = promotion_decision(records, **controls, **promotion)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
