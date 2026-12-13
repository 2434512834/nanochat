"""Compare paired ablation records from a frozen JSON run manifest."""

import argparse
import json
from pathlib import Path

from nanochat.experiment_comparison import compare_paired_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--changed-factor", required=True)
    parser.add_argument("--metric", required=True)
    args = parser.parse_args()
    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(json.dumps(compare_paired_runs(
        records, changed_factor=args.changed_factor, metric=args.metric,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
