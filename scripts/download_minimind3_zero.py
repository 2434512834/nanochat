"""Download or verify the two MiniMind-3 Zero training datasets."""

import argparse
from pathlib import Path

from scripts.fetch_training_corpora import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "data-local" / "minimind3_64m_zero",
    )
    parser.add_argument("--offline", action="store_true", help="Verify local files without network access.")
    args = parser.parse_args()
    run(args.output_dir, offline=args.offline, workers=2, profile="minimind-mini")


if __name__ == "__main__":
    main()
