"""Bind an older checkpoint to its original tokenizer."""

import argparse
from pathlib import Path

from nanochat.checkpoint_manager import migrate_legacy_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Legacy model-tag directory")
    parser.add_argument("--step", type=int, required=True, help="Step to migrate")
    parser.add_argument("--target-dir", type=Path, required=True, help="Different model-tag directory")
    parser.add_argument("--tokenizer-dir", type=Path, help="Directory containing the original tokenizer.pkl")
    parser.add_argument("--trust-legacy-tokenizer", action="store_true",
                        help="Confirm that the supplied tokenizer belongs to a checkpoint without a fingerprint")
    parser.add_argument("--model-only", action="store_true", help="Migrate the model for inference without optimizer shards")
    args = parser.parse_args()
    if args.step < 0:
        parser.error("--step must be nonnegative")
    try:
        migrate_legacy_checkpoint(
            args.source_dir, args.step, args.target_dir, tokenizer_dir=args.tokenizer_dir,
            trust_legacy_tokenizer=args.trust_legacy_tokenizer, model_only=args.model_only,
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
