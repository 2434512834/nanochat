"""Materialize a distributed checkpoint into standard model/meta files."""

import argparse
import json

from nanochat.runtime.paths import default_base_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", default=default_base_dir())
    parser.add_argument("--source", choices=["base", "mid", "sft", "dpo", "rl"], default="base")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--repair-partial", action="store_true")
    args = parser.parse_args(argv)
    if args.step < 0:
        parser.error("--step must be non-negative")

    from nanochat.runtime.checkpoint_manager import (
        checkpoint_family_directory,
        materialize_distributed_model_checkpoint,
    )

    directory = checkpoint_family_directory(args.source, args.model_tag, base_dir=args.base_dir)
    result = materialize_distributed_model_checkpoint(
        directory, args.step, repair_partial=args.repair_partial
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
