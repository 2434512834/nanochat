"""Export a selected checkpoint configuration for inspection or FP8 probes."""

import argparse
import json
from pathlib import Path

from nanochat.checkpoint_manager import export_checkpoint_model_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        config = export_checkpoint_model_config(args.checkpoint_dir, args.step)
        with args.output.open("x", encoding="utf-8") as destination:
            destination.write(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
