"""torchrun CPU-only DCP pack/restore for published BASE checkpoint files."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("pack", "restore"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--timeout-minutes", type=int, default=60)
        if name == "pack":
            command.add_argument("--step", type=int, required=True)
        else:
            command.add_argument("--inventory-sha256", required=True)
    args = parser.parse_args()
    if not 1 <= args.timeout_minutes <= 1440:
        parser.error("timeout must be between 1 and 1440 minutes")
    if args.operation == "restore" and not re.fullmatch("[0-9a-f]{64}", args.inventory_sha256):
        parser.error("restore requires the independently retained inventory SHA-256")
    if int(os.getenv("TORCHELASTIC_MAX_RESTARTS", "0")):
        parser.error("use torchrun with --max-restarts=0 for one-shot archival")
    if "RANK" not in os.environ:
        parser.error("start the IO workers with torchrun")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch.distributed as dist
    from nanochat.distributed.archive import transfer
    dist.init_process_group("gloo", timeout=timedelta(minutes=args.timeout_minutes))
    try:
        result = transfer(args.source, args.output, step=getattr(args, "step", None),
                          inventory_sha256=getattr(args, "inventory_sha256", None))
        if dist.get_rank() == 0:
            print(json.dumps(result, sort_keys=True), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
