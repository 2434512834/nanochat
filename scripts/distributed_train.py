"""Launch fixed-topology parallel BASE with torchrun. Arguments after -- go to BASE."""

import argparse
import os
import sys
from pathlib import Path

from nanochat.distributed.topology import ParallelConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parallel-config", type=Path, required=True)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr")
    parser.add_argument("--master-port", type=int)
    parser.add_argument("--max-restarts", type=int, default=0)
    parser.add_argument("--rdzv-id", help="unique, identical job ID on every node")
    parser.add_argument("base_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    config = ParallelConfig.read(args.parallel_config)
    if not 0 <= args.node_rank < config.nodes or args.max_restarts < 0:
        parser.error("invalid --node-rank or --max-restarts")
    if args.base_args[:1] != ["--"] or not args.base_args[1:]:
        parser.error("provide BASE arguments after --")
    if any(opt.split("=", 1)[0] in ("--parallel-config", "--qwen") for opt in args.base_args[1:]):
        parser.error("nested parallel config and Qwen dispatch are not supported")
    if "RANK" in os.environ or "LOCAL_RANK" in os.environ:
        parser.error("do not nest distributed_train inside torchrun")
    command = [sys.executable, "-m", "torch.distributed.run",
               f"--nnodes={config.nodes}", f"--nproc-per-node={config.local_size}",
               f"--max-restarts={args.max_restarts}"]
    if config.nodes == 1:
        if args.master_addr or args.master_port is not None or args.rdzv_id:
            parser.error("single-node launch uses a standalone rendezvous")
        command.append("--standalone")
    else:
        if not args.master_addr or not args.master_port or not 0 < args.master_port <= 65535:
            parser.error("multi-node launch requires --master-addr and --master-port")
        command += [f"--node-rank={args.node_rank}", f"--master-addr={args.master_addr}",
                    f"--master-port={args.master_port}"]
        if args.max_restarts and not args.rdzv_id:
            parser.error("multinode restart requires a fresh shared --rdzv-id")
        if args.rdzv_id:
            command.append(f"--rdzv-id={args.rdzv_id}")
    command += ["--module", "scripts.base_train", f"--parallel-config={args.parallel_config.resolve()}",
                *args.base_args[1:]]
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
