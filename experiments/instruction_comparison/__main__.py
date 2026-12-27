"""Run an offline A/B/C comparison. Subcommands also allow independent arm training and resume."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from experiments.instruction_comparison.data import convert_workbook, prepare
from experiments.instruction_comparison.evaluation import evaluate
from experiments.instruction_comparison.training import train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action",required=True)
    converter = sub.add_parser("convert-xlsx", allow_abbrev=False)
    converter.add_argument("run", type=Path, help="New conversion output directory")
    converter.add_argument("--xlsx", type=Path, required=True)
    for name in ("all","prepare","train","evaluate"):
        p = sub.add_parser(name,allow_abbrev=False)
        p.add_argument("run",type=Path,help="Comparison directory")
        if name in ("all","prepare"):
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--data-dir",type=Path)
            source.add_argument("--xlsx",type=Path,help="Workbook containing 训练集、验证集、测试集 worksheets")
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--jieba",action="store_true",help="Segment with Jieba before regex and BPE")
            mode.add_argument("--character",action="store_true",
                              help="Train a Unicode character vocabulary with UTF-8 byte fallback")
            p.add_argument("--keep-workbook-rows", action="store_true", help="Use all workbook rows as provided")
            p.add_argument("--vocab-size",type=int,help="Vocabulary cap including special tokens (default 32768)")
            p.add_argument("--smoke",action="store_true",help="Use dev for a functional check; no blind score")
            p.add_argument("--seed",type=int,default=745)
            p.add_argument("--context",type=int,default=96)
            p.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="float32")
            p.add_argument("--parent",type=Path,help="Common registry-v2 native checkpoint directory")
            p.add_argument("--parent-step",type=int)
        if name in ("train","all","evaluate"):
            p.add_argument("--steps",type=int,required=True,help="Final scheduled update, unchanged on resume")
            p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
        if name in ("train","all"):
            p.add_argument("--micro-batch",type=int,default=3,help="Conversation slots per rank per forward")
            p.add_argument("--accum",type=int,default=2)
            p.add_argument("--save-every",type=int,default=0)
            p.add_argument("--lr",type=float,default=.002)
        if name == "all":
            p.add_argument("--nproc",type=int,default=1)
        if name == "train":
            p.add_argument("--arm",choices=("A","B","C"),required=True)
            p.add_argument("--weights",type=float,nargs=3,metavar=("DIRECT","UNDERSTAND","EXECUTE"))
            p.add_argument("--resume",action="store_true")
            p.add_argument("--stop-after",type=int,help="Save and stop after this many additional updates")
        if name in ("evaluate","all"):
            p.add_argument("--output",type=Path,help="New report directory (default RUN/evaluation)")
            p.add_argument("--answer-budget",type=int,default=32)
            p.add_argument("--understanding-budget",type=int,default=32)
            p.add_argument("--repeats",type=int,default=3)
            p.add_argument("--prefill-chunk-size", type=int)
            p.add_argument("--ins-sampler", choices=("eager", "cuda-graph"), default="eager")
    args = parser.parse_args(argv)
    if args.action == "convert-xlsx":
        return convert_workbook(args)
    if args.action == "prepare":
        return prepare(args)
    if args.action == "evaluate":
        return evaluate(args)
    if args.action == "train":
        return train(args)
    if int(os.environ.get("WORLD_SIZE",1)) != 1 or args.nproc < 1:
        parser.error("Launch all once and set --nproc for distributed arm training")
    prepare(args)
    for arm in ("A","B","C"):
        if args.nproc == 1:
            args.arm, args.weights, args.resume, args.stop_after = arm, None, False, None
            train(args)
        else:
            subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone",
                            f"--nproc_per_node={args.nproc}","-m","scripts.chat_sft","instruction-comparison",
                            str(args.run),"--arm",arm,"--steps",str(args.steps),"--device",args.device,
                            "--accum",str(args.accum),"--micro-batch",str(args.micro_batch),
                            "--lr",str(args.lr),"--save-every",str(args.save_every)],check=True)
    evaluate(args)


if __name__ == "__main__":
    main()
