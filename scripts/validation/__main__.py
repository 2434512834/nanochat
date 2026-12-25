"""Run selected independent checks. With no selection this only lists the plan."""
import argparse
import math
import os
from pathlib import Path
import sys

from .reports import PROFILES, ROOT, encode, read


def numbers(raw, *, zero=False):
    values = []
    for item in raw.lower().split(","):
        factor = {"k": 1024, "m": 1024**2}.get(item[-1:])
        value = int(item[:-1]) * factor if factor else int(item)
        if value < int(not zero) or value in values:
            raise ValueError("Expected distinct positive integers")
        values.append(value)
    return values


def options(argv=None):
    config = read(PROFILES)
    levels = config["levels"]
    modules = [name for level in levels.values() for name in level] + config["extra"]
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--level", action="append", help="Comma-separated level numbers, e.g. 0,1,2")
    p.add_argument("--module", action="append", help="Comma-separated modules: " + ", ".join(modules))
    p.add_argument("--profile", choices=config["hardware"], default="cpu")
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"))
    p.add_argument("--seeds", "--seed", default="42")
    p.add_argument("--timeout", type=int, default=900, help="Seconds per selected module and seed")
    p.add_argument("--estimate-seconds", type=int, help="Expected duration from a comparable run")
    p.add_argument("--disk-gib", type=float, default=1)
    p.add_argument("--vram-gib", type=float, help="Per-process CUDA allocator cap, GiB")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true", help="Continue the exact --output plan, retrying non-PASS")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--offline", action="store_true", default=True, help="Always enabled for this runner")
    p.add_argument("--formal", action="store_true", help="Use formal coverage and evidence requirements")
    p.add_argument("--compare", type=Path, help="Previous report.json")
    p.add_argument("--reports", nargs="+", type=Path, help="Input report.json files for L6 or --summary")
    p.add_argument("--summary", action="store_true", help="Combine reports without running probes")
    p.add_argument("--backend", default="auto", help="Model loading and BASE attention backend")
    p.add_argument("--backends", default="auto,math", help="Attention benchmark candidates")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=4, help="Timed steps per attention repeat")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--lengths", default="64,128", help="Attention benchmark lengths")
    p.add_argument("--contexts", help="Context budgets incl. output, e.g. 2k,4k or all")
    p.add_argument("--context-repeats", type=int, default=1)
    p.add_argument("--context-update", action="store_true",
                   help="One disposable update per context using the supplied model in memory")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--stages", default="all")
    for name in ("checkpoint", "tokenizer", "dataset", "evidence", "answers", "compare-answers",
                 "train-data", "events", "suite", "recover"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--suite-sha256", help="Required for official zh_eval suite")
    p.add_argument("--start-training", action="store_true", help="Opt into a new, isolated BASE stability run")
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--train-length", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--max-loss", type=float, help="Optional absolute stop threshold, nats/target")
    args = p.parse_args(argv)
    try:
        chosen = [name for group in args.level or [] for level in group.split(",") for name in levels[level]]
        chosen += [m for group in args.module or [] for m in group.split(",")]
        if set(chosen) - set(modules):
            p.error(f"Unknown module. Select from {modules}")
        args.modules = list(dict.fromkeys(chosen))
        args.seeds = numbers(args.seeds, zero=True)
        args.lengths = numbers(args.lengths)
        args.contexts = (config["context_lengths"] if args.contexts == "all"
                         else numbers(args.contexts or "2k"))
    except (ValueError, KeyError) as e:
        p.error(f"Invalid level, seed or length: {e}")
    del args.level, args.module
    profile = config["hardware"][args.profile]
    args.device = profile["device"]
    args.dtype = args.dtype or profile["dtype"]
    if args.vram_gib is None:
        args.vram_gib = profile["limit_gib"]
    if (not 0 <= args.vram_gib <= profile["vram_gib"] or (args.device == "cuda" and not args.vram_gib)
            or not 0 <= args.disk_gib < math.inf or max(args.seeds) >= 2**32
            or args.warmup < 0 or min(args.steps, args.repeats, args.timeout, args.context_repeats,
                                      args.train_steps, args.depth, args.save_every, args.max_new_tokens) < 1
            or min(args.contexts + args.lengths + [args.train_length]) < 2
            or (args.estimate_seconds is not None and args.estimate_seconds <= 0)
            or (args.max_loss is not None and not 0 < args.max_loss < math.inf)):
        p.error("Invalid resource, sampling, training or timing limits")
    if (args.start_training and ("stability" not in args.modules or not args.formal or args.events
                                 or args.checkpoint or args.summary)):
        p.error("--start-training requires --formal --module stability without --events or --checkpoint")
    if args.recover and (not args.start_training or len(args.seeds) != 1):
        p.error("--recover requires --start-training and a single seed")
    if args.resume and (not args.output or args.summary):
        p.error("--resume requires --output and a module selection")
    if args.summary and (not args.reports or args.modules):
        p.error("--summary takes --reports instead of a module selection")
    if "native-context" in args.modules and max(args.contexts) > 256 and not args.formal:
        p.error("Use --formal for native update probes above 256 tokens")
    if args.context_update and ("context" not in args.modules or not args.formal):
        p.error("--context-update requires --formal and context")
    if args.compare_answers and not (args.answers or args.checkpoint):
        p.error("--compare-answers requires either --answers or --checkpoint")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().absolute())
    args.reports = [path.expanduser().absolute() for path in args.reports or []]
    return args


def main(argv=None):
    args = options(argv)
    if not args.modules and not args.summary:
        print(encode(read(PROFILES)))
        return 0
    if args.dry_run:
        print(encode({k: str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items() if k != "reports"}
                     | {"reports": list(map(str, args.reports)), "status": "NOT VERIFIED"}))
        return 0
    if sys.platform != "linux" or Path.cwd().resolve() != ROOT:
        raise SystemExit("Run from the repository root under WSL/Linux")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Invoke one supervisor outside torchrun")
    from .runner import run
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
