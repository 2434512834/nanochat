"""Export a bounded PyTorch profiler trace of a native training command.

Example: python -m scripts.performance_audit.profile_entry --out outputs/entry.json
         --skip 8 --steps 2 scripts.chat_dpo --source-dir ...
"""

import argparse
from contextlib import ExitStack
from functools import wraps
import importlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from unittest.mock import patch

from scripts.performance_audit.trace_summary import summarize


REGIONS = (
    ("nanochat.checkpoint_manager", "save_checkpoint", "checkpoint"),
    ("eval.stage_metrics", "evaluate_stage", "evaluation"),
    ("nanochat.engine", "Engine.generate_batch", "rollout"),
    ("nanochat.rollout", "sample_group", "rollout_group"),
    ("nanochat.rollout", "score", "verifier"),
    ("nanochat.training_routes.advantages", "group_advantages", "advantage"),
    ("nanochat.training_routes.preference", "batched_preference_loss", "preference_forward"),
    ("nanochat.training_routes.stage_optimizer", "prepare_stage_update", "gradient_check"),
)


def label(stack, module, dotted, name):
    owner = importlib.import_module(module)
    parent, delimiter, member = dotted.rpartition(".")
    if delimiter:
        owner = getattr(owner, parent)
    function = getattr(owner, member)

    @wraps(function)
    def traced(*args, **kwargs):
        with torch.profiler.record_function(f"audit.{name}"):
            return function(*args, **kwargs)

    stack.enter_context(patch.object(owner, member, traced))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip", type=int, default=5)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--eager-regions", action="store_true",
                        help="add Python spans around selected eager stage calls")
    parser.add_argument("module", choices=("scripts.base_train", "scripts.chat_sft", "scripts.chat_rl",
                                           "scripts.rlvr_train", "scripts.chat_dpo", "scripts.cpt_train",
                                           "scripts.distill_train"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.skip < 0 or args.steps < 1:
        parser.error("expected a nonnegative skip and a positive step count")
    if any(token.startswith("--train-profile-dir") for token in args.args):
        parser.error("PyTorch profilers cannot be nested; use the native profiler or this wrapper")
    rank = os.getenv("RANK", "0")
    path = args.out
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        path = path.with_name(f"{path.stem}.rank{rank}{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    # Compilation, loading and the remaining intervening stage code are native.
    # A post-step hook gives a boundary without changing optimizer math or sampling.
    updates = 0

    def publish(prof):
        prof.export_chrome_trace(str(path))
        receipt = summarize(path)
        receipt.update(module=args.module, rank=int(rank), hook_updates=updates,
                       skip=args.skip, requested_active_steps=args.steps,
                       complete_window=updates >= args.skip + args.steps)
        output = path.with_suffix(".summary.json")
        output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    with ExitStack() as stack:
        if args.eager_regions:
            for module, dotted, name in REGIONS:
                label(stack, module, dotted, name)
        warmup = int(args.skip > 0)
        prof = stack.enter_context(torch.profiler.profile(
            activities=activities, on_trace_ready=publish,
            schedule=torch.profiler.schedule(wait=args.skip - warmup, warmup=warmup,
                                             active=args.steps, repeat=1)))

        def tick(*_):
            nonlocal updates
            updates += 1
            prof.step()

        hook = register_optimizer_step_post_hook(tick)
        original_argv = sys.argv
        try:
            sys.argv = [args.module, *args.args]
            runpy.run_module(args.module, run_name="__main__")
        finally:
            sys.argv = original_argv
            hook.remove()
    if not path.is_file():
        raise RuntimeError(f"No profile window exported after {updates} optimizer steps. Lower --skip.")


if __name__ == "__main__":
    main()
