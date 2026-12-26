"""Measure phase peaks in a separate single-GPU BASE process, never for throughput.

Run with python -m experiments.local_training.phases NEW.jsonl <BASE flags>.
Resetting peak counters makes the trainer's last peak line local to its final phase.
"""
import json
import math
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch


def main():
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("Only a single-process probe is supported")
    path = Path(sys.argv.pop(1))
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from nanochat import checkpoint_manager
    from eval import loss_eval

    step = 0
    scored = 0
    evaluate, save = loss_eval.evaluate_bpb, checkpoint_manager.save_checkpoint
    check = loss_eval._require_finite_scored_losses

    def record(phase, **more):
        torch.cuda.synchronize()
        stats = torch.cuda.memory_stats()
        print(json.dumps(dict(phase=phase, step=step, allocated=torch.cuda.max_memory_allocated(),
                              reserved=torch.cuda.max_memory_reserved(), free=torch.cuda.mem_get_info()[0],
                              inactive_split=stats["inactive_split_bytes.all.current"],
                              retries=stats["num_alloc_retries"], ooms=stats["num_ooms"], **more),
                         allow_nan=False), file=stream, flush=True)
        torch.cuda.reset_peak_memory_stats()

    def post_step(opt, args, kwargs):
        nonlocal step
        step += 1
        record("update")

    def count(losses, label):
        nonlocal scored
        check(losses, label)
        if label == "BPB evaluation":
            scored += losses.numel()

    def validation(*args, **kwargs):
        nonlocal scored
        scored = 0
        torch.cuda.reset_peak_memory_stats()
        details = evaluate(*args, **kwargs)
        nats = details["bpb"] * math.log(2) * details["scored_bytes"]
        record("validation", bpb=details["bpb"], scored=scored, loss=nats / scored)
        return details

    def checkpoint(*args, **kwargs):
        torch.cuda.reset_peak_memory_stats()
        result = save(*args, **kwargs)
        record("checkpoint")
        return result

    with (path.open("x") as stream, register_optimizer_step_post_hook(post_step),
          patch.object(loss_eval, "_require_finite_scored_losses", count),
          patch.object(loss_eval, "evaluate_bpb", validation),
          patch.object(checkpoint_manager, "save_checkpoint", checkpoint)):
        runpy.run_module("scripts.base_train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
