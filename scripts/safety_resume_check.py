"""Offline subprocess comparison of exact four-update safety recipes."""

import hashlib
import json
import os
import subprocess
import sys
import time

import torch

from nanochat.checkpoint_manager import load_optimizer_checkpoint
from scripts.agent_resume_check import compare
from scripts.safety_train import args_parser, run


def worker(args, stop):
    from scripts import stage_train
    from nanochat.training_routes.agent_audit import AgentAudit

    before, save = AgentAudit.before_step, stage_train.save_checkpoint

    def observe(self, model, norm, lr, examples, splits):
        h = hashlib.sha256()
        for name, p in model.named_parameters():
            if p.grad is not None:
                h.update(name.encode())
                h.update(
                    p.grad.detach()
                    .cpu()
                    .contiguous()
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
        self.report.update(
            gradient_sha256=h.hexdigest(),
            advantages_trace=list(self.advantages),
            inputs_sha256=hashlib.sha256(json.dumps(examples).encode()).hexdigest(),
            input_tokens=sum(len(x) for ex in examples for x, _ in ex),
        )
        return before(self, model, norm, lr, examples, splits)

    def boundary(directory, step, *a, **kw):
        save(directory, step, *a, **kw)
        if step == stop and step < 4:
            os._exit(75)

    AgentAudit.before_step, stage_train.save_checkpoint = observe, boundary
    run(args)


def trace(folder):
    rows = [
        json.loads(x) for x in (folder / "agent_updates.jsonl").read_text().splitlines()
    ]
    if len(rows) != 4 or any(
        x["optimizer_steps"] != 1 or x["parameter_delta"] <= 0 for x in rows
    ):
        raise ValueError("Expected four real updates")
    for row in rows:
        for key in (
            "elapsed",
            "cpu_rss_bytes",
            "peak_cuda_bytes",
            "updates_per_second",
            "supervised_tokens_per_second",
            "rollouts_per_second",
            "seconds",
        ):
            row.pop(key, None)
        for item in row.get("rollouts", []):
            item.pop("seconds")
    return rows


def state(folder, step):
    weights = torch.load(
        folder / f"model_{step:06d}.pt", map_location="cpu", weights_only=True
    )
    return weights["model_state_dict"], load_optimizer_checkpoint(
        folder, step, torch.device("cpu")
    )


def main():
    parser = args_parser()
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.stop:
        return worker(args, args.stop)
    root = args.output_dir
    cfg = json.loads(args.config.read_text())
    if cfg["stage_budget"] != 4 or cfg.get("save_every", 1) != 1 or args.resume_step:
        parser.error("Use four steps and start fresh")
    root.mkdir(parents=True)
    for name, stops in (("full", [4]), ("two", [2, 4]), ("twice", [1, 2, 4])):
        start = 0
        for stop in stops:
            command = [
                sys.executable,
                "-m",
                "scripts.safety_resume_check",
                *sys.argv[1:],
                "--output-dir",
                str(root / name),
                "--resume-step",
                str(start),
                "--stop",
                str(stop),
            ]
            started = time.monotonic()
            with (root / f"{name}-{stop}.log").open("xb") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            print(name, start, stop, time.monotonic() - started, flush=True)
            if result.returncode != (75 if stop < 4 else 0):
                raise RuntimeError(f"Check {root}/{name}-{stop}.log")
            start = stop
        compare(trace(root / "full"), trace(root / name))
        compare(
            (root / "full/safety_training_manifest.json").read_bytes(),
            (root / name / "safety_training_manifest.json").read_bytes(),
        )
        for step in range(1, 5):
            compare(state(root / "full", step), state(root / name, step))
        print(args.device, args.method, name, "exact", flush=True)


if __name__ == "__main__":
    main()
