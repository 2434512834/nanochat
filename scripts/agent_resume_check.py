"""Process-level exact comparison using the small, unconstrained Agent policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from nanochat.agent.inference import offline
from nanochat.checkpoint_manager import load_optimizer_checkpoint


def worker(args):
    import socket
    from scripts import stage_train
    from nanochat.training_routes import policy
    from nanochat.training_routes.agent_audit import AgentAudit

    def deny(event, values):
        if event in ("socket.connect", "socket.sendto") and values[0].family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("Unexpected IP access during isolated Agent training")

    sys.addaudithook(deny)
    target = args.output_dir / args.worker
    source = args.data
    save, score, before = stage_train.save_checkpoint, policy.token_logps, AgentAudit.before_step
    digest = hashlib.sha256()

    def record(tensor):
        value = tensor.detach().cpu().contiguous()
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())

    def observe(*a, **kw):
        value = score(*a, **kw)
        record(value)
        return value

    def gradients(self, model, *a, **kw):
        nonlocal digest
        for param in model.parameters():
            if param.grad is not None:
                record(param.grad)
        self.report["logps_and_gradients_sha256"] = digest.hexdigest()
        digest = hashlib.sha256()
        return before(self, model, *a, **kw)

    def boundary(directory, step, *a, **kw):
        save(directory, step, *a, **kw)
        if step == args.stop and step < 4:
            # Only after the writer has published the complete boundary.
            os._exit(75)

    stage_train.save_checkpoint = boundary
    policy.token_logps = observe
    AgentAudit.before_step = gradients
    sys.argv = ["agent_train", "--require-agent-steps", "--verifier=mixed", "--agent-audit",
                "--data-guard=reject", "--cuda-graph=off", "--attention-backend=sdpa",
                f"--source-dir={source/'cold'}", f"--source-step={args.step}", f"--device={args.device}",
                f"--output-dir={target}", "--steps=4", "--save-every=1", "--lr=0.0001",
                "--group-size=8", "--reply-budget=48", "--temperature=0.65", "--dynamic-retries=2",
                "--accumulation-steps=2", "--kl-coef=0.01", "--seed=42",
                f"--train={source/'train.jsonl'}", f"--validation={source/'dev.jsonl'}",
                f"--prefetch-groups={2 if args.worker == 'prefetch' else 0}"]
    if args.resume:
        sys.argv.append(f"--resume-step={args.resume}")
    stage_train.main("rlvr")


def compare(a, b, path="state"):
    if type(a) is not type(b):
        raise ValueError(f"{path} type changed")
    if torch.is_tensor(a):
        if a.dtype != b.dtype or not torch.equal(a, b):
            raise ValueError(f"{path} tensor differs")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"{path} keys differ")
        for key in a:
            compare(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            compare(left, right, f"{path}[{i}]")
    elif a != b:
        raise ValueError(f"{path} differs")


def trace(root):
    rows = [json.loads(line) for line in (root/"agent_updates.jsonl").read_text().splitlines()]
    if len(rows) != 4 or any(row["optimizer_steps"] != 1 for row in rows):
        raise ValueError("Expected four committed updates")
    for row in rows:
        for key in ("elapsed", "seconds", "cpu_rss_bytes", "peak_cuda_bytes", "updates_per_second",
                    "supervised_tokens_per_second", "rollouts_per_second"):
            row.pop(key)
        for rollout in row["rollouts"]:
            rollout.pop("seconds")
            for event in rollout["events"]:
                for key in ("episode_id", "rollout_id", "call_id", "elapsed_seconds"):
                    event.pop(key)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Output of scripts.agent_micro")
    parser.add_argument("--step", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--worker", choices=("full", "two", "twice", "prefetch"))
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--stop", type=int, default=4)
    args = parser.parse_args()
    offline()
    if args.worker:
        return worker(args)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    for name, stops in (("full", [4]), ("two", [2, 4]), ("twice", [1, 2, 4]), ("prefetch", [4])):
        start = 0
        for end in stops:
            cmd = [sys.executable, "-m", "scripts.agent_resume_check", "--data", str(args.data),
                   "--step", str(args.step), "--output-dir", str(root), "--device", args.device,
                   "--worker", name, "--resume", str(start), "--stop", str(end)]
            with (root/f"{name}-{end}.log").open("xb") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode != (75 if end < 4 else 0):
                raise RuntimeError(f"Worker failed: {name}-{end}.log")
            start = end
        compare(trace(root/"full"), trace(root/name), "episodes")
        for step in range(1, 5):
            def state(folder):
                weights = torch.load(folder/f"model_{step:06d}.pt", map_location="cpu", weights_only=True)
                return weights["model_state_dict"], load_optimizer_checkpoint(folder, step, torch.device("cpu"))
            compare(state(root/"full"), state(root/name))
        print(args.device, name, "exact", flush=True)


if __name__ == "__main__":
    main()
