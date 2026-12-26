"""Compare independent bench_training_prefetch workers, including restart."""

from collections import Counter
from pathlib import Path
import sys

import torch

from nanochat.checkpoint_manager import load_optimizer_checkpoint
from scripts.agent_resume_check import compare


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def checkpoint(folder, step):
    weights = load(folder / f"model_{step:06d}.pt")
    return weights["model_state_dict"], load_optimizer_checkpoint(
        folder, step, torch.device("cpu")
    )


def check(root):
    serial = root / "check" / "serial"
    for step in range(1, 5):
        expected = checkpoint(serial, step)
        if (root / "original").exists():
            compare(expected, checkpoint(root / "original", step))
        trace = load(serial / f"trace{step}.pt")
        counts = Counter(event[0] for event in trace)
        print(step, counts, flush=True)
        if (
            counts["step"] != 2
            or counts["logps"] != 64
            or counts["backward"] != 32
            or counts["advantages"] != 4
            or counts["group"] < 4
        ):
            raise ValueError("Incomplete policy trace")
        for name in ("v0", "v1", "v2", "v4", "restart"):
            folder = root / "check" / name
            compare(trace, load(folder / f"trace{step}.pt"), name)
            compare(expected, checkpoint(folder, step), name)
            print(name, step, "exact", flush=True)
    base = root / "perf" / "A-1"
    replay = load(base / "replay.pt")
    train, valid, weight, loss = load(base / "features.pt")
    for path in sorted((root / "perf").glob("*/result.json")):
        folder = path.parent
        compare(replay, load(folder / "replay.pt"), folder.name)
        compare(expected, checkpoint(folder, 4), folder.name)
        x, y, w, current_loss = load(folder / "features.pt")
        compare((train[1], valid[1]), (x[1], y[1]))
        errors = [
            (a - b).abs().max().item()
            for a, b in ((train[0], x[0]), (valid[0], y[0]), (weight, w))
        ]
        print(
            folder.name,
            "policy + replay exact; reward max abs train, valid, weight, loss",
            *errors,
            abs(loss - current_loss),
            flush=True,
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
