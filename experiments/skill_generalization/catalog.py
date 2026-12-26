"""Individual ablations and a single multitask model. No task IDs in the prompt."""

import argparse
from pathlib import Path

from lab import run
from modules import cases


def joint(tasks):
    out = {"train": []}
    for t, groups in tasks.items():
        out["train"].extend(groups["train"])
        out.update({f"{t:02}-{g}": rows for g, rows in groups.items() if g != "train"})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--panel", type=int, default=0)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(1, 24)))
    p.add_argument("--joint", action="store_true")
    p.add_argument("--varied", action="store_true")
    p.add_argument("--index", choices=("none", "slot", "end"), default="none")
    p.add_argument("--dim", type=int, default=128)
    args = p.parse_args()
    groups = {t: cases(t, args.size, args.panel, args.varied) for t in args.tasks}
    jobs = (
        {"joint": joint(groups)}
        if args.joint
        else {f"{t:02}": g for t, g in groups.items()}
    )
    for name, data in jobs.items():
        width = max(len(q) + len(a) + 2 for q, a in data["train"])
        run(
            args.out / name,
            data,
            seed=args.seed,
            steps=args.steps,
            width=(width + 15) // 16 * 16,
            index={"none": False, "slot": True, "end": "end"}[args.index],
            dim=args.dim,
            limit=40,
            train_eval=len(data["train"]),
        )
