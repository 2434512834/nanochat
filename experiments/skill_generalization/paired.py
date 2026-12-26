"""Matched comparisons with identical char set, initialization, examples, and order."""

import argparse
from pathlib import Path

from catalog import joint
from lab import run, vocab_for
from modules import cases


def paired(panel=1, size=384):
    arms = [
        joint({t: cases(t, size, panel, v) for t in range(1, 24)})
        for v in (False, True)
    ]
    assert [a for _, a in arms[0]["train"]] == [a for _, a in arms[1]["train"]]
    assert all(rows == arms[1][k] for k, rows in arms[0].items() if k != "train")
    return arms


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[73, 127, 211])
    p.add_argument("--steps", type=int, default=8000)
    a = p.parse_args()
    arms = paired()
    chars = sorted(set(vocab_for(arms[0])) | set(vocab_for(arms[1])))
    for seed in a.seeds:
        for style, data in zip(("base", "varied"), arms):
            run(
                a.out / f"{style}-s{seed}",
                data,
                seed,
                a.steps,
                width=64,
                dim=192,
                chars=chars,
                limit=40,
                train_eval=len(data["train"]),
            )
