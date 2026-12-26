"""Frozen confirmation. Do not tune against confirmation outputs."""

import argparse
from pathlib import Path

from lab import run, vocab_for
from transfer import enriched

NOVEL = ("烦请复制{}并回复", "原样写下{}谢谢", "请照抄{}无需解释", "返回{}就行")


def confirm(n):
    groups = enriched(n, 1)
    groups["novel"] = [
        (NOVEL[i % 4].format(v), v) for i, (_, v) in enumerate(groups["same"])
    ]
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[73, 127, 211])
    p.add_argument("--sizes", type=int, nargs="+", default=[64, 96, 192, 384])
    a = p.parse_args()
    chars = vocab_for(confirm(384))
    for n in a.sizes:
        for seed in a.seeds:
            for label, index in (("plain", False), ("slot", True), ("end", "end")):
                run(
                    a.out / f"{label}-{n}-s{seed}",
                    confirm(n),
                    seed,
                    1600,
                    chars=chars,
                    index=index,
                    train_eval=n,
                )
