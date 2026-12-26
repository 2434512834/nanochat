"""Autoregressive addition without an executor. Only dataset construction computes sums."""

import argparse
import random
import re
from pathlib import Path

from lab import run, vocab_for
from modules import cases


def trace(u, v):
    carry = 0
    parts = []
    for a, b in zip(reversed(str(u)), reversed(str(v)), strict=True):
        s = int(a) + int(b) + carry
        parts.append(f"{a}+{b}+{carry}={s:02};")
        carry = s // 10
    return "".join(parts) + "答" + str(u + v)


def build(size=384):
    raw = cases(11, size, 1, True)
    rng = random.Random(581)
    extension = set()
    while len(extension) < 128:
        a, b = rng.sample(range(100, 1000), 2)
        extension.add(tuple(sorted([a, b])))
    raw["three"] = [(f"计算{u}+{v}", str(u + v)) for u, v in sorted(extension)]
    worked = {}
    for g, rows in raw.items():
        worked[g] = []
        for q, a in rows:
            u, v = map(int, re.findall(r"\d+", q))
            answer = trace(u, v)
            assert answer.split("答")[1] == a
            worked[g].append((q, answer))
    small = [
        (f"列式{u}+{v}+{c}", f"{u}+{v}+{c}={u + v + c:02};")
        for u in range(10)
        for v in range(10)
        for c in range(2)
    ]
    return raw, worked, {**worked, "train": worked["train"] + small}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seeds", type=int, nargs="+", default=[73, 127, 211])
    a = p.parse_args()
    sets = build(a.size)
    chars = sorted(set().union(*[vocab_for(x) for x in sets]))
    for seed in a.seeds:
        for label, data in zip(("direct", "trace", "digits"), sets):
            run(
                a.output / f"{label}-s{seed}",
                data,
                seed,
                a.steps,
                width=48,
                limit=40,
                train_eval=len(data["train"]),
                chars=chars,
            )
