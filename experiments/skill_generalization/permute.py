"""Training-only symbol relabeling. Each augmented prompt counts toward unique data."""

import argparse
import random
import re
from pathlib import Path
from string import ascii_uppercase, digits

from commands import make
from lab import run, vocab_for


def expand(n=192, repeats=8):
    data = make(n, True)
    initial = data["train"]
    used = {
        re.search("[A-Z0-9]+", q).group() for rows in data.values() for q, _ in rows
    }
    rng = random.Random(3430)
    symbols = ascii_uppercase + digits
    for _ in range(repeats - 1):
        for i in range(n):
            block = initial[4 * i : 4 * i + 4]
            value = block[0][1]
            while True:
                table = str.maketrans(
                    symbols, "".join(rng.sample(symbols, len(symbols)))
                )
                new = value.translate(table)
                if new not in used and "ABC" not in new and "ADC" not in new:
                    break
            used.add(new)
            data["train"].extend(
                (q.translate(table), a.translate(table)) for q, a in block
            )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[73, 127, 211])
    p.add_argument("--steps", type=int, default=4800)
    a = p.parse_args()
    arms = [
        ("base", make(192, True)),
        ("permute", expand()),
        ("fresh", make(1536, True)),
    ]
    chars = sorted(set().union(*(vocab_for(data) for _, data in arms)))
    for seed in a.seeds:
        for name, data in arms:
            run(
                a.out / f"{name}-s{seed}",
                data,
                seed,
                a.steps,
                width=48,
                index="end",
                chars=chars,
                limit=32,
                train_eval=len(data["train"]),
            )
