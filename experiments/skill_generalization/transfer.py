"""Additional data experiment. Both arms see the same examples and training schedule."""

import argparse
import random
from pathlib import Path
from string import digits

from copy_cases import FORMS, LETTERS, REWRITE, build
from lab import run, vocab_for


def enriched(n, panel):
    frozen = [build(384, variant=p) for p in (0, 1)]
    groups = frozen[panel]
    forbidden = {
        v
        for split in frozen
        for k, rows in split.items()
        if k != "train"
        for _, v in rows
    }
    for p in (0, 1):
        r = random.Random(443 + p)
        pairs = []
        for i in range(128):
            while True:
                v = "".join(r.choices(LETTERS + digits, k=r.randint(3, 9)))
                if (
                    v not in forbidden
                    and any(c.isdigit() for c in v)
                    and not v.isdigit()
                ):
                    break
            forbidden.add(v)
            pairs.append((REWRITE[i % 4].format(v), v))
        if panel == p:
            groups["mixed_symbols"] = pairs
    train = [("复制ABC给我", "ABC")]
    r = random.Random(833)
    for i in range(1, n):
        alphabet = r.choice([LETTERS, LETTERS, digits, LETTERS + digits])
        while True:
            v = "".join(r.choices(alphabet, k=r.randint(3, 9)))
            if v not in forbidden and "ADC" not in v and "ABC" not in v:
                break
        train.append((FORMS[i % len(FORMS)].format(v), v))
        forbidden.add(v)
    groups["train"] = train
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--panel", type=int, choices=(0, 1), default=0)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--sizes", type=int, nargs="+", default=[192, 384, 768])
    parser.add_argument("--seeds", type=int, nargs="+", default=[41])
    args = parser.parse_args()
    chars = vocab_for(build())
    for n in args.sizes:
        for seed in args.seeds:
            for name, idx, data in [
                ("raw", False, build(n, variant=args.panel)),
                ("hint", True, build(n, variant=args.panel)),
                ("diverse", False, enriched(n, args.panel)),
                ("both", True, enriched(n, args.panel)),
            ]:
                run(
                    args.out / f"{name}-{n}-s{seed}",
                    data,
                    seed,
                    args.steps,
                    index=idx,
                    chars=chars,
                    train_eval=n,
                )
