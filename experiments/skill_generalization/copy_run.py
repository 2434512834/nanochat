import argparse
from pathlib import Path

from copy_cases import build
from lab import run, vocab_for

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--panel", type=int, default=0, choices=(0, 1))
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--sizes", type=int, nargs="+", default=[384, 1536, 96, 6144])
    p.add_argument("--styles", nargs="+", default=["mixed", "index", "single"])
    a = p.parse_args()
    chars = vocab_for(build())
    for size in a.sizes:
        for style in a.styles:
            groups = build(size, "single" if style == "single" else "mixed", a.panel)
            dest = a.output / f"{style}-{size}-s{a.seed}"
            run(dest, groups, a.seed, a.steps, index=style == "index", chars=chars)
