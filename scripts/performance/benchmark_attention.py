"""Compare attention backends and projection layouts in NanoChat training."""

from scripts.base.rtx3090_benchmark import main

if __name__ == "__main__":
    raise SystemExit(main(default_cases=("A", "B", "J", "gqa16", "gqa8", "gqa4", "gqa2")))
