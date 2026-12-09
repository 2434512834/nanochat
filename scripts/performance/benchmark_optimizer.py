"""Measure standard AdamW fusion and Muon compilation independently."""

from scripts.base.rtx3090_benchmark import main

if __name__ == "__main__":
    raise SystemExit(main(default_cases=("A", "F", "muon", "muon_compile")))
