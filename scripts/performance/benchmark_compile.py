"""Compare eager and supported model compilation modes with the same optimizer."""

from scripts.base.rtx3090_benchmark import main

if __name__ == "__main__":
    raise SystemExit(main(default_cases=("A", "C", "D", "E", "compile_no_graphs")))
