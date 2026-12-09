"""Measure prefetch depth and the dedicated CUDA copy stream independently."""

from scripts.base.rtx3090_benchmark import main

if __name__ == "__main__":
    raise SystemExit(main(default_cases=(
        "A", "prefetch_off", "prefetch_1", "prefetch_4", "prefetch_8",
        "copy_stream", "copy_stream_consumer",
    )))
