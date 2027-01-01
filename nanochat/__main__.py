"""Entry points for training, inference, data processing and evaluation."""

import argparse
import os
import sys


COMMANDS = {
    "train": ("scripts.run_training", "launch a training stage on CPU or CUDA"),
    "infer": ("scripts.chat_cli", "generate text from a checkpoint"),
    "serve": ("scripts.chat_serve", "run the local web UI and text generation API"),
    "eval-base": ("eval.base_eval", "evaluate a pretrained checkpoint"),
    "eval-chat": ("eval.chat_eval", "evaluate a chat checkpoint"),
    "data": ("data.cli", "inspect, validate and convert a corpus"),
    "quantize": ("scripts.quantize", "calibrate, export and evaluate quantized models"),
    "benchmark": ("eval.infer_bench", "benchmark checkpoint inference"),
    "validate": ("scripts.validation", "run validation and numerical probes"),
    "smoke": ("scripts.verify_text_training", "verify training, resume and inference on synthetic data"),
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m nanochat", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        commands.add_parser(name, help=help_text, add_help=False)
    args = parser.parse_args(argv[:1])
    module, _ = COMMANDS[args.command]
    os.execv(sys.executable, [sys.executable, "-m", module, *argv[1:]])


if __name__ == "__main__":
    main()
