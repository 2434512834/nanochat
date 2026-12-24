"""Sequential subprocess isolation and truthful per-arm status collection."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for arm in args.arms or cfg["arms"]:
        directory = args.output / arm
        directory.mkdir(exist_ok=True)
        result = directory / "result.json"
        if result.is_file() and json.loads(result.read_text())["status"] == "complete":
            continue
        command = [sys.executable, "-u", "-m", "experiments.bf16_feasibility.experiment", arm,
                   "--data", str(args.data), "--output", str(directory), "--config", str(args.config)]
        if (directory / "latest.pt").is_file():
            command.append("--resume")
        elif result.is_file():
            result.rename(directory / "prior_failure.json")
        with (directory / "stdout.log").open("a", encoding="utf-8") as stream:
            status = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)
        print(f"{arm} exit={status}", flush=True)
    subprocess.check_call([sys.executable, "-m", "experiments.bf16_feasibility.summarize",
                           "--config", str(args.config), "--output", str(args.output)])


if __name__ == "__main__":
    main()
