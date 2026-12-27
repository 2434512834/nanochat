"""Sequential subprocess isolation and truthful per-arm status collection."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .evidence import data_identity, digest, read, validate_result
from .experiment import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    data = data_identity(args.data)
    arms = args.arms or list(cfg["arms"])
    if len(set(arms)) != len(arms) or set(arms) - cfg["arms"].keys():
        parser.error("expected a unique subset of configured arms")
    args.output.mkdir(parents=True, exist_ok=True)
    results_valid = True
    for arm in arms:
        directory = args.output / arm
        directory.mkdir(exist_ok=True)
        result = directory / "result.json"
        if result.is_file() and read(result)["status"] == "complete":
            try:
                validate_result(read(result), cfg, data, arm)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{arm} completed evidence differs; select a fresh output directory") from error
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
        results_valid &= status == 0
    if results_valid and set(arms) == set(cfg["arms"]):
        counts = args.output / "tests_execution.json"
        counts.unlink(missing_ok=True)
        log = args.output / "tests.log"
        tests = [sys.executable, "-m", "experiments.bf16_feasibility.tests", "--receipt", str(counts)]
        with log.open("w", encoding="utf-8") as stream:
            exit_code = subprocess.call(tests, stdout=stream, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, NANOCHAT_BF16_TEST_CONFIG=str(args.config.resolve())))
        write_json(args.output / "tests_verification.json",
                   {"config": cfg, "data": data, "suite": "bf16-precision-v2", "exit_code": exit_code,
                    "counters": read(counts) if counts.is_file() else None, "log_sha256": digest(log)})
        results_valid &= exit_code == 0
        replay = [sys.executable, "-m", "experiments.bf16_feasibility.verify_resume",
                  "--config", str(args.config), "--data", str(args.data), "--output", str(args.output)]
        results_valid &= subprocess.call(replay) == 0
    subprocess.check_call([sys.executable, "-m", "experiments.bf16_feasibility.summarize",
                           "--config", str(args.config), "--data", str(args.data), "--output", str(args.output)])
    if not results_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
