"""Run an arithmetic profile with optional command-line overrides."""

import argparse
from pathlib import Path
import runpy
import sys

from experiments.arithmetic.common.dataset import read_json


def main():
    profiles = read_json(Path(__file__).with_name("profiles.json"), encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=profiles)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    module, *defaults = profiles[args.profile]
    sys.argv[1:] = [*defaults, *args.args]
    runpy.run_module(f"experiments.arithmetic.{module}", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
