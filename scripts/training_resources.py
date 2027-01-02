"""Offline resource projection, live budget readout and checkpoint capacity forecast."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from nanochat.config_catalog import read_yaml_profile
from nanochat.gpu_profiles import detect
from nanochat.training_ops.resources import oom_advice, read_budget, resource_preflight
from nanochat.training_routes.admission import parse_training_row


def _read_profile(path):
    filename, separator, _ = str(path).partition("#")
    options = (read_yaml_profile(path, "resources") if separator
               else parse_training_row(Path(filename).read_bytes()))
    if "base" not in options:
        return options
    base = options.pop("base")
    if not isinstance(base, str) or Path(base).name != base:
        raise ValueError("base must be a profile name")
    if separator:
        shared = read_yaml_profile(f"{filename}#{base}", "resources")
    else:
        if not base.endswith(".json"):
            raise ValueError("base must name a JSON profile beside this file")
        shared = parse_training_row(Path(filename).with_name(base).read_bytes())
    if "base" in shared:
        raise ValueError("resource profiles support one level of overrides")
    for key, value in options.items():
        if key in shared and isinstance(shared[key], dict) and isinstance(value, dict):
            shared[key] = shared[key] | value
        else:
            shared[key] = value
    return shared


def preflight(path, checkpoint_dir):
    options = _read_profile(path)
    profile = options.pop("gpu_profile", "auto")
    schedule = options.pop("schedule", None)
    result = resource_preflight(checkpoint_dir=checkpoint_dir, **options)
    issues = result["blockers"]
    if profile != "auto":
        if options.get("device") == "cpu":
            issues.append("cannot select a GPU profile for a CPU preflight")
        for gpu in result["hardware"].get("gpus", []):
            try:
                detect.resolve(profile, gpu["name"], gpu["capability"])
            except ValueError as exc:
                issues.append(str(exc))
            nominal = options.get("resource_limit", {}).get("vram_bytes", 0)
            if gpu["total_bytes"] < nominal * 0.9:
                issues.append("detected GPU is smaller than the example hardware class")
    if schedule is not None:
        if (not isinstance(schedule, dict) or set(schedule) !=
                {"seed", "save_every", "eval_every", "accumulation_steps"}):
            raise ValueError("invalid schedule schema")
        for key, value in schedule.items():
            if type(value) is not int or value < int(key != "seed"):
                raise ValueError(f"invalid schedule {key}")
        steps = options["training_budget"]["planned_steps"]
        # Explicitly budget initialization and terminal publication, no automatic deletion.
        minimum = 1 + math.ceil(steps / schedule["save_every"])
        if options["checkpoint"]["future_versions"] < minimum:
            issues.append(f"checkpoint plan requires at least {minimum} new versions")
        if result["budget"].get("accumulation_steps") != schedule["accumulation_steps"]:
            issues.append("scheduled accumulation disagrees with global_batch_tokens")
        result["schedule"] = schedule | {"minimum_versions": minimum}
    if issues:
        result["status"] = "BLOCKED"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    plan = commands.add_parser("preflight")
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--checkpoint-dir", required=True, type=Path)
    budget = commands.add_parser("budget")
    budget.add_argument("--ledger", required=True, type=Path)
    oom = commands.add_parser("oom")
    oom.add_argument("--micro-batch", required=True, type=int)
    oom.add_argument("--sequence-len", required=True, type=int)
    oom.add_argument("--global-batch-tokens", required=True, type=int)
    oom.add_argument("--world-size", default=1, type=int)
    args = parser.parse_args(argv)
    try:
        if args.mode == "preflight":
            result = preflight(args.config, args.checkpoint_dir)
        elif args.mode == "oom":
            result = oom_advice(args.micro_batch, args.sequence_len, args.global_batch_tokens, args.world_size)
        else:
            result = read_budget(args.ledger)
    except (KeyError, OSError, ValueError, TypeError, OverflowError) as exc:
        result = {"status": "BLOCKED", "blockers": [str(exc)]}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 2 if result.get("status") == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
