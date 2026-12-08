"""Plan controlled BASE scaling experiments and collect their evidence."""

import argparse
import json
from pathlib import Path

from nanochat.fingerprints import stable_file_snapshot, strict_json_loads
from nanochat.report_artifacts import (
    atomic_write_json,
    atomic_write_text,
    ensure_distinct_paths,
    records_to_jsonl,
)


def _read_json(path):
    data, _ = stable_file_snapshot(path)
    return strict_json_loads(data, source=path)


def _read_jsonl(path):
    data, identity = stable_file_snapshot(path)
    rows = [
        strict_json_loads(line, source=f"{path}:{number}")
        for number, line in enumerate(data.decode("utf-8").split("\n"), start=1)
        if line.strip()
    ]
    return rows, identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Validate inputs and write a plan")
    build.add_argument("--config", type=Path, required=True)
    validate = commands.add_parser("validate", help="Verify a saved experiment plan")
    launcher = commands.add_parser("launcher", help="Render a dry-run-first Bash launcher")
    profile = commands.add_parser("collect-profile", help="Convert one BASE profile to a JSONL result")
    profile.add_argument("--run-id", required=True)
    profile.add_argument("--profile", type=Path, required=True)
    aggregate = commands.add_parser("aggregate", help="Validate results and fit per-budget curves")
    aggregate.add_argument("--results", type=Path, required=True)
    for command in (validate, launcher, profile, aggregate):
        command.add_argument("--plan", type=Path, required=True)
    for command in (build, launcher, profile, aggregate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    paths = {
        name: value for name, value in vars(args).items() if isinstance(value, Path)
    }
    try:
        ensure_distinct_paths(paths)
        from nanochat.runtime import scaling_plan

        if args.command == "build":
            plan = scaling_plan.build_scaling_plan(_read_json(args.config))
            atomic_write_json(args.output, plan, pretty=True)
        elif args.command == "validate":
            plan = scaling_plan.validate_scaling_plan(_read_json(args.plan))
            print(json.dumps({"plan_fingerprint": plan["plan_fingerprint"], "runs": len(plan["runs"])}))
        elif args.command == "launcher":
            script = scaling_plan.shell_script_for_plan(_read_json(args.plan))
            atomic_write_text(args.output, script)
        elif args.command == "collect-profile":
            plan = _read_json(args.plan)
            rows, identity = _read_jsonl(args.profile)
            result = scaling_plan.scaling_result_from_profile(
                plan, run_id=args.run_id, rows=rows, profile_identity=identity
            )
            atomic_write_text(args.output, records_to_jsonl([result]))
        else:
            plan = _read_json(args.plan)
            rows, identity = _read_jsonl(args.results)
            report = scaling_plan.aggregate_scaling_results(
                plan, rows, result_source_identity=identity
            )
            atomic_write_json(args.output, report, pretty=True)
            if not report["result_gate"]["curve_claim_allowed"]:
                return 1
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
