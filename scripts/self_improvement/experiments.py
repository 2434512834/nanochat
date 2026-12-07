"""Record regression decisions from existing evaluation reports or replay them."""

import argparse
import json

from nanochat.self_improvement.experiments import compare_reports, read_experiment, record_experiment
from nanochat.self_improvement.releases import update_stable
from tasks.eval_artifacts import ensure_distinct_paths, load_json_object, load_report_with_attestation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare")
    for name in ("baseline", "candidate", "gates", "plan"):
        compare.add_argument(f"--{name}", required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("experiment_id")
    promote = commands.add_parser("promote")
    promote.add_argument("experiment_id")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("release_id", type=int)
    for command in (promote, rollback):
        command.add_argument("--base-dir", required=True)
        command.add_argument("--expected-release", type=int, help="current stable release ID, omitted before first promotion")
        command.add_argument("--approve", action="store_true", required=True)
    args = parser.parse_args(argv)

    if args.command == "replay":
        result = read_experiment(args.database, args.experiment_id)
        print(json.dumps({"experiment_id": args.experiment_id, "recorded_result": result},
                         ensure_ascii=False, indent=2))
        return 0
    if args.command in {"promote", "rollback"}:
        result = update_stable(
            args.database, base_dir=args.base_dir, expected_release=args.expected_release,
            experiment_id=getattr(args, "experiment_id", None),
            rollback_to=getattr(args, "release_id", None),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    ensure_distinct_paths({name: getattr(args, name)
                           for name in ("database", "baseline", "candidate", "gates", "plan")})
    plan = load_json_object(args.plan)
    gates = load_json_object(args.gates)
    baseline, baseline_attestation = load_report_with_attestation(args.baseline)
    candidate, candidate_attestation = load_report_with_attestation(args.candidate)
    decision = compare_reports(baseline, candidate, gates)
    record = {"plan": plan, "gates": gates,
              "evaluations": [baseline_attestation, candidate_attestation], "decision": decision}
    experiment_id = record_experiment(args.database, record)
    print(json.dumps({"experiment_id": experiment_id, **decision}, ensure_ascii=False, indent=2))
    return 0 if decision["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
