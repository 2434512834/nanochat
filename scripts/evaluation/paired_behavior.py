"""Generate a paired comparison for two reports of the same behavior suite."""

import argparse
from pathlib import Path

from nanochat.report_artifacts import atomic_write_json, ensure_distinct_paths
from tasks.eval_artifacts import load_report_with_attestation, parse_jsonl_bytes, stable_file_snapshot
from tasks.sft.paired_behavior import compare_paired_behavior


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "suite", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, help="also authenticate the actual checkpoint weights")
    args = parser.parse_args(argv)
    try:
        ensure_distinct_paths({key: getattr(args, key) for key in ("baseline", "candidate", "suite", "output")})
        baseline, base_attestation = load_report_with_attestation(args.baseline)
        candidate, candidate_attestation = load_report_with_attestation(args.candidate)
        data, identity = stable_file_snapshot(args.suite)
        kinds = {}
        for line, case in parse_jsonl_bytes(data, source=args.suite):
            case_id = case.get("id") if isinstance(case, dict) else None
            if not isinstance(case_id, str) or not case_id.strip() or case_id in kinds:
                raise ValueError(f"{args.suite}:{line}: invalid or duplicate case ID")
            kind = case.get("kind")
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError(f"{args.suite}:{line}: invalid case kind")
            kinds[case_id] = kind
        report = compare_paired_behavior(
            baseline, candidate, suite_sha256=identity["sha256"], suite_case_kinds=kinds
        )
        if args.base_dir is not None:
            from nanochat.runtime.checkpoint_release import authenticate_release_checkpoint

            for key in ("baseline_checkpoint", "candidate_checkpoint"):
                _, actual = authenticate_release_checkpoint(report[key], args.base_dir)
                if actual != report["tokenizer_fingerprint"]:
                    raise ValueError(f"{key}: tokenizer does not match the behavior evaluation")
        report["checkpoint_weights_verified"] = args.base_dir is not None
        report["baseline_report"] = base_attestation
        report["candidate_report"] = candidate_attestation
        atomic_write_json(args.output, report, pretty=True)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
