"""Promote a checkpoint only after its frozen evaluation passes regression limits."""

import argparse
from math import isfinite

from nanochat.runtime.checkpoint_release import authenticate_release_checkpoint

from tasks.eval_artifacts import (
    atomic_write_json, create_report_attestation, ensure_distinct_paths, load_json_object,
    resolved_checkpoint_from_meta, validate_output_target, verify_report_attestation,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "thresholds", "decision", "active"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--base-dir", help="checkpoint root, defaults to the configured nanochat directory")
    args = parser.parse_args()
    active_path = validate_output_target(args.active, overwrite=True)
    lock_path = active_path.with_name(active_path.name + ".publish.lock")
    ensure_distinct_paths({key: getattr(args, key) for key in
                           ("baseline", "candidate", "thresholds", "decision", "active")}
                          | {"lock": lock_path})
    validate_output_target(args.decision)
    attestations = [create_report_attestation(path) for path in (args.baseline, args.candidate)]
    baseline = load_json_object(args.baseline)
    candidate = load_json_object(args.candidate)
    for key in ("eval_suite_fingerprint", "suite_config", "inference_config", "seed"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"frozen evaluation differs in {key}")
    thresholds = load_json_object(args.thresholds)
    if not thresholds:
        raise ValueError("at least one metric threshold is required")
    results = {}
    for metric, rule in thresholds.items():
        direction = rule["direction"]
        tolerance = rule["max_regression"]
        before, after = (report["metrics"][metric] for report in (baseline, candidate))
        if direction not in {"higher", "lower"} or not all(
            type(value) in (int, float) and isfinite(value) for value in (tolerance, before, after)
        ) or tolerance < 0:
            raise ValueError(f"invalid values or threshold for {metric}")
        gain = after - before if direction == "higher" else before - after
        results[metric] = {"before": before, "after": after, "max_regression": tolerance,
                           "passed": gain >= -tolerance}
    for path, attestation in zip((args.baseline, args.candidate), attestations, strict=True):
        verify_report_attestation(path, attestation)
    approved = all(result["passed"] for result in results.values())
    decision = {
        "schema": "nanochat.continual_gate.v1", "approved": approved,
        "baseline": resolved_checkpoint_from_meta(baseline),
        "candidate": resolved_checkpoint_from_meta(candidate),
        "report_attestations": attestations, "metrics": results,
    }
    if not approved:
        atomic_write_json(args.decision, decision, pretty=True)
        raise SystemExit(2)
    _, baseline_tokenizer = authenticate_release_checkpoint(decision["baseline"], args.base_dir)
    _, candidate_tokenizer = authenticate_release_checkpoint(decision["candidate"], args.base_dir)
    if candidate_tokenizer != baseline_tokenizer:
        raise ValueError("candidate and baseline tokenizer fingerprints differ")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("x", encoding="utf-8"):
        pass
    try:
        if active_path.exists() and load_json_object(active_path).get("candidate") != decision["baseline"]:
            decision.update(approved=False, rejection_reason="stale_baseline")
            atomic_write_json(args.decision, decision, pretty=True)
            raise SystemExit(2)
        atomic_write_json(args.decision, decision, pretty=True)
        atomic_write_json(active_path, decision, pretty=True, overwrite=True)
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    main()
