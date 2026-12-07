"""Validate, sample, and review BASE dialogues without network access."""

import argparse
from pathlib import Path

from data.base.semantic_audit_config import load_config
from data.base.semantic_audit_inputs import verified_index
from data.base.semantic_audit_results import evaluate, validate_reviews
from data.base.semantic_audit_workbook import export_summary, export_workbook, import_workbook
from data.base.semantic_dialogue_audit import SAMPLE_SCHEMA, build_sample
from nanochat.fingerprints import canonical_json_sha256, canonical_report_fingerprint, validate_report_fingerprint
from tasks.eval_artifacts import atomic_write_json, load_json_object, parse_jsonl_bytes, stable_file_snapshot


def publish(path, payload, *, idempotent=False):
    payload["report_fingerprint"] = canonical_report_fingerprint(payload)
    if idempotent and path.exists() and load_json_object(path) == payload:
        return
    atomic_write_json(path, payload, pretty=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "sample", "export-excel", "import-human",
                                            "import-ai", "review-ai", "adjudicate", "analyze", "inspect"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--reviewer")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--allow-send-dialogues", action="store_true")
    parser.add_argument("--summary-excel", action="store_true")
    args = parser.parse_args(argv)
    config, config_hash = load_config(args.config)
    out = Path(config["output_dir"])
    profile = Path(config["profile_dir"])
    if out == profile or out.is_relative_to(profile):
        raise ValueError("audit output must be separate from the profile")
    sample_path = out / "semantic_sample.json"
    dimensions = config["review"]["dimensions"]
    common = {"config_fingerprint": config_hash}
    if args.command in {"validate", "sample"}:
        with verified_index(profile) as (db, manifest, files):
            snapshot = manifest["signature"]
            publish(out / "config_snapshot.json", {"schema": "nanochat.semantic_config.v1", **common,
                                                    "config": config}, idempotent=True)
            publish(out / "index_validation.json", {"schema": "nanochat.semantic_index.v1", **common,
                                                     "profile_snapshot": snapshot, "files": files}, idempotent=True)
            if args.command == "sample":
                settings = config["sampling"]
                bundle = build_sample(db, manifest["inputs"], snapshot, settings["per_stratum"],
                                      settings["seed"], manifest["status"], manifest["settings"]["source_format"],
                                      max_samples=settings["max_samples"], strata_fields=settings["strata_fields"])
                if not bundle["samples"]:
                    raise ValueError("profile contains no eligible semantic audit samples")
                bundle.update(common)
                publish(sample_path, bundle, idempotent=True)
        return

    bundle = load_json_object(sample_path)
    sample_hash = validate_report_fingerprint(bundle)
    if bundle.get("schema") != SAMPLE_SCHEMA or bundle.get("config_fingerprint") != config_hash:
        raise ValueError("sample configuration identity mismatch")
    common["sample_fingerprint"] = sample_hash
    if args.command == "inspect":
        print(f"{sample_hash}: {len(bundle['samples'])} samples, {len(bundle['strata'])} strata")
        return
    roster = config["reviewers"]
    command_group = {"export-excel": "human", "import-human": "human", "import-ai": "ai",
                     "review-ai": "ai", "adjudicate": "adjudicator"}
    if args.command in command_group:
        group = command_group[args.command]
        if args.reviewer not in roster[group]:
            parser.error(f"--reviewer must be a configured {group} reviewer")
        if args.command == "export-excel":
            export_workbook(out / "human_reviews" / f"{args.reviewer}.xlsx", bundle, sample_hash,
                            args.reviewer, dimensions)
            return
        if args.command == "review-ai":
            from data.base.semantic_audit_ai import run_reviews

            rows, identity = run_reviews(bundle, config, args.reviewer, out / "ai_cache" / args.reviewer,
                                         allow_send=args.allow_send_dialogues)
        else:
            if args.input is None:
                parser.error("--input is required for review submission")
            data, identity = stable_file_snapshot(args.input)
            if args.command == "import-human":
                rows = import_workbook(data, bundle, sample_hash, args.reviewer, dimensions)
            else:
                rows = [row for _, row in parse_jsonl_bytes(data, source=args.input)]
        validate_reviews(rows, bundle, args.reviewer, dimensions,
                         require_all=config["review"]["require_all_dimensions"] and group != "adjudicator",
                         adjudication=group == "adjudicator")
        publish(out / "submissions" / f"{args.reviewer}.json", {
            "schema": "nanochat.semantic_submission.v1", **common,
            "reviewer_id": args.reviewer, "group": group, "input": identity, "rows": rows,
        }, idempotent=args.command == "review-ai")
        return
    submissions = {}
    fingerprints = {}
    for group, names in roster.items():
        for reviewer in names:
            path = out / "submissions" / f"{reviewer}.json"
            if not path.exists():
                continue
            payload = load_json_object(path)
            fingerprints[reviewer] = validate_report_fingerprint(payload)
            if (payload.get("schema") != "nanochat.semantic_submission.v1"
                    or payload.get("group") != group or payload.get("reviewer_id") != reviewer
                    or any(payload.get(key) != value for key, value in common.items())):
                raise ValueError(f"submission identity mismatch for {reviewer}")
            submissions[reviewer] = validate_reviews(payload["rows"], bundle, reviewer, dimensions,
                                                     adjudication=group == "adjudicator")
    report = evaluate(bundle, config, submissions)
    revision = canonical_json_sha256(fingerprints).removeprefix("sha256:")
    destination = out / "reports" / revision / "semantic_quality_report.json"
    publish(destination, {"schema": "nanochat.semantic_quality.v1", **common, "submissions": fingerprints,
                          **report}, idempotent=True)
    if args.summary_excel and not destination.with_suffix(".xlsx").exists():
        export_summary(destination.with_suffix(".xlsx"), report, sample_hash)
    print(destination)
    if report["status"] != "accepted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
