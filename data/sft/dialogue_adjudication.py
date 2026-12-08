"""Export blinded review cases and rebuild candidates from approved decisions."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from data.sft.dialogue_release import (
    PRIORITY, SCHEMA, _hex, _scan_batch, _verify_candidate_files, _write, verify_candidate,
)
from nanochat.fingerprints import (
    canonical_json_sha256, file_snapshot_identity, stable_file_snapshot, strict_json_loads,
)
from nanochat.report_artifacts import atomic_write_json, publish_new_directory


DECISION_SCHEMA = "nanochat.dialogue_adjudication.v1"


def _rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield strict_json_loads(line, source=f"{path}:{number}")


def _candidate(root):
    data, identity = stable_file_snapshot(root / "manifest.json")
    manifest = strict_json_loads(data)
    if (manifest.get("schema") != SCHEMA or manifest.get("report_only")
            or "adjudication" in manifest):
        raise ValueError("review requires an original, materialized release candidate")
    required = {"repair/manual_review.jsonl", "repair/partial_overlap_review.jsonl",
                "audit/records.jsonl.gz", "repair/quarantine.jsonl.gz"}
    required.update(f"cleaned/{split}.jsonl" for split in PRIORITY)
    if not required.issubset(manifest["artifacts"]):
        raise ValueError("candidate manifest is missing review artifacts")
    _verify_candidate_files(root, manifest)
    return manifest, identity["sha256"]


def _review_cases(root, manifest_sha):
    conflicts = defaultdict(list)
    for row in _rows(root / "repair/manual_review.jsonl"):
        conflicts[row["context"]].append(row)
    overlaps = list(_rows(root / "repair/partial_overlap_review.jsonl"))
    ids = {row["record_id"] for group in conflicts.values() for row in group}
    ids.update(row["record_id"] for row in overlaps)
    evidence = {row["record_id"]: row for row in _rows(root / "audit/records.jsonl.gz")
                if row["record_id"] in ids}
    if evidence.keys() != ids or any("candidate_line" not in row for row in evidence.values()):
        raise ValueError("review evidence references records outside the candidate")
    locations = {(row["split"], row["candidate_line"]): rid for rid, row in evidence.items()}
    payloads = {}
    for split in PRIORITY:
        for number, row in enumerate(_rows(root / f"cleaned/{split}.jsonl"), 1):
            if (rid := locations.get((split, number))) is not None:
                payloads[rid] = row

    def case(kind, key, members, content):
        private = {"issue_type": kind, "issue_key": key, "members": members,
                   "candidate_manifest_sha256": manifest_sha}
        return {"case_id": canonical_json_sha256(private), **private, "content": content}

    cases = {}
    for context, group in conflicts.items():
        members = []
        for row in group:
            rid = row["record_id"]
            members.append({"record": evidence[rid], "target": row["target"],
                            "turn": row["assistant_message_position"]})
        members.sort(key=lambda m: (m["target"], m["record"]["record_id"], m["turn"]))
        first = members[0]
        messages = payloads[first["record"]["record_id"]]["messages"]
        answers = {m["target"]: payloads[m["record"]["record_id"]]["messages"][m["turn"] - 1]
                   for m in members}
        item = case("valid_test_answer_conflict", context, members,
                    {"context": messages[:first["turn"] - 1],
                     "answers": [{"option_id": option, "message": answers[option]} for option in sorted(answers)]})
        cases[item["case_id"]] = item
    for row in overlaps:
        rid = row["record_id"]
        content = {"dialogue": payloads[rid], "supervision_targets": row["supervision_targets"],
                   "shared_targets": [m[:2] for m in row["matches"]]}
        item = case("partial_overlap", rid, [{"record": evidence[rid]}], content)
        cases[item["case_id"]] = item
    return cases


def export_review(candidate, output):
    manifest, digest = _candidate(candidate)
    cases = _review_cases(candidate, digest)
    if _candidate(candidate)[1] != digest:
        raise ValueError("candidate changed during review export")
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".dialogue-review-") as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir()
        with (stage / "review.jsonl").open("w", encoding="utf-8") as review, (
            stage / "private_index.jsonl"
        ).open("w", encoding="utf-8") as index:
            for key, item in sorted(cases.items()):
                _write(review, {"case_id": key, "issue_type": item["issue_type"],
                                "candidate_manifest_sha256": digest, **item["content"]})
                _write(index, {k: v for k, v in item.items() if k != "content"})
        summary = {"candidate_manifest_sha256": digest, "cases": len(cases),
                   "source_manifest_sha256": canonical_json_sha256(manifest["raw_inventory"])}
        atomic_write_json(stage / "summary.json", summary, pretty=True)
        publish_new_directory(stage, output)
    return summary


def _decisions(path, cases, manifest_sha):
    decisions = {}
    base_fields = {"schema", "case_id", "candidate_manifest_sha256", "decision",
                   "reviewer", "reason", "review_status"}
    for row in _rows(path):
        if not isinstance(row, dict):
            raise ValueError("review decisions must be JSON objects")
        key = row.get("case_id")
        if (not isinstance(key, str) or key not in cases or key in decisions
                or row.get("schema") != DECISION_SCHEMA
                or row.get("candidate_manifest_sha256") != manifest_sha
                or row.get("review_status") != "approved"
                or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("reviewer", "reason"))):
            raise ValueError("unknown, duplicate, stale or unapproved review decision")
        kind, decision = cases[key]["issue_type"], row.get("decision")
        if decision == "allow_multiple_answers":
            raise ValueError("multiple references require a multi-reference evaluator")
        extras = {"option_id"} if decision in ("keep_test_only", "keep_valid_only") else (
            {"derived_record", "recovery_evidence"} if decision == "derive_valid" else set()
        )
        allowed = ("keep_test_only", "keep_valid_only", "exclude_group") if kind == "valid_test_answer_conflict" else (
            "quarantine", "derive_valid"
        )
        if decision not in allowed or set(row) != base_fields | extras:
            raise ValueError(f"{key}: unsupported decision or unexpected fields")
        decisions[key] = row
    if decisions.keys() != cases.keys():
        raise ValueError(f"unapproved review cases: {len(cases.keys() - decisions.keys())}")
    return decisions


def _approved_changes(cases, decisions):
    keep, remove, derived = set(), {}, []
    for key, item in sorted(cases.items()):
        approved = decisions[key]
        decision = approved["decision"]
        members = item["members"]
        chosen = None
        if decision in ("keep_test_only", "keep_valid_only"):
            owner = "test" if decision == "keep_test_only" else "val"
            eligible = [m["record"]["record_id"] for m in members
                        if m["record"]["split"] == owner and m["target"] == approved["option_id"]]
            if not eligible:
                raise ValueError(f"{key}: approved answer is absent from its selected split")
            chosen = min(eligible)
            keep.add(chosen)
        if decision == "derive_valid":
            evidence = approved["recovery_evidence"]
            if members[0]["record"]["split"] != "val" or not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"{key}: derivation needs a validation source and recovery evidence")
            _, status, _, _, _, _, payload, targets = _scan_batch([("derived", approved["derived_record"], False)])[0]
            original = item["content"]
            shared = {tuple(pair) for pair in original["shared_targets"]}
            unique = {answer for context, answer in original["supervision_targets"] if (context, answer) not in shared}
            if (status != "eligible" or len(targets) != 1 or _hex(targets[0][1]) not in unique
                    or (_hex(targets[0][0]), _hex(targets[0][1])) in shared):
                raise ValueError(f"{key}: derived sample must preserve one eligible, unique assistant answer")
            derived.append((key, payload))
        for member in members:
            row = member["record"]
            if row["record_id"] != chosen:
                remove.setdefault(row["record_id"], {"record": row, "case_ids": []})["case_ids"].append(key)
    if keep.intersection(remove):
        raise ValueError("decisions both retain and remove a record; review related groups together")
    return remove, derived


def apply_review(candidate, approvals, output, *, workers=1):
    manifest, digest = _candidate(candidate)
    cases = _review_cases(candidate, digest)
    if not cases:
        raise ValueError("candidate has no review cases")
    approval_sha = file_snapshot_identity(approvals)["sha256"]
    decisions = _decisions(approvals, cases, digest)
    remove, derived = _approved_changes(cases, decisions)
    for row in _rows(candidate / "repair/quarantine.jsonl.gz"):
        if row.get("retained_record_id") in remove:
            raise ValueError("approval removes an existing deduplication representative; rebuild from raw decisions")
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".dialogue-adjudication-") as tmp:
        stage = Path(tmp) / "candidate"
        (stage / "cleaned").mkdir(parents=True)
        (stage / "repair").mkdir()
        by_line = {(x["record"]["split"], x["record"]["candidate_line"]): x for x in remove.values()}
        applied = set()
        counts = {}
        with (stage / "repair/changes.jsonl").open("w", encoding="utf-8") as changes:
            for split in PRIORITY:
                retained = 0
                with (stage / f"cleaned/{split}.jsonl").open("w", encoding="utf-8") as handle:
                    for number, row in enumerate(_rows(candidate / f"cleaned/{split}.jsonl"), 1):
                        if (change := by_line.get((split, number))) is not None:
                            applied.add(change["record"]["record_id"])
                            _write(changes, {**change, "action": "quarantine", "payload": row})
                        else:
                            _write(handle, row)
                            retained += 1
                    if split == "val":
                        for key, payload in derived:
                            retained += 1
                            handle.write(payload + "\n")
                            _write(changes, {"action": "derive_valid", "case_id": key, "candidate_line": retained})
                counts[split] = {"retained": retained}
        if applied != remove.keys():
            raise ValueError("approved record locations do not match the candidate")
        with (stage / "repair/adjudication.jsonl").open("w", encoding="utf-8") as handle:
            for key in sorted(decisions):
                _write(handle, decisions[key])
        if (_candidate(candidate)[1] != digest or file_snapshot_identity(approvals)["sha256"] != approval_sha
                or any(file_snapshot_identity(row["path"])["sha256"] != row["sha256"]
                       for row in manifest["raw_inventory"])):
            raise ValueError("candidate, original source or approvals changed during adjudication")
        gates = dict(manifest["gates"], data_cleaning_gate="BLOCKED", cross_split_leakage_gate="BLOCKED",
                     supervision_conflict_gate="BLOCKED", overall_release_gate="BLOCKED")
        result = {"schema": SCHEMA, "raw_inventory": manifest["raw_inventory"], "cleaned_counts": counts,
                  "gates": gates, "adjudication": {"parent_manifest_sha256": digest,
                  "approval_sha256": approval_sha, "quarantined": len(remove), "derived": len(derived)}}
        manifest_path = stage / "manifest.json"
        result["artifacts"] = {p.relative_to(stage).as_posix(): file_snapshot_identity(p)["sha256"]
                               for p in sorted(stage.rglob("*")) if p.is_file()}
        atomic_write_json(manifest_path, result, pretty=True)
        verified = verify_candidate(stage, full=True, loader_sample=128, workers=workers)
        audit = verified["independent_audit"]
        gates["data_cleaning_gate"] = "PASS" if all(
            row["scanned"] and row["scanned"] == row.get("status_eligible", 0)
            for row in verified["independent_counts"].values()
        ) else "BLOCKED"
        gates["cross_split_leakage_gate"] = "BLOCKED" if audit["cross_supervision_contexts"] else "PASS"
        gates["supervision_conflict_gate"] = "BLOCKED" if audit["supervision_conflicts"] else "PASS"
        verified["gates"] = gates
        atomic_write_json(stage / "verification.json", verified, pretty=True)
        result["artifacts"]["verification.json"] = file_snapshot_identity(stage / "verification.json")["sha256"]
        atomic_write_json(manifest_path, result, pretty=True, overwrite=True)
        publish_new_directory(stage, output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "apply"))
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--approvals", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=1)
    args = parser.parse_args(argv)
    if (args.mode == "apply") != (args.approvals is not None):
        parser.error("--approvals is required only for apply")
    try:
        result = (export_review(args.candidate_dir, args.output_dir) if args.mode == "export" else
                  apply_review(args.candidate_dir, args.approvals, args.output_dir, workers=args.workers))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
