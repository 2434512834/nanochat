"""Audit mixed single- and multi-turn SFT sources before publishing a new corpus."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from opencc import OpenCC

from data.dialogue_formats import adapt_record
from data.sft.prepare_dialogue_sft import (
    LANGUAGE_POLICIES,
    dialogue_language_rejection,
    iter_raw,
)
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.data_quality.text_cleaning import semantic_text_key
from nanochat.fingerprints import canonical_json_sha256, sha256_file, strict_json_loads
from nanochat.post_training.sft_contexts import supervised_contexts
from nanochat.post_training.sft_records import MESSAGE_LIST_KEYS, normalize_record
from nanochat.report_artifacts import atomic_write_json, publish_new_directory
from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir


@dataclass(frozen=True)
class Source:
    namespace: str
    split: str
    path: Path


def _write_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _adapt(raw):
    if isinstance(raw, dict) and isinstance(raw.get("dialog"), list):
        row = adapt_record(raw["dialog"], "lccc")
        if "sft_options" in raw:
            row["sft_options"] = raw["sft_options"]
        return row
    if isinstance(raw, list):
        return adapt_record(raw, "lccc")
    return raw


def _row_identity(row):
    # "source" is diagnostic only. An omitted truncation policy means truncate.
    return canonical_json_sha256(
        [row["messages"], row.get("sft_options", {}).get("truncation", "truncate")]
    )


def _inspect(db, sources, evidence, tokenizer, context, language_policy, counts):
    simplified = OpenCC("t2s.json")
    for item in sources:
        for location, raw, reason in iter_raw(Path(item["path"])):
            counts["input"] += 1
            evidence_row = {
                "source": item["namespace"], "split": item["split"], "location": location,
                "input_sha256": item["sha256"],
            }
            if counts["input"] % 1024 == 0:
                db.commit()
            rid = db.execute(
                "INSERT INTO records(split, namespace, location) VALUES (?, ?, ?)",
                (item["split"], item["namespace"], location),
            ).lastrowid
            if reason is None:
                try:
                    evidence_row["raw_record_sha256"] = canonical_json_sha256(raw)
                    adapted = _adapt(raw)
                except (TypeError, ValueError, RecursionError):
                    counts["invalid_conversation"] += 1
                    _write_line(evidence, {**evidence_row, "status": "invalid_conversation"})
                    continue
                raw_messages = next(
                    (adapted[key] for key in MESSAGE_LIST_KEYS if key in adapted),
                    adapted,
                ) if isinstance(adapted, dict) else adapted
                # Malformed parsed payloads still receive evidence.
                raw_digest = canonical_json_sha256(raw_messages)
                evidence_row["raw_messages_sha256"] = raw_digest
                keys = [("raw_dialogue", raw_digest, "")]
                if isinstance(raw, dict):
                    upstream = raw.get("dialogue_id", raw.get("conversation_id"))
                    if isinstance(upstream, (str, int)) and not isinstance(upstream, bool):
                        evidence_row["upstream_dialogue_id"] = str(upstream)
                        counts["with_upstream_dialogue_id"] += 1
                        keys.append(("upstream_dialogue", canonical_json_sha256(
                            [item["namespace"], str(upstream)]
                        ), ""))
                try:
                    row = normalize_record(adapted, source=location, trim_unanswered_user=False)
                except (TypeError, ValueError, RecursionError):
                    reason = "invalid_conversation"
                else:
                    messages = row["messages"]
                    users = [m["content"] for m in messages if m["role"] == "user"]
                    kind = "single_turn" if len(users) == 1 else "multi_turn"
                    keys.append(("normalized_dialogue", canonical_json_sha256(messages), ""))
                    if kind == "multi_turn":
                        keys.append(("multi_turn_first_prompt",
                                     canonical_json_sha256(semantic_text_key(users[0])), ""))
                    keys.extend(("supervision", prefix, answer)
                                for prefix, answer in supervised_contexts(messages))
                    preceding_user = ""
                    for message in messages:
                        if message["role"] == "user":
                            preceding_user = semantic_text_key(message["content"])
                        if message["role"] == "assistant":
                            keys.append(("question_answer", canonical_json_sha256(
                                [preceding_user, semantic_text_key(message["content"])]
                            ), ""))
                    findings = (
                        finding for msg in messages for field in ("content", "reasoning_content")
                        for finding in scan_text_safety(msg.get(field, ""))
                    )
                    if any(f.category in BLOCKING_CATEGORIES or f.severity in BLOCKING_SEVERITIES
                           for f in findings):
                        reason = "content_safety"
                    else:
                        reason = dialogue_language_rejection(
                            messages, simplified, language_policy=language_policy,
                        )
                    effective = 0
                    if reason is None and tokenizer is not None:
                        try:
                            ids, mask = tokenizer.render_conversation(row, max_tokens=context + 1)
                            effective = sum(bool(x) for x in mask[1:]) if len(ids) > 1 else 0
                        except ValueError:
                            reason = "unrenderable"
                        if reason is None and not effective:
                            reason = "empty_supervision"
                    if reason is None:
                        db.execute(
                            "UPDATE records SET kind=?, identity=?, payload=?, tokens=? WHERE id=?",
                            (kind, _row_identity(row), json.dumps(row, ensure_ascii=False), effective, rid),
                        )
                    evidence_row.update(kind=kind, effective_tokens=effective if tokenizer else None)
                db.executemany("INSERT INTO keys VALUES (?, ?, ?, ?)",
                               ((kind, key, answer, rid) for kind, key, answer in keys))
            counts[reason or "eligible"] += 1
            _write_line(evidence, {**evidence_row, "status": reason or "eligible"})
    db.commit()


def _diagnose(db, handle):
    counts = Counter()
    breakdown = {}
    groups = db.execute("""
        SELECT k.kind, k.key,
            k.kind != 'question_answer' AND MIN(r.split) != MAX(r.split),
            k.kind = 'supervision' AND COUNT(DISTINCT k.answer) > 1
        FROM keys k JOIN records r ON r.id=k.record_id
        GROUP BY k.kind, k.key HAVING COUNT(DISTINCT k.record_id)>1
        ORDER BY k.kind, k.key
    """)
    for kind, key, cross_split, conflict in groups:
        findings = []
        if cross_split:
            findings.append("cross_split")
        if conflict:
            findings.append("conflicting_supervision")
        if not findings:
            findings.append("candidate")
        for finding in findings:
            counts[finding] += 1
            breakdown.setdefault(finding, Counter())[kind] += 1
        for split, namespace, location in db.execute("""
            SELECT DISTINCT r.split,r.namespace,r.location FROM keys k JOIN records r ON r.id=k.record_id
            WHERE k.kind=? AND k.key=? ORDER BY r.split,r.namespace,r.location
        """, (kind, key)):
            for finding in findings:
                _write_line(handle, dict(finding=finding, kind=kind, fingerprint=key,
                                         split=split, source=namespace, location=location))
    return counts, {finding: dict(kinds) for finding, kinds in breakdown.items()}


def _preview_cross_split_repairs(db, handle, *, count_tokens):
    """Preview removal of eligible, training-equivalent whole dialogues."""
    counts = {split: dict(eligible_rows=rows, eligible_effective_tokens=tokens if count_tokens else None,
                          proposed_removals=0, proposed_removed_effective_tokens=0 if count_tokens else None)
              for split, rows, tokens in db.execute("""
                  SELECT split,COUNT(*),SUM(tokens) FROM records
                  WHERE identity IS NOT NULL GROUP BY split
              """)}
    for stats in counts.values():
        stats["remaining_eligible_rows"] = stats["eligible_rows"]
        stats["remaining_eligible_effective_tokens"] = stats["eligible_effective_tokens"]
    for identity, split, source, location, tokens, kept_split, kept_source, kept_location in db.execute("""
        WITH shared AS (
            SELECT identity FROM records WHERE identity IS NOT NULL
            GROUP BY identity HAVING MIN(split) != MAX(split)
        ), ranked AS (
            SELECT identity, split, namespace, location, tokens,
                FIRST_VALUE(split) OVER priority AS kept_split,
                FIRST_VALUE(namespace) OVER priority AS kept_source,
                FIRST_VALUE(location) OVER priority AS kept_location
            FROM records JOIN shared USING(identity)
            WINDOW priority AS (PARTITION BY identity
                ORDER BY CASE split WHEN 'test' THEN 0 WHEN 'val' THEN 1 ELSE 2 END, namespace, location)
        )
        SELECT * FROM ranked WHERE split != kept_split ORDER BY split, namespace, location
    """):
        stats = counts[split]
        stats["proposed_removals"] += 1
        stats["remaining_eligible_rows"] -= 1
        if count_tokens:
            stats["proposed_removed_effective_tokens"] += tokens
            stats["remaining_eligible_effective_tokens"] -= tokens
        _write_line(handle, dict(reason="equivalent_dialogue", fingerprint=identity, split=split,
                                 source=source, location=location, effective_tokens=tokens if count_tokens else None,
                                 retained_split=kept_split, retained_source=kept_source, retained_location=kept_location))
    return counts


def _select(db, removals, stage=None):
    counts = Counter()
    handles = {}
    with ExitStack() as files:
        for split, kind, identity, payload, tokens, source, location, order in db.execute("""
            SELECT split,kind,identity,payload,tokens,namespace,location,
                   ROW_NUMBER() OVER (PARTITION BY split,kind,identity ORDER BY namespace,location)
            FROM records WHERE payload IS NOT NULL AND split IN ('train','val')
            ORDER BY split,kind,identity,namespace,location
        """):
            if order == 1:
                retained = (source, location)
                counts[(split, kind)] += 1
                counts[(split, "effective_tokens")] += tokens
                if stage is not None:
                    name = (kind, split)
                    if name not in handles:
                        (stage / kind).mkdir(exist_ok=True)
                        handles[name] = files.enter_context((stage / kind / f"{split}.jsonl").open("w", encoding="utf-8"))
                    handles[name].write(payload + "\n")
            elif removals is not None:
                _write_line(removals, dict(split=split, kind=kind, source=source, location=location,
                                          retained_source=retained[0], retained_location=retained[1]))
    return {f"{split}/{kind}": count for (split, kind), count in sorted(counts.items())}


def _inputs_unchanged(inventory):
    try:
        return all(sha256_file(item["path"]) == item["sha256"] for item in inventory)
    except OSError:
        return False


def run(sources, report_dir, *, output=None, approved_report=None, tokenizer=None,
        context=512, language_policy="mixed-zh-en", preview_repairs=False):
    inventory = sorted(
        (dict(namespace=s.namespace, split=s.split, path=str(s.path.resolve(strict=True))) for s in sources),
        key=lambda i: (i["namespace"], i["split"], i["path"]),
    )
    if context < 1 or language_policy not in LANGUAGE_POLICIES:
        raise ValueError("invalid context length or language policy")
    if {i["split"] for i in inventory} - {"train", "val", "test"} or not {
        "train", "val"
    } <= {i["split"] for i in inventory}:
        raise ValueError("train and val sources are required; test is audit-only")
    if any(not i["namespace"].strip() for i in inventory) or len({i["path"] for i in inventory}) != len(inventory):
        raise ValueError("use a nonempty namespace and list each source file once")
    report_dir = Path(report_dir).absolute()
    output = Path(output).absolute() if output is not None else None
    if output is not None and (approved_report is None or tokenizer is None):
        raise ValueError("apply requires --approved-report and --tokenizer-dir")
    if output is not None and preview_repairs:
        raise ValueError("repair previews cannot be applied")
    if output is not None and (output.resolve() == report_dir.resolve()
                               or any(a.resolve() in b.resolve().parents for a, b in
                                      ((output, report_dir), (report_dir, output)))):
        raise ValueError("audit and publication directories must be separate")
    for target in [report_dir, *([output] if output is not None else [])]:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
    for item in inventory:
        item["sha256"] = sha256_file(item["path"])
    policy = dict(version=1, sources=inventory, language_policy=language_policy,
                  context=context, tokenizer=tokenizer.semantic_fingerprint if tokenizer else None)
    policy_id = canonical_json_sha256(policy)
    counts = Counter()
    with TemporaryDirectory(dir=report_dir.parent, prefix=".sft-audit-") as scratch, ExitStack() as stack:
        report = Path(scratch) / "report"
        report.mkdir()
        with closing(sqlite3.connect(Path(scratch) / "records.sqlite")) as db:
            db.executescript("""
                CREATE TABLE records(id INTEGER PRIMARY KEY, split TEXT, namespace TEXT, location TEXT,
                                     kind TEXT, identity TEXT, payload TEXT, tokens INTEGER);
                CREATE TABLE keys(kind TEXT,key TEXT,answer TEXT,record_id INTEGER);
            """)
            with (report / "evidence.jsonl").open("w", encoding="utf-8") as handle:
                _inspect(db, inventory, handle, tokenizer, context, language_policy, counts)
            db.execute("CREATE INDEX grouped_keys ON keys(kind,key,record_id)")
            with (report / "findings.jsonl").open("w", encoding="utf-8") as handle:
                findings, breakdown = _diagnose(db, handle)
            blockers = [key for key in ("cross_split", "conflicting_supervision") if findings[key]]
            if not _inputs_unchanged(inventory):
                blockers.append("input_changed")
            for split in ("train", "val"):
                if db.execute("SELECT 1 FROM records WHERE split=? AND payload IS NOT NULL LIMIT 1",
                              (split,)).fetchone() is None:
                    blockers.append(f"empty_{split}")
            eligible = not blockers
            totals = {}
            if eligible:
                with (report / "removals.jsonl").open("w", encoding="utf-8") as handle:
                    totals = _select(db, handle)
            approval = dict(status="PASS" if eligible else "BLOCKED", policy_id=policy_id,
                            policy=policy, counts=dict(counts), findings=dict(findings), finding_breakdown=breakdown,
                            blockers=blockers, planned=totals, near_duplicates="not_evaluated",
                            cross_turn_automatic_removal=False,
                            missing_upstream_ids=counts["input"] - counts["with_upstream_dialogue_id"],
                            identity_coverage="Nonoverlapping fragments require a shared upstream dialogue ID.")
            if preview_repairs and "input_changed" not in blockers:
                with (report / "proposed_repairs.jsonl").open("w", encoding="utf-8") as handle:
                    approval["repair_preview"] = _preview_cross_split_repairs(
                        db, handle, count_tokens=tokenizer is not None,
                    )
                if not _inputs_unchanged(inventory):
                    approval.update(status="BLOCKED", planned={})
                    blockers.append("input_changed")
                    approval.pop("repair_preview")
                    (report / "proposed_repairs.jsonl").unlink()
                    (report / "removals.jsonl").unlink(missing_ok=True)
            if output is not None and eligible:
                prior = strict_json_loads(Path(approved_report).read_text(encoding="utf-8"),
                                          source=str(approved_report))
                if not isinstance(prior, dict) or {k: v for k, v in prior.items() if k != "repair_preview"} != approval:
                    raise ValueError("apply does not match the approved audit report")
            staged = None
            if output is not None and eligible:
                destination = stack.enter_context(TemporaryDirectory(dir=output.parent, prefix=".sft-corpus-"))
                staged = Path(destination) / "publish"
                staged.mkdir()
                _select(db, None, staged)
                artifacts = {f.relative_to(staged).as_posix(): sha256_file(f)
                             for f in sorted(staged.glob("*/*.jsonl"))}
                atomic_write_json(staged / "manifest.json",
                                  dict(policy_id=policy_id, sha256=artifacts, planned=totals), pretty=True)
                if not _inputs_unchanged(inventory):
                    approval.update(status="BLOCKED", planned={})
                    blockers.append("input_changed")
                    (report / "removals.jsonl").unlink()
                    staged = None
            atomic_write_json(report / "audit.json", approval, pretty=True)
            publish_new_directory(report, report_dir)
            if staged is not None:
                publish_new_directory(staged, output)
    return approval


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "dry-run", "apply", "rebuild", "verify", "release-check", "near"))
    parser.add_argument("--source", nargs=3, action="append",
                        metavar=("NAMESPACE", "SPLIT", "PATH"))
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--approved-report", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--language-policy", choices=tuple(LANGUAGE_POLICIES), default="mixed-zh-en")
    parser.add_argument("--full", action="store_true", help="check LCCC-base counts or re-scan the candidate")
    parser.add_argument("--workers", type=int, default=1, help="bounded CPU scan workers for rebuild")
    parser.add_argument("--candidate-dir", type=Path, help="existing candidate to verify")
    parser.add_argument("--loader-sample", type=int, default=128)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be in [1, 32]")
    if args.mode == "near":
        from data.sft.dialogue_near import candidate_rows, raw_rows, review

        if not args.report_dir or bool(args.source) == bool(args.candidate_dir):
            parser.error("near requires --report-dir and exactly one of --source or --candidate-dir")
        if args.candidate_dir:
            files = [args.candidate_dir / "cleaned" / f"{split}.jsonl" for split in ("train", "val", "test")]
            rows = candidate_rows(args.candidate_dir)
            scope = "cleaned_candidate"
        else:
            inputs = [Source(namespace, split, Path(path)) for namespace, split, path in args.source]
            files = [source.path for source in inputs]
            rows = raw_rows(inputs, workers=args.workers)
            scope = "supplied_raw_sources"
        print(json.dumps(review(rows, args.report_dir, input_paths=files, scope=scope),
                         ensure_ascii=False, sort_keys=True))
        return 1
    if args.mode in {"verify", "release-check"}:
        from data.sft.dialogue_release import verify_candidate

        if not args.candidate_dir or args.loader_sample < 1:
            parser.error("--candidate-dir and a positive --loader-sample are required")
        verified = verify_candidate(args.candidate_dir, loader_sample=args.loader_sample,
                                    full=args.full, workers=args.workers)
        if args.report_dir:
            atomic_write_json(args.report_dir / "verification.json", verified, pretty=True)
        print(json.dumps(verified, ensure_ascii=False, sort_keys=True))
        return int(args.mode == "release-check" and verified["overall_release_gate"] != "PASS")
    if not args.source:
        parser.error("provide at least one --source")
    sources = [Source(namespace, split, Path(path)) for namespace, split, path in args.source]
    if args.mode == "rebuild":
        from data.sft.dialogue_release import EXPECTED_LCCC, rebuild

        if not args.output_dir:
            parser.error("rebuild requires --output-dir for the versioned candidate")
        try:
            report = rebuild(sources, args.output_dir, workers=args.workers,
                             expected=EXPECTED_LCCC if args.full else None)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report["gates"], ensure_ascii=False, sort_keys=True))
        return int(report["gates"]["overall_release_gate"] != "PASS")
    if not args.report_dir or args.full or args.workers != 1:
        parser.error("legacy modes require --report-dir; --full/--workers are for rebuild")
    if (args.mode == "apply") != (args.output_dir is not None):
        parser.error("--output-dir is required only for apply")
    tokenizer = load_tokenizer_from_dir(args.tokenizer_dir)[0] if args.tokenizer_dir else None
    report = run(sources, args.report_dir, output=args.output_dir, approved_report=args.approved_report,
                 tokenizer=tokenizer, context=args.context, language_policy=args.language_policy,
                 preview_repairs=args.mode == "dry-run")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return int(report["status"] == "BLOCKED")


if __name__ == "__main__":
    raise SystemExit(main())
