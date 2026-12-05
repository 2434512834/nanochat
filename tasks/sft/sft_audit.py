"""
Audit local SFT datasets before supervised fine-tuning.

The audit is intentionally independent of torch/datasets so it can run quickly
on local JSON/JSONL data. It reports malformed rows, duplicate conversations,
train/val leakage by exact conversation or prompt, overlong examples, role
counts, and optional mixture-config intent.
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path
from typing import cast

from tasks.eval_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.data_quality.article_lineage import article_isolation, article_keys
from nanochat.data_quality.text_cleaning import DEFAULT_SFT_TEXT_PROFILE, TEXT_PROFILES, semantic_text_key
from data.sft.records import iter_records, verify_validation_file_manifest
from data.dialogue_quality import open_dialogue_diagnostics
from nanochat.data_loaders.disk_rows import DiskRows
from nanochat.post_training.sft_records import normalize_record
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.data_quality.unicode_controls import UNICODE_POLICY_VERSION, iter_format_controls
from nanochat.post_training.sft_contexts import supervised_contexts
from tasks.sft_mixture_config import load_mixture_config, summarize_config

AUDIT_SCHEMA = "nanochat.sft_audit.v2"
FINGERPRINT_SCHEMA = "nanochat.sft_normalized_records.v1"
DATA_CONTRACT_SCHEMA = "nanochat.sft_data_contract.v1"


def stable_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_training_record(normalized):
    """Keep normalized supervision and lineage for the training data contract."""
    record = {"task": "local_sft", "messages": normalized["messages"]}
    options = dict(normalized.get("sft_options", {}))
    # ``source`` is diagnostic provenance and often contains an absolute path;
    # moving an unchanged dataset must not alter its content identity.
    options.pop("source", None)
    if options:
        record["sft_options"] = options
    if "metadata" in normalized:
        record["metadata"] = normalized["metadata"]
    return record


def ordered_records_fingerprint(records):
    """Hash normalized records with an unambiguous, order-sensitive framing."""
    hasher = hashlib.sha256()
    for record in records:
        _update_record_fingerprint(hasher, record)
    return hasher.hexdigest()


def _update_record_fingerprint(hasher, record):
    encoded = stable_json(record).encode("utf-8")
    hasher.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
    hasher.update(encoded)


def _iter_audit_records(path, task_type, errors):
    try:
        found = False
        for _, record in iter_records(path):
            found = True
            yield record
        if not found:
            raise ValueError("data source contains no records")
    except Exception as exc:
        errors.append({
            "path": str(path), "row": None, "task": task_type,
            "error": f"{type(exc).__name__}: {exc}",
        })


class _AuditIndex:
    def __init__(self):
        self.db = sqlite3.connect("")
        self.db.execute("PRAGMA temp_store = FILE")
        self.db.execute(
            "CREATE TABLE keys (kind TEXT, key TEXT, item TEXT, PRIMARY KEY (kind, key)) "
            "WITHOUT ROWID"
        )

    def close(self):
        self.db.close()

    def get(self, kind, key):
        row = self.db.execute(
            "SELECT item FROM keys WHERE kind = ? AND key = ?", (kind, key),
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def set(self, kind, key, item):
        self.db.execute(
            "INSERT INTO keys VALUES (?, ?, ?) ON CONFLICT(kind, key) "
            "DO UPDATE SET item = excluded.item",
            (kind, key, json.dumps(item, ensure_ascii=False)),
        )


def build_data_contract(train_report, val_report):
    identity = {
        "fingerprint_schema": FINGERPRINT_SCHEMA,
        "train": {
            "fingerprint": train_report["content_fingerprint"],
            "valid_records": train_report["valid_records"],
        },
        "val": None
        if val_report is None
        else {
            "fingerprint": val_report["content_fingerprint"],
            "valid_records": val_report["valid_records"],
        },
    }
    return {
        "schema": DATA_CONTRACT_SCHEMA,
        "scope": "normalized local_sft sources",
        "fingerprint": digest(stable_json(identity)),
        **identity,
    }


def message_text(messages, role=None):
    selected = [
        message["content"] for message in messages if role is None or message["role"] == role
    ]
    return "\n".join(selected).strip()


def audit_split(
    name,
    paths,
    fmt="auto",
    max_chars=8192,
    formats=None,
    task_types=None,
    text_profiles=None,
    keep_messages=True,
    dialogue_diagnostics=None,
):
    with closing(_AuditIndex()) as index:
        return _audit_split(
            name, paths, fmt, max_chars, formats, task_types, text_profiles,
            keep_messages, dialogue_diagnostics, index,
        )


def _audit_split(
    name, paths, fmt, max_chars, formats, task_types, text_profiles,
    keep_messages, dialogue_diagnostics, lookup,
):
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    errors = []
    rows = DiskRows()
    fingerprint = hashlib.sha256()
    role_counts = Counter()
    turn_counts = Counter()
    safety_findings = Counter()
    format_controls = Counter()
    safety_flagged_rows = 0
    would_block_by_source = Counter()
    overlong = []
    duplicate_conversations = []
    duplicate_prompts = []
    total_raw = 0
    conflicting_answer_prompts = 0
    reasoning_chars = 0
    assistant_content_chars = 0

    formats = list(formats) if formats is not None else [fmt] * len(paths)
    if len(formats) != len(paths):
        raise ValueError("formats must align one-to-one with paths")
    task_types = list(task_types) if task_types is not None else ["local_sft"] * len(paths)
    if len(task_types) != len(paths):
        raise ValueError("task_types must align one-to-one with paths")
    if any(task_type != "local_sft" for task_type in task_types):
        raise ValueError("task_types must contain only local_sft")
    text_profiles = (
        list(text_profiles) if text_profiles is not None else [DEFAULT_SFT_TEXT_PROFILE] * len(paths)
    )
    if len(text_profiles) != len(paths):
        raise ValueError("text_profiles must align one-to-one with paths")
    if any(profile not in TEXT_PROFILES for profile in text_profiles):
        raise ValueError(f"text_profiles must contain only {TEXT_PROFILES}")

    for raw_path, path_format, task_type, text_profile in zip(
        paths, formats, task_types, text_profiles, strict=False
    ):
        path = Path(raw_path)
        records = _iter_audit_records(path, task_type, errors)
        for index, record in enumerate(records, start=1):
            total_raw += 1
            source = f"{path}:{index}"
            try:
                normalized = normalize_record(
                    record,
                    fmt=path_format,
                    source=source,
                    text_profile=text_profile,
                )
            except Exception as exc:
                errors.append(
                    {
                        "path": str(path),
                        "row": index,
                        "task": task_type,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            raw_messages = normalized.get("messages")
            if not isinstance(raw_messages, list) or not all(
                isinstance(message, dict)
                and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)
                for message in raw_messages
            ):
                errors.append(
                    {
                        "path": str(path),
                        "row": index,
                        "task": task_type,
                        "error": "ValueError: normalized messages must contain string role/content",
                    }
                )
                continue
            messages = cast(list[dict[str, str]], raw_messages)
            training_record = canonical_training_record(normalized)
            row_findings = set()
            row_controls = set()
            for message in messages:
                role_counts[message["role"]] += 1
                for field in ("content", "reasoning_content"):
                    text = message.get(field, "")
                    row_findings.update(
                        (finding.category, finding.severity, finding.label)
                        for finding in scan_text_safety(text)
                    )
                    row_controls.update(
                        (finding.codepoint, finding.severity, finding.allowed)
                        for finding in iter_format_controls(text)
                    )
            safety_findings.update(row_findings)
            format_controls.update(row_controls)
            safety_flagged_rows += bool(row_findings or row_controls)
            if any(
                category in BLOCKING_CATEGORIES or severity in BLOCKING_SEVERITIES
                for category, severity, _ in row_findings
            ):
                would_block_by_source[str(path)] += 1
            turn_counts[len(messages)] += 1
            row_reasoning_chars = sum(len(message.get("reasoning_content", "")) for message in messages)
            reasoning_chars += row_reasoning_chars
            assistant_content_chars += sum(
                len(message["content"]) for message in messages if message["role"] == "assistant"
            )
            char_count = sum(len(message["content"]) for message in messages) + row_reasoning_chars
            conv_hash = digest(stable_json(messages))
            # Use the same case-preserving prompt identity as the training split.
            prompt_hash = digest(semantic_text_key(message_text(messages, role="user")))
            contexts = list(supervised_contexts(messages))
            for context_hash, answer_hash in contexts:
                first_answer = lookup.get("answer", context_hash)
                if first_answer is None:
                    lookup.set("answer", context_hash, answer_hash)
                elif first_answer and first_answer != answer_hash:
                    conflicting_answer_prompts += 1
                    lookup.set("answer", context_hash, False)
            row = {
                "source": source,
                "task": task_type,
                "metadata": normalized.get("metadata", {}),
                "conversation_hash": conv_hash,
                "prompt_hash": prompt_hash,
                "supervised_context_hashes": [context_hash for context_hash, _ in contexts],
            }
            if keep_messages:
                row.update(
                    messages=messages, char_count=char_count, turn_count=len(messages),
                    _training_record=training_record,
                )
            _update_record_fingerprint(fingerprint, training_record)
            if dialogue_diagnostics is not None:
                dialogue_diagnostics.add(name, source, messages)
            if char_count > max_chars:
                overlong.append(
                    {
                        "source": source,
                        "task": task_type,
                        "char_count": char_count,
                        "max_chars": max_chars,
                    }
                )
            first = lookup.get("conversation", conv_hash)
            if first is not None:
                duplicate_conversations.append(
                    {
                        "source": source,
                        "task": task_type,
                        "first_source": first["source"],
                        "first_task": first["task"],
                        "conversation_hash": conv_hash,
                    }
                )
            else:
                lookup.set("conversation", conv_hash, {"source": source, "task": task_type})
            first = lookup.get("prompt", prompt_hash)
            if first is not None:
                duplicate_prompts.append(
                    {
                        "source": source,
                        "task": task_type,
                        "first_source": first["source"],
                        "first_task": first["task"],
                        "prompt_hash": prompt_hash,
                        "same_conversation": first["conversation_hash"] == conv_hash,
                    }
                )
            else:
                lookup.set("prompt", prompt_hash, {
                    "source": source, "task": task_type, "conversation_hash": conv_hash,
                })
            rows.append(row)

    rows.flush()
    content_fingerprint = fingerprint.hexdigest()
    return {
        "name": name,
        "paths": [str(path) for path in paths],
        "format": formats[0]
        if formats and len(set(formats)) == 1
        else ("mixed" if formats else fmt),
        "source_formats": [
            {
                "path": str(path),
                "task": task_type,
                "format": path_format,
                "text_profile": text_profile,
            }
            for path, task_type, path_format, text_profile in zip(
                paths, task_types, formats, text_profiles, strict=False
            )
        ],
        "total_raw_records": total_raw,
        "valid_records": len(rows),
        "invalid_records": len(errors),
        "content_safety": {
            "scanned_records": len(rows),
            "flagged_records": safety_flagged_rows,
            "would_block_records": sum(would_block_by_source.values()),
            "would_block_by_source": dict(sorted(would_block_by_source.items())),
            "unicode_policy": UNICODE_POLICY_VERSION,
            "blocking_severities": list(BLOCKING_SEVERITIES),
            "blocking_categories": list(BLOCKING_CATEGORIES),
            "findings": [
                {"category": category, "severity": severity, "label": label, "records": count}
                for (category, severity, label), count in sorted(safety_findings.items())
            ],
            "format_controls": [
                {"codepoint": codepoint, "severity": severity, "allowed": allowed, "records": count}
                for (codepoint, severity, allowed), count in sorted(format_controls.items())
            ],
        },
        "fingerprint_schema": FINGERPRINT_SCHEMA,
        "content_fingerprint": content_fingerprint,
        "errors": errors,
        "duplicate_conversations": duplicate_conversations,
        "duplicate_prompts": duplicate_prompts,
        "overlong": overlong,
        "conflicting_answer_prompts": conflicting_answer_prompts,
        "assistant_content_chars": assistant_content_chars,
        "reasoning_content_chars": reasoning_chars,
        "role_counts": dict(role_counts),
        "turn_count_histogram": {str(key): value for key, value in sorted(turn_counts.items())},
        "_rows": rows,
    }


def leakage_between(train_report, val_report):
    with closing(_AuditIndex()) as lookup:
        for row in train_report["_rows"]:
            source = row["source"]
            task = row["task"]
            conversation = row["conversation_hash"]
            lookup.set("conversation", conversation, {"source": source, "task": task})
            lookup.set("prompt", row["prompt_hash"], {
                "source": source, "task": task, "conversation_hash": conversation,
            })
            for context in row["supervised_context_hashes"]:
                lookup.set("context", context, source)
        return _report_leaks(lookup, val_report)


def _report_leaks(lookup, val_report):
    supervised_context_leaks = []
    conversation_leaks = []
    prompt_leaks = []
    for row in val_report["_rows"]:
        for context in row["supervised_context_hashes"]:
            train_context = lookup.get("context", context)
            if train_context is not None:
                supervised_context_leaks.append({
                    "context_hash": context,
                    "train_source": train_context,
                    "val_source": row["source"],
                })
        train_row = lookup.get("conversation", row["conversation_hash"])
        if train_row:
            conversation_leaks.append(
                {
                    "train_source": train_row["source"],
                    "val_source": row["source"],
                    "train_task": train_row["task"],
                    "val_task": row["task"],
                    "conversation_hash": row["conversation_hash"],
                }
            )
        train_prompt = lookup.get("prompt", row["prompt_hash"])
        if train_prompt:
            prompt_leaks.append(
                {
                    "train_source": train_prompt["source"],
                    "val_source": row["source"],
                    "train_task": train_prompt["task"],
                    "val_task": row["task"],
                    "prompt_hash": row["prompt_hash"],
                    "same_conversation": train_prompt["conversation_hash"]
                    == row["conversation_hash"],
                }
            )
    return {
        "conversation_leaks": conversation_leaks,
        "prompt_leaks": prompt_leaks,
        "supervised_context_leaks": supervised_context_leaks,
    }


def strip_private_rows(split_report):
    public = dict(split_report)
    public.pop("_rows", None)
    return public


def mixture_summary(path):
    if not path:
        return None
    config = load_mixture_config(path)
    entries = summarize_config(config)
    return {
        "path": str(path),
        "settings": config.get("settings", {}),
        "entries": entries,
    }


def _normalize_sources(sources):
    normalized = []
    for source in sources:
        if len(source) == 2:
            path, source_format = source
            task_type = "local_sft"
            text_profile = DEFAULT_SFT_TEXT_PROFILE
        elif len(source) == 3:
            path, task_type, source_format = source
            text_profile = DEFAULT_SFT_TEXT_PROFILE
        elif len(source) == 4:
            path, task_type, source_format, text_profile = source
        else:
            raise ValueError(
                "audit sources must be (path, format), (path, task, format), "
                "or (path, task, format, text_profile)"
            )
        if task_type != "local_sft":
            raise ValueError(f"unsupported auditable SFT task: {task_type}")
        if text_profile not in TEXT_PROFILES:
            raise ValueError(f"unsupported text profile: {text_profile!r}")
        normalized.append((path, task_type, source_format, text_profile))
    return normalized


def build_audit_report_from_sources(
    train_sources,
    val_sources=None,
    max_chars=8192,
    mixture_config="",
    dialogue_quality=False,
):
    train_sources = _normalize_sources(train_sources)
    val_sources = _normalize_sources(val_sources or [])
    train_paths = [path for path, _task, _fmt, _profile in train_sources]
    train_tasks = [task for _path, task, _fmt, _profile in train_sources]
    train_formats = [source_format for _path, _task, source_format, _profile in train_sources]
    train_profiles = [profile for _path, _task, _fmt, profile in train_sources]
    val_paths = [path for path, _task, _fmt, _profile in val_sources]
    val_tasks = [task for _path, task, _fmt, _profile in val_sources]
    val_formats = [source_format for _path, _task, source_format, _profile in val_sources]
    val_profiles = [profile for _path, _task, _fmt, profile in val_sources]
    validation_files = [verify_validation_file_manifest(path) for path in val_paths]
    with (open_dialogue_diagnostics() if dialogue_quality else nullcontext()) as diagnostics:
        train_report = audit_split(
            "train",
            train_paths,
            max_chars=max_chars,
            formats=train_formats,
            task_types=train_tasks,
            text_profiles=train_profiles,
            keep_messages=False,
            dialogue_diagnostics=diagnostics,
        )
        val_report = (
            audit_split(
                "val",
                val_paths,
                max_chars=max_chars,
                formats=val_formats,
                task_types=val_tasks,
                text_profiles=val_profiles,
                keep_messages=False,
                dialogue_diagnostics=diagnostics,
            )
            if val_paths
            else None
        )
        quality = diagnostics.report() if diagnostics is not None else None
    leakage = (
        leakage_between(train_report, val_report)
        if val_report
        else {
            "conversation_leaks": [],
            "prompt_leaks": [],
            "supervised_context_leaks": [],
        }
    )
    def article_rows(report):
        for row in report["_rows"] if report else ():
            source = row["source"]
            yield source, article_keys(row["metadata"], source=source)

    isolation = article_isolation(article_rows(train_report), article_rows(val_report))
    # A normalized prompt appearing in both train and validation invalidates the
    # holdout. Exact conversation leaks are already counted above, so count
    # only the different-completion cases here to avoid reporting one row twice.
    cross_split_prompt_leaks = [
        item for item in leakage["prompt_leaks"] if not item["same_conversation"]
    ]
    already_blocked_sources = {
        item["val_source"] for item in leakage["conversation_leaks"] + cross_split_prompt_leaks
    }
    additional_context_leaks = {
        item["val_source"] for item in leakage["supervised_context_leaks"]
    } - already_blocked_sources
    blocking_issues = (
        train_report["invalid_records"]
        + train_report["content_safety"]["would_block_records"]
        + len(train_report["duplicate_conversations"])
        + len(leakage["conversation_leaks"])
        + len(cross_split_prompt_leaks)
        + len(additional_context_leaks)
        + len(isolation["conflicts"])
        + train_report["conflicting_answer_prompts"]
    )
    if val_report:
        blocking_issues += (
            val_report["invalid_records"]
            + val_report["content_safety"]["would_block_records"]
            + len(val_report["duplicate_conversations"])
            + val_report["conflicting_answer_prompts"]
        )
    train_prompt_warnings = list(train_report["duplicate_prompts"])
    val_prompt_warnings = list(val_report["duplicate_prompts"] if val_report else [])
    warning_count = len(train_prompt_warnings) + len(train_report["overlong"])
    if val_report:
        warning_count += len(val_prompt_warnings) + len(val_report["overlong"])
    return {
        "schema": AUDIT_SCHEMA,
        "ok": blocking_issues == 0,
        "blocking_issue_count": blocking_issues,
        "warning_count": warning_count,
        "audited_source_count": len(train_sources) + len(val_sources),
        "max_chars": max_chars,
        "train": strip_private_rows(train_report),
        "val": strip_private_rows(val_report) if val_report else None,
        "leakage": leakage,
        "article_isolation": isolation,
        "mixture": mixture_summary(mixture_config),
        "data_contract": build_data_contract(train_report, val_report),
        "validation_file_manifests": validation_files,
        **({"dialogue_quality": quality} if quality is not None else {}),
    }


def auditable_sft_sources_from_mixture(path, split):
    """Return local SFT sources using their real normalization contract."""
    config = load_mixture_config(path)
    sources = []
    for entry in config[split]:
        task_type = entry["task"]
        if task_type != "local_sft":
            continue
        source_path = entry.get("path")
        if not source_path:
            raise ValueError(f"{task_type} entry requires path")
        source_format = entry.get("format", "auto")
        text_profile = entry.get("text_profile", DEFAULT_SFT_TEXT_PROFILE)
        sources.append((source_path, task_type, source_format, text_profile))
    return sources


def _preflight_cli_paths(args, train_sources, val_sources):
    if not args.output:
        return
    paths = {"report output": args.output}
    if args.mixture_config:
        paths["mixture config input"] = args.mixture_config
    for split, sources in (("train", train_sources), ("val", val_sources)):
        for source_index, (raw_path, _task_type, _fmt, _profile) in enumerate(sources):
            source_path = Path(raw_path).expanduser()
            paths[f"{split} input {source_index}"] = source_path
            if source_path.is_dir():
                for file_index, path in enumerate(sorted(source_path.iterdir())):
                    if path.is_file() and path.name.endswith((".json", ".jsonl", ".parquet")):
                        paths[f"{split} input {source_index} file {file_index}"] = path
    ensure_distinct_paths(paths)
    validate_output_target(args.output, overwrite=args.overwrite)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Audit local SFT data quality and train/val leakage"
    )
    parser.add_argument(
        "--train",
        action="append",
        default=[],
        help="train JSON/JSONL/Parquet file or directory; can be repeated",
    )
    parser.add_argument(
        "--val",
        action="append",
        default=[],
        help="validation JSON/JSONL/Parquet file or directory; can be repeated",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "messages", "sharegpt", "prompt_completion"],
    )
    parser.add_argument("--text-profile", choices=TEXT_PROFILES, default=DEFAULT_SFT_TEXT_PROFILE)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=8192,
        help="warn when a normalized conversation exceeds this character count",
    )
    parser.add_argument(
        "--mixture-config", type=str, default="", help="optional SFT mixture config to summarize"
    )
    parser.add_argument("--output", type=str, default="", help="write audit JSON report")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing report atomically"
    )
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    parser.add_argument("--dialogue-quality", action="store_true", help="report lexical near matches and reply templates")
    parser.add_argument(
        "--allow-issues",
        "--advisory",
        dest="allow_issues",
        action="store_true",
        help="explicitly return success despite blocking issues (report remains ok=false)",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.max_chars < 1:
        parser.error("--max-chars must be positive")
    train_sources = [(path, "local_sft", args.format, args.text_profile) for path in args.train]
    val_sources = [(path, "local_sft", args.format, args.text_profile) for path in args.val]
    if args.mixture_config:
        train_sources.extend(auditable_sft_sources_from_mixture(args.mixture_config, "train"))
        val_sources.extend(auditable_sft_sources_from_mixture(args.mixture_config, "val"))
    if not train_sources and not args.mixture_config:
        parser.error("at least one --train or --mixture-config is required")
    try:
        _preflight_cli_paths(args, train_sources, val_sources)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = build_audit_report_from_sources(
        train_sources,
        val_sources=val_sources,
        max_chars=args.max_chars,
        mixture_config=args.mixture_config,
        dialogue_quality=args.dialogue_quality,
    )
    if args.output:
        atomic_write_json(
            args.output,
            report,
            pretty=args.pretty,
            overwrite=args.overwrite,
        )
    else:
        indent = 2 if args.pretty else None
        print(json.dumps(report, ensure_ascii=False, indent=indent, sort_keys=True))
    if not report["ok"]:
        print(
            f"sft audit found {report['blocking_issue_count']} blocking issue(s)", file=sys.stderr
        )
    return 1 if not report["ok"] and not args.allow_issues else 0


if __name__ == "__main__":
    sys.exit(main())
