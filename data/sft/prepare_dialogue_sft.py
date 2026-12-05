"""Clean raw SFT dialogue data and publish disjoint training and validation files."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import regex
from opencc import OpenCC
from xlsxwriter import Workbook

from data.dialogue_formats import adapt_record
from data.dialogue_quality import DialogueDiagnostics, load_human_verdicts
from data.raw_records import open_jsonl
from data.sft.records import iter_records, validation_file_manifest, validation_manifest_path
from nanochat.data_quality.article_lineage import article_keys, record_metadata
from nanochat.post_training.sft_records import normalize_record
from nanochat.data_quality.text_cleaning import semantic_text_key
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.fingerprints import canonical_json_sha256, strict_json_loads
from nanochat.report_artifacts import atomic_write_json
from nanochat.post_training.sft_contexts import supervised_contexts

HAN = regex.compile(r"\p{Script=Han}")
LANGUAGE_POLICIES = {
    "mixed-zh-en": "simplified_chinese_mixed_english_v1",
    "strict-zh": "simplified_chinese_only_v1",
}
UNSUPPORTED_MIXED_LETTER = regex.compile(
    r"[\p{Alphabetic}--[\p{Script=Han}\p{Script=Latin}\p{Script=Greek}\p{Script=Common}\p{Script=Inherited}]]",
    regex.VERSION1,
)
NON_HAN_LETTER = regex.compile(r"[\p{Alphabetic}--\p{Script=Han}]", regex.VERSION1)
EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_CELL_BYTES = 32_767 * 2
REVIEW_HEADERS = ("对话 ID", "数据集划分", "轮次", "角色", "正文", "推理内容",
                  "人工审核", "标注备注", "原始来源")
REVIEW_ROLES = {"system": "系统", "user": "用户", "assistant": "助手"}


def dialogue_language_rejection(messages, simplified, *, language_policy="mixed-zh-en"):
    if language_policy not in LANGUAGE_POLICIES:
        raise ValueError(f"unknown dialogue language policy: {language_policy}")
    strict = language_policy == "strict-zh"
    disallowed_letters = NON_HAN_LETTER if strict else UNSUPPORTED_MIXED_LETTER
    found_han = False
    for message in messages:
        for field in ("content", "reasoning_content"):
            text = message.get(field, "")
            if field == "reasoning_content" and not text.strip():
                continue
            if disallowed_letters.search(text):
                return "non_chinese_letter" if strict else "unsupported_letter"
            has_han = bool(HAN.search(text))
            if strict and not has_han:
                return "no_han_text"
            found_han |= has_han
            if simplified.convert(text) != text:
                return "traditional_chinese"
    return None if found_han else "no_han_text"


def iter_raw(path):
    if path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        with open_jsonl(path) as handle:
            for number, line in enumerate(handle, 1):
                source = f"{path}:{number}"
                if not line.strip():
                    yield source, None, "blank"
                    continue
                try:
                    row = strict_json_loads(line, source=source)
                except (ValueError, RecursionError):
                    yield source, None, "invalid_json"
                    continue
                yield source, row, None
    else:
        yield from ((source, row, None) for source, row in iter_records(path, allow_raw_parquet=True))


def normalize_dialogue(raw, source_format, source, counts):
    metadata = record_metadata(raw, source=source) if isinstance(raw, dict) else {}
    raw = adapt_record(raw, source_format)
    if metadata:
        raw = {**raw, "metadata": metadata}
    try:
        return normalize_record(raw, source=source)
    except ValueError:
        row = normalize_record(raw, source=source, trim_unanswered_user=True)
        counts["trimmed_unanswered_user"] += 1
        return row


def excel_preview(text):
    encoded = text.encode("utf-16-le")
    if len(encoded) <= EXCEL_MAX_CELL_BYTES:
        return text, False
    suffix = "〔全文见 JSONL〕"
    prefix = encoded[:EXCEL_MAX_CELL_BYTES - len(suffix.encode("utf-16-le"))]
    return prefix.decode("utf-16-le", errors="ignore") + suffix, True


def finish_review_sheet(sheet, next_row):
    sheet.autofilter(0, 0, next_row - 1, len(REVIEW_HEADERS) - 1)
    sheet.data_validation(1, 6, next_row - 1, 6, {
        "validate": "list", "source": ["通过", "待修正", "整条剔除"],
    })


def write_split(database, stage, workbook, formats, split, validation, counts):
    query = (
        "SELECT digest, source, record FROM records "
        "WHERE split = ? ORDER BY seq"
    )
    label = "验证集" if validation else "训练集"
    sheet = None
    sheet_number = 0
    next_row = EXCEL_MAX_ROWS
    with (stage / f"{split}.jsonl").open("w", encoding="utf-8") as destination:
        for digest, source, record in database.execute(query, (split,)):
            row = json.loads(record)
            row.update(dialogue_id=digest, source=source)
            destination.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            counts[split] += 1
            for turn, message in enumerate(row["messages"], 1):
                if next_row >= EXCEL_MAX_ROWS:
                    if sheet is not None:
                        finish_review_sheet(sheet, next_row)
                    sheet_number += 1
                    sheet = workbook.add_worksheet(f"{label}_{sheet_number}")
                    sheet.write_row(0, 0, REVIEW_HEADERS, formats["header"])
                    sheet.set_row(0, 22)
                    sheet.freeze_panes(1, 4)
                    sheet.set_column(0, 0, 25)
                    sheet.set_column(1, 3, 10)
                    sheet.set_column(4, 5, 58, formats["body"])
                    sheet.set_column(6, 6, 12)
                    sheet.set_column(7, 8, 34, formats["body"])
                    next_row = 1
                content, content_cut = excel_preview(message["content"])
                reasoning, reasoning_cut = excel_preview(message.get("reasoning_content", ""))
                counts["excel_turns"] += 1
                if content_cut or reasoning_cut:
                    counts["excel_truncated_turns"] += 1
                sheet.write_row(next_row, 0, [
                    digest, label, turn, REVIEW_ROLES[message["role"]], content, reasoning,
                    "", "", source,
                ])
                next_row += 1
    if sheet is not None:
        finish_review_sheet(sheet, next_row)


def prepare(
    inputs, output, *, val_inputs, seed=42, source_format="auto", language_policy="mixed-zh-en",
    turn_mode="any",
    human_semantic_audit=None,
):
    inputs = [Path(path).resolve() for path in inputs]
    val_inputs = [Path(path).resolve() for path in val_inputs]
    if turn_mode not in {"any", "single_turn", "multi_turn"}:
        raise ValueError(f"unknown turn mode: {turn_mode}")
    if not inputs or not val_inputs:
        raise ValueError("both training and validation inputs are required")
    if set(inputs) & set(val_inputs):
        raise ValueError("training and validation input paths overlap")
    split_inputs = [(path, split) for paths, split in ((inputs, "train"), (val_inputs, "val")) for path in paths]
    if language_policy not in LANGUAGE_POLICIES:
        raise ValueError(f"unknown dialogue language policy: {language_policy}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(excel_truncated_turns=0)
    pending_human, human_identity = load_human_verdicts(human_semantic_audit)
    human_verdicts = dict(pending_human)
    simplified = OpenCC("t2s.json")
    with TemporaryDirectory(prefix=".dialogue-", dir=output.parent) as workspace:
        stage = Path(workspace) / "published"
        stage.mkdir()
        source_placements = {}
        with closing(sqlite3.connect(Path(workspace) / "split.sqlite")) as database:
            diagnostics = DialogueDiagnostics(database)
            database.execute(
                "CREATE TABLE records (seq INTEGER PRIMARY KEY, digest TEXT UNIQUE, "
                "group_id TEXT, split TEXT, source TEXT, record TEXT)"
            )
            database.execute(
                "CREATE TABLE targets (context TEXT, answer TEXT, record_id INTEGER)"
            )
            with (stage / "rejected.jsonl").open("w", encoding="utf-8") as rejected:
                for path, split in split_inputs:
                    for source, raw, reason in iter_raw(path):
                        counts["input"] += 1
                        if reason is None:
                            try:
                                row = normalize_dialogue(raw, source_format, source, counts)
                            except (ValueError, RecursionError):
                                reason = "invalid_conversation"
                            else:
                                messages = row["messages"]
                                users = [m["content"] for m in messages if m["role"] == "user"]
                                findings = [
                                    finding
                                    for message in messages
                                    for field in ("content", "reasoning_content")
                                    for finding in scan_text_safety(message.get(field, ""))
                                ]
                                if (turn_mode == "single_turn" and len(users) != 1) or (
                                    turn_mode == "multi_turn" and len(users) < 2
                                ):
                                    reason = "turn_mode_mismatch"
                                elif any(item.category in BLOCKING_CATEGORIES for item in findings):
                                    reason = "personal_information"
                                elif any(item.severity in BLOCKING_SEVERITIES for item in findings):
                                    reason = "high_risk_text"
                                else:
                                    reason = dialogue_language_rejection(
                                        messages, simplified, language_policy=language_policy,
                                    )
                                if reason is None:
                                    for key in article_keys(row.get("metadata", {}), source=source):
                                        previous_split, previous_source = source_placements.setdefault(key, (split, source))
                                        if previous_split != split:
                                            raise ValueError(f"article overlaps train and validation: {previous_source} and {source}")
                                    digest = canonical_json_sha256(messages)
                                    human_checks = human_verdicts.get(digest, {})
                                    pending_human.pop(digest, None)
                                    if "flag" in human_checks.values():
                                        counts["human_semantic_flag"] += 1
                                        rejected.write(json.dumps({
                                            "source": source, "split": split, "dialogue_id": digest,
                                            "reason": "human_semantic_flag", "semantic_checks": human_checks,
                                        }, ensure_ascii=False) + "\n")
                                        continue
                                    group_id = canonical_json_sha256(
                                        [seed, semantic_text_key(users[0])]
                                    )
                                    inserted = database.execute(
                                        "INSERT INTO records (digest, group_id, split, source, record) "
                                        "VALUES (?, ?, ?, ?, ?) ON CONFLICT(digest) DO NOTHING",
                                        (digest, group_id, split, source, json.dumps(row, ensure_ascii=False)),
                                    )
                                    if inserted.rowcount == 0:
                                        existing_split, = database.execute(
                                            "SELECT split FROM records WHERE digest = ?", (digest,)
                                        ).fetchone()
                                        if existing_split != split:
                                            raise ValueError(f"{source}: duplicate dialogue across train and validation")
                                        reason = "duplicate"
                                    else:
                                        database.executemany(
                                            "INSERT INTO targets VALUES (?, ?, ?)",
                                            ((context, answer, inserted.lastrowid)
                                             for context, answer in supervised_contexts(messages)),
                                        )
                        if reason is not None:
                            counts[reason] += 1
                            rejected.write(json.dumps(
                                {"source": source, "reason": reason}, ensure_ascii=False
                            ) + "\n")
                if database.execute(
                    "SELECT 1 FROM records GROUP BY group_id HAVING MIN(split) <> MAX(split) LIMIT 1"
                ).fetchone():
                    raise ValueError("first-user prompt overlap across train and validation")
                if database.execute(
                    "SELECT 1 FROM targets JOIN records ON records.seq = targets.record_id "
                    "GROUP BY context HAVING MIN(split) <> MAX(split) LIMIT 1"
                ).fetchone():
                    raise ValueError("supervised context overlap across train and validation")
                database.execute(
                    "CREATE TEMP TABLE conflicts AS SELECT DISTINCT record_id FROM targets "
                    "WHERE context IN (SELECT context FROM targets GROUP BY context "
                    "HAVING COUNT(DISTINCT answer) > 1)"
                )
                for (source,) in database.execute(
                    "SELECT source FROM records WHERE seq IN (SELECT record_id FROM conflicts)"
                ):
                    counts["conflicting_supervision"] += 1
                    rejected.write(json.dumps(
                        {"source": source, "reason": "conflicting_supervision"}, ensure_ascii=False
                    ) + "\n")
                database.execute("DELETE FROM records WHERE seq IN (SELECT record_id FROM conflicts)")

            if pending_human:
                raise ValueError(f"human semantic audit has {len(pending_human)} unmatched dialogue IDs")
            with (stage / "review.jsonl").open("w", encoding="utf-8") as review:
                for digest, split, source, record in database.execute(
                    "SELECT digest, split, source, record FROM records ORDER BY seq"
                ):
                    diagnostics.add(split, source, json.loads(record)["messages"])
                    checks = human_verdicts.get(digest, {})
                    if "uncertain" in checks.values():
                        review.write(json.dumps({
                            "source": source, "split": split, "dialogue_id": digest,
                            "semantic_checks": checks,
                        }, ensure_ascii=False) + "\n")
            quality_diagnostics = diagnostics.report()

            with Workbook(str(stage / "dialogue_review.xlsx"), {
                "constant_memory": True, "tmpdir": str(stage), "use_zip64": True,
                "strings_to_formulas": False, "strings_to_urls": False,
            }) as workbook:
                formats = {
                    "header": workbook.add_format({"bold": True, "bg_color": "#DAE5EF"}),
                    "body": workbook.add_format({"text_wrap": True, "valign": "top"}),
                }
                write_split(database, stage, workbook, formats, "train", False, counts)
                write_split(database, stage, workbook, formats, "val", True, counts)
        if not counts["train"] or not counts["val"]:
            raise ValueError("train and validation must both contain valid dialogues")
        validation_path = stage / "val.jsonl"
        atomic_write_json(
            validation_manifest_path(validation_path),
            validation_file_manifest(validation_path),
            pretty=True,
        )
        report = {
            "schema": "nanochat.dialogue_sft_preparation.v1",
            "inputs": [str(path.resolve()) for path in inputs],
            "source_format": source_format,
            "language_policy": LANGUAGE_POLICIES[language_policy],
            "turn_mode": turn_mode,
            "counts": dict(counts),
            "split": {"method": "explicit", "validation_inputs": [str(path) for path in val_inputs]},
        }
        if human_identity is not None:
            report["human_semantic_audit"] = human_identity
        atomic_write_json(stage / "dialogue_quality_report.json", quality_diagnostics, pretty=True)
        atomic_write_json(stage / "preparation.json", report, pretty=True)
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-input", type=Path, action="append", required=True)
    parser.add_argument("--train-input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--human-semantic-audit", type=Path, help="human verdicts; flagged dialogues are excluded")
    parser.add_argument("--turn-mode", choices=("any", "single_turn", "multi_turn"), default="any")
    parser.add_argument("--source-format", choices=("auto", "lccc", "belle-multiturn"), default="auto")
    parser.add_argument(
        "--language-policy", choices=tuple(LANGUAGE_POLICIES), default="mixed-zh-en",
        help="Allow English, code and formulas in Chinese dialogues, or require Han in every field.",
    )
    args = parser.parse_args(argv)
    if any(not path.is_file() for path in args.train_input + args.val_input):
        parser.error("--input must be a file; repeat the flag for multiple files")
    print(json.dumps(prepare(
        args.train_input, args.output_dir, val_inputs=args.val_input, seed=args.seed,
        source_format=args.source_format, language_policy=args.language_policy, turn_mode=args.turn_mode,
        human_semantic_audit=args.human_semantic_audit,
    ), ensure_ascii=False))


if __name__ == "__main__":
    main()
