"""Clean raw multi-turn SFT data and publish disjoint training and validation files."""

import argparse
import gzip
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import regex
from opencc import OpenCC
from xlsxwriter import Workbook

from nanochat.data_quality.data_safety import scan_text_safety
from nanochat.fingerprints import canonical_json_sha256, strict_json_loads
from nanochat.report_artifacts import atomic_write_json
from nanochat.text import semantic_text_key
from tasks.local_sft import iter_records, normalize_record
from tasks.sft.sft_audit import supervised_contexts

BELLE_TURN = re.compile(r"^(Human|Assistant):", re.MULTILINE)
HAN = regex.compile(r"\p{Script=Han}")
NON_HAN_LETTER = regex.compile(r"[\p{Alphabetic}--\p{Script=Han}]", regex.VERSION1)
EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_CELL_BYTES = 32_767 * 2
REVIEW_HEADERS = ("对话 ID", "数据集划分", "轮次", "角色", "正文", "推理内容",
                  "人工审核", "标注备注", "原始来源")
REVIEW_ROLES = {"system": "系统", "user": "用户", "assistant": "助手"}


def dialogue_language_rejection(messages, simplified):
    for message in messages:
        for field in ("content", "reasoning_content"):
            text = message.get(field, "")
            if field == "reasoning_content" and not text.strip():
                continue
            if NON_HAN_LETTER.search(text):
                return "non_chinese_letter"
            if not HAN.search(text):
                return "no_han_text"
            if simplified.convert(text) != text:
                return "traditional_chinese"
    return None


def adapt_record(raw, source_format):
    if source_format == "auto":
        return raw
    if source_format == "lccc":
        if not isinstance(raw, list) or any(not isinstance(text, str) for text in raw):
            raise ValueError("LCCC record must be an array of alternating utterance strings")
        return {"messages": [
            {"role": "user" if index % 2 == 0 else "assistant", "content": text}
            for index, text in enumerate(raw)
        ]}

    if not isinstance(raw, dict) or raw.get("input") not in (None, ""):
        raise ValueError("BELLE multi-turn records require an empty input field")
    instruction, output = raw.get("instruction"), raw.get("output")
    if not isinstance(instruction, str) or not isinstance(output, str) or not output.strip():
        raise ValueError("BELLE multi-turn records require instruction and output text")
    instruction = instruction.replace("\r\n", "\n").replace("\r", "\n")
    markers = list(BELLE_TURN.finditer(instruction))
    if not markers or instruction[:markers[0].start()].strip():
        raise ValueError("BELLE instruction must start with a role marker")
    messages = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() - 1 if index + 1 < len(markers) else len(instruction)
        messages.append({
            "role": "user" if marker[1] == "Human" else "assistant",
            "content": instruction[marker.end():end].removeprefix(" "),
        })
    if messages[-1]["role"] == "assistant":
        messages[-1]["content"] += output
    else:
        messages.append({"role": "assistant", "content": output})
    return {"messages": messages}


def iter_raw(path):
    if path.name.endswith((".jsonl", ".jsonl.gz")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as handle:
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
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as parquet:
            if (parquet.schema_arrow.metadata or {}).get(b"nanochat.record_schema") is None:
                number = 0
                for batch in parquet.iter_batches(batch_size=1024):
                    for row in batch.to_pylist():
                        number += 1
                        yield f"{path}:{number}", row, None
                return
        yield from ((source, row, None) for source, row in iter_records(path))
    else:
        yield from ((source, row, None) for source, row in iter_records(path))


def normalize_dialogue(raw, source_format, source, counts):
    raw = adapt_record(raw, source_format)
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
    condition = "IN" if validation else "NOT IN"
    query = (
        "SELECT digest, source, record FROM records WHERE group_id "
        f"{condition} (SELECT group_id FROM validation) ORDER BY seq"
    )
    label = "验证集" if validation else "训练集"
    sheet = None
    sheet_number = 0
    next_row = EXCEL_MAX_ROWS
    with (stage / f"{split}.jsonl").open("w", encoding="utf-8") as destination:
        for digest, source, record in database.execute(query):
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


def prepare(inputs, output, *, val_fraction, seed, source_format="auto"):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(excel_truncated_turns=0)
    simplified = OpenCC("t2s.json")
    with TemporaryDirectory(prefix=".dialogue-", dir=output.parent) as workspace:
        stage = Path(workspace) / "published"
        stage.mkdir()
        with closing(sqlite3.connect(Path(workspace) / "split.sqlite")) as database:
            database.execute(
                "CREATE TABLE records (seq INTEGER PRIMARY KEY, digest TEXT UNIQUE, "
                "group_id TEXT, source TEXT, record TEXT)"
            )
            database.execute(
                "CREATE TABLE targets (context TEXT, answer TEXT, record_id INTEGER)"
            )
            with (stage / "rejected.jsonl").open("w", encoding="utf-8") as rejected:
                for path in inputs:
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
                                if len(users) < 2:
                                    reason = "single_turn"
                                elif (language_reason := dialogue_language_rejection(
                                    messages, simplified
                                )) is not None:
                                    reason = language_reason
                                elif any(
                                    finding.severity in {"high", "critical"}
                                    for message in messages
                                    for field in ("content", "reasoning_content")
                                    for finding in scan_text_safety(message.get(field, ""))
                                ):
                                    reason = "high_risk_text"
                                else:
                                    digest = canonical_json_sha256(messages)
                                    group_id = canonical_json_sha256(
                                        [seed, semantic_text_key(users[0])]
                                    )
                                    inserted = database.execute(
                                        "INSERT INTO records (digest, group_id, source, record) "
                                        "VALUES (?, ?, ?, ?) ON CONFLICT(digest) DO NOTHING",
                                        (digest, group_id, source, json.dumps(row, ensure_ascii=False)),
                                    )
                                    if inserted.rowcount == 0:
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

            groups = database.execute("SELECT COUNT(DISTINCT group_id) FROM records").fetchone()[0]
            if groups < 2:
                raise ValueError(
                    f"need at least two distinct first-user prompts after cleaning; "
                    f"kept_groups={groups}, counts={dict(counts)}"
                )
            validation_groups = min(groups - 1, max(1, round(groups * val_fraction)))
            database.execute(
                "CREATE TEMP TABLE validation AS SELECT DISTINCT group_id FROM records "
                "ORDER BY group_id LIMIT ?", (validation_groups,),
            )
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
        report = {
            "schema": "nanochat.dialogue_sft_preparation.v1",
            "inputs": [str(path.resolve()) for path in inputs],
            "source_format": source_format,
            "language_policy": "simplified_chinese_only_v1",
            "counts": dict(counts),
            "split": {
                "unit": "normalized_first_user_prompt", "seed": seed,
                "requested_val_fraction": val_fraction, "groups": groups,
                "validation_groups": validation_groups,
            },
        }
        atomic_write_json(stage / "preparation.json", report, pretty=True)
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-format", choices=("auto", "lccc", "belle-multiturn"), default="auto")
    args = parser.parse_args(argv)
    if not math.isfinite(args.val_fraction) or not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between zero and one")
    if any(not path.is_file() for path in args.input):
        parser.error("--input must be a file; repeat the flag for multiple files")
    print(json.dumps(prepare(
        args.input, args.output_dir, val_fraction=args.val_fraction, seed=args.seed,
        source_format=args.source_format,
    ), ensure_ascii=False))


if __name__ == "__main__":
    main()
