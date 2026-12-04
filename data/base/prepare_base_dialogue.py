"""Clean multi-turn dialogue into text JSONL for BASE Parquet preparation."""

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import regex

from data.dialogue_formats import adapt_record
from nanochat.data_quality.data_safety import scan_text_safety
from nanochat.fingerprints import canonical_json_sha256, strict_json_loads
from nanochat.report_artifacts import atomic_write_json
from nanochat.text import normalize_nfc_whitespace_key, normalize_pretrain_text


RULE_VERSION = "nanochat.base_dialogue.v1"
ROLE_LABELS = {"system": "系统", "user": "用户", "assistant": "助手"}
HAN = regex.compile(r"\p{Script=Han}")
REPETITION = re.compile(r"(.)(?:\1){19,}")


def iter_records(path):
    if path.name.endswith((".jsonl", ".jsonl.gz")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as handle:
            for line_number, line in enumerate(handle, 1):
                location = {"file": str(path), "line": line_number}
                fingerprint = "sha256:" + hashlib.sha256(line).hexdigest()
                try:
                    raw = strict_json_loads(
                        line.removeprefix(b"\xef\xbb\xbf") if line_number == 1 else line,
                        source=location,
                    )
                except (ValueError, RecursionError):
                    yield location, fingerprint, None, "invalid_json"
                else:
                    yield location, fingerprint, raw, None
        return

    data = path.read_bytes()
    try:
        payload = strict_json_loads(data.removeprefix(b"\xef\xbb\xbf"), source=path)
    except (ValueError, RecursionError):
        yield {"file": str(path)}, "sha256:" + hashlib.sha256(data).hexdigest(), None, "invalid_json"
        return
    rows = payload if isinstance(payload, list) else [payload]
    if rows and all(isinstance(item, str) for item in rows):
        rows = [rows]
    for index, raw in enumerate(rows, 1):
        yield {"file": str(path), "record": index}, canonical_json_sha256(raw), raw, None


def clean_dialogue(raw, source_format):
    if isinstance(raw, list) and source_format == "auto":
        source_format = "lccc"
    if source_format == "auto" and isinstance(raw, dict):
        if "messages" not in raw and "instruction" in raw:
            source_format = "belle"
    try:
        raw = adapt_record(raw, source_format)
    except ValueError:
        raise ValueError("invalid_source_format") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("messages"), list):
        raise ValueError("invalid_structure")

    messages = []
    expected_role = "user"
    turns = []
    for index, message in enumerate(raw["messages"]):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("invalid_message")
        role = message.get("role")
        if message.get("tool_calls") or role == "tool":
            raise ValueError("unsupported_tool_dialogue")
        if not (index == 0 and role == "system"):
            if role != expected_role:
                raise ValueError("invalid_role_order")
            expected_role = "assistant" if role == "user" else "user"
        try:
            content = normalize_pretrain_text(message["content"])
        except ValueError:
            raise ValueError("invalid_text") from None
        if any(item.severity in {"high", "critical"} for item in scan_text_safety(content)):
            raise ValueError("high_risk_text")
        messages.append((role, content))
        if role == "assistant":
            turns.append((messages[-2][1], content))

    if expected_role != "user" or len(turns) < 2:
        raise ValueError("incomplete_multi_turn")
    if not any(HAN.search(text) for turn in turns for text in turn):
        raise ValueError("no_chinese_text")

    flags = []
    if len(set(turns)) < len(turns):
        flags.append("repeated_turn")
    if any(question.strip() == answer.strip() for question, answer in turns):
        flags.append("echoed_question")
    if any(REPETITION.search(content) for _, content in messages):
        flags.append("repeated_characters")

    text = "\n\n".join(f"{ROLE_LABELS[role]}：\n{content}" for role, content in messages)
    return text, normalize_nfc_whitespace_key(turns[0][0]), len(turns), flags


def write_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(inputs, output, *, source_format, val_ratio, seed):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    review_flags = Counter()
    with TemporaryDirectory(prefix=".base-dialogue-", dir=output.parent) as workspace:
        stage = Path(workspace) / "published"
        stage.mkdir()
        with closing(sqlite3.connect(Path(workspace) / "dialogue.sqlite")) as database:
            database.execute(
                "CREATE TABLE documents (digest TEXT PRIMARY KEY, group_id TEXT, row TEXT)"
            )
            with (stage / "rejected.jsonl").open("w", encoding="utf-8") as rejected:
                for path in inputs:
                    for location, fingerprint, raw, reason in iter_records(path):
                        counts["input"] += 1
                        provenance = {"source": location, "source_sha256": fingerprint}
                        if reason is None:
                            try:
                                text, first_prompt, turns, flags = clean_dialogue(raw, source_format)
                            except ValueError as exc:
                                reason = str(exc)
                            else:
                                digest = canonical_json_sha256(text)
                                group = canonical_json_sha256([seed, first_prompt])
                                row = {
                                    **provenance, "text": text, "dialogue_id": digest,
                                    "group_id": group, "turns": turns, "chars": len(text),
                                    "review_flags": flags,
                                }
                                inserted = database.execute(
                                    "INSERT INTO documents VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                                    (digest, group, json.dumps(row, ensure_ascii=False)),
                                )
                                if inserted.rowcount:
                                    review_flags.update(flags)
                                else:
                                    reason = "duplicate"
                        if reason is not None:
                            counts[reason] += 1
                            write_row(rejected, {
                                **provenance, "reason": reason, "rule_version": RULE_VERSION,
                            })

            groups = database.execute("SELECT COUNT(DISTINCT group_id) FROM documents").fetchone()[0]
            if not groups or (val_ratio > 0 and groups < 2):
                raise ValueError(f"too few valid dialogue groups to split: {groups}, counts={dict(counts)}")
            val_groups = min(groups - 1, max(1, round(groups * val_ratio))) if val_ratio else 0
            database.execute(
                "CREATE TEMP TABLE validation AS SELECT DISTINCT group_id FROM documents "
                "ORDER BY group_id LIMIT ?", (val_groups,),
            )
            with ExitStack() as stack:
                outputs = {
                    split: stack.enter_context((stage / f"{split}.jsonl").open("w", encoding="utf-8"))
                    for split in ("train", "val")
                }
                for row, is_validation in database.execute(
                    "SELECT row, group_id IN (SELECT group_id FROM validation) "
                    "FROM documents ORDER BY rowid"
                ):
                    split = "val" if is_validation else "train"
                    outputs[split].write(row + "\n")
                    counts[split] += 1

        report = {
            "schema": RULE_VERSION,
            "inputs": [str(path) for path in inputs],
            "source_format": source_format,
            "counts": dict(counts),
            "review_flags": dict(review_flags),
            "split": {
                "unit": "normalized_first_user_prompt", "seed": seed,
                "groups": groups, "validation_groups": val_groups, "requested_val_ratio": val_ratio,
            },
        }
        atomic_write_json(stage / "cleaning_report.json", report, pretty=True)
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="JSON, JSONL or JSONL.GZ")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-format", choices=("auto", "lccc", "belle"), default="auto")
    parser.add_argument("--val-ratio", type=float, default=0.01, help="fraction of dialogue groups for validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 0 <= args.val_ratio < 1:
        parser.error("--val-ratio must be in [0, 1)")
    inputs = [path.resolve() for path in args.input]
    for path in inputs:
        if not path.is_file() or not path.name.endswith((".json", ".jsonl", ".jsonl.gz")):
            parser.error(f"expected an existing JSON, JSONL or JSONL.GZ file: {path}")
    report = prepare(
        inputs, args.output_dir.absolute(), source_format=args.source_format,
        val_ratio=args.val_ratio, seed=args.seed,
    )
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
