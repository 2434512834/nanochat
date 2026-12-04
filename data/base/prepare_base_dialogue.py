"""Clean multi-turn dialogue into text JSONL for BASE Parquet preparation."""

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import regex
from opencc import OpenCC

from data.dialogue_formats import adapt_record
from nanochat.data_quality.data_safety import scan_text_safety
from nanochat.fingerprints import canonical_json_sha256, strict_json_loads
from nanochat.report_artifacts import atomic_write_json
from nanochat.text import normalize_nfc_whitespace_key, normalize_pretrain_text


RULE_VERSION = "nanochat.base_dialogue.v2"
ROLE_LABELS = {"system": "系统", "user": "用户", "assistant": "助手"}
HAN = regex.compile(r"\p{Script=Han}")
KANA = regex.compile(r"[\p{Script=Hiragana}\p{Script=Katakana}]")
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


def clean_dialogue(raw, source_format, *, simplified, review_message_chars=4096):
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
    for index, message in enumerate(raw["messages"]):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("invalid_message")
        role = message.get("role")
        if message.get("tool_calls") or role == "tool":
            raise ValueError("unsupported_tool_dialogue")
        if role not in ("user", "assistant") and not (index == 0 and role == "system"):
            raise ValueError("invalid_role_order")
        try:
            content = normalize_pretrain_text(message["content"])
        except ValueError:
            raise ValueError("invalid_text") from None
        if any(item.severity in {"high", "critical"} for item in scan_text_safety(content)):
            raise ValueError("high_risk_text")
        if simplified.convert(content) != content:
            raise ValueError("traditional_or_mixed_chinese")
        if KANA.search(content):
            raise ValueError("japanese_kana")
        messages.append((role, content))

    # Count adjacent messages of the same role as one block for validation.
    # Rendering still emits each original message separately.
    blocks = [
        (role, tuple(text for _, text in block))
        for role, block in groupby(messages, key=lambda message: message[0])
        if role != "system"
    ]
    if blocks and blocks[0][0] != "user":
        raise ValueError("invalid_role_order")
    if len(blocks) < 4 or len(blocks) % 2:
        raise ValueError("incomplete_multi_turn")
    if not any(HAN.search(text) for _, block in blocks for text in block):
        raise ValueError("no_chinese_text")

    turns = [(question, answer) for (_, question), (_, answer) in zip(blocks[::2], blocks[1::2])]
    turn_keys = [
        tuple(normalize_nfc_whitespace_key("\n".join(block)) for block in turn)
        for turn in turns
    ]
    flags = []
    if len(set(turn_keys)) < len(turn_keys):
        flags.append("repeated_turn")
    if any(question == answer for question, answer in turn_keys):
        flags.append("echoed_question")
    if any(REPETITION.search(content) for _, content in messages):
        flags.append("repeated_characters")
    max_message_chars = max(len(content) for _, content in messages)
    if max_message_chars > review_message_chars:
        flags.append("long_message")

    text = "\n\n".join(f"{ROLE_LABELS[role]}：\n{content}" for role, content in messages)
    first_prompt = turn_keys[0][0]
    group_prompt = first_prompt.rstrip(" 。！!？?") or first_prompt
    return text, group_prompt, len(turns), max_message_chars, flags


def write_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(inputs, output, *, source_format, val_ratio, seed, review_message_chars=4096):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    review_flags = Counter()
    simplified = OpenCC("t2s.json")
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
                                text, first_prompt, turns, max_message_chars, flags = clean_dialogue(
                                    raw, source_format, simplified=simplified,
                                    review_message_chars=review_message_chars,
                                )
                            except ValueError as exc:
                                reason = str(exc)
                            else:
                                digest = canonical_json_sha256(text)
                                group = canonical_json_sha256([seed, first_prompt])
                                row = {
                                    **provenance, "text": text, "dialogue_id": digest,
                                    "group_id": group, "turns": turns, "chars": len(text),
                                    "max_message_chars": max_message_chars,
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
                review = stack.enter_context((stage / "review.jsonl").open("w", encoding="utf-8"))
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
                    document = json.loads(row)
                    if document["review_flags"]:
                        counts["review"] += 1
                        write_row(review, {**document, "split": split, "rule_version": RULE_VERSION})

        report = {
            "schema": RULE_VERSION,
            "inputs": [str(path) for path in inputs],
            "source_format": source_format,
            "language_policy": "han_required_opencc_t2s_unchanged_no_kana",
            "review_message_chars": review_message_chars,
            "counts": dict(counts),
            "review_flags": dict(review_flags),
            "split": {
                "unit": "normalized_first_user_block_without_terminal_punctuation", "seed": seed,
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
    parser.add_argument("--review-message-chars", type=int, default=4096)
    args = parser.parse_args(argv)
    if not 0 <= args.val_ratio < 1:
        parser.error("--val-ratio must be in [0, 1)")
    if args.review_message_chars <= 0:
        parser.error("--review-message-chars must be positive")
    inputs = [path.resolve() for path in args.input]
    for path in inputs:
        if not path.is_file() or not path.name.endswith((".json", ".jsonl", ".jsonl.gz")):
            parser.error(f"expected an existing JSON, JSONL or JSONL.GZ file: {path}")
    report = prepare(
        inputs, args.output_dir.absolute(), source_format=args.source_format,
        val_ratio=args.val_ratio, seed=args.seed, review_message_chars=args.review_message_chars,
    )
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
