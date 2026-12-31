"""Convert verified MiniMind Base or SFT JSONL to streaming nanochat Parquet."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
import json
from pathlib import Path
import sqlite3
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq

from data.parquet.quality import raw_hash, sample_identity, sha256_file
from data.review_candidates import Reject, convert, prompts
from data.session_identity import compact_hash
from nanochat.chat_protocol import chat_protocol_record, render_complete_supervised_prefix
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from nanochat.training_ops.quality_rules import configuration
from nanochat.training_routes.admission import SplitGuard, prompt_key
from scripts.convert_candidates import _publish, _rows
from scripts.fetch_training_corpora import PINS, SIZES
from scripts.prepare_downloads import adapt

BASE_FILES = {"pretrain_t2t_mini.jsonl", "pretrain_t2t.jsonl"}
SFT_FILES = {"sft_t2t_mini.jsonl", "sft_t2t.jsonl"}
SFT_KINDS = ("single_turn", "multi_turn", "reasoning", "tools", "reasoning_tools")
BASE_SCHEMA = pa.schema([("text", pa.string()), ("sample_id", pa.string())])
SFT_SCHEMA = pa.schema([("text", pa.string()), ("messages_json", pa.string()), ("sample_id", pa.string()),
                        ("source_file", pa.string()), ("source_position", pa.int64())])


def _without_empty_fields(row):
    turns = row.get("conversations")
    if not isinstance(turns, list):
        return row
    placeholders = {"reasoning_content", "tool_calls", "function_call", "tools"}
    clean = [
        {k: v for k, v in message.items() if not (k in placeholders and v in (None, "", "[]", []))}
        if isinstance(message, dict) else message
        for message in turns
    ]
    for message in clean:
        if (isinstance(message, dict) and message.get("role") == "system"
                and "tools" in message and message.get("content") is None):
            message["content"] = ""
    return {**row, "conversations": clean}


def _sft_record(row, tokenizer, context, quality):
    row = _without_empty_fields(row)
    kind, record = adapt(row, "sft")
    if kind in ("reasoning", "tools"):
        try:
            record = convert(row, kind, tokenizer, quality=quality,
                             max_seq_len=context, min_reasoning_chars=1, fit_for_training=True)
        except Reject as error:
            return kind, None, str(error)
        except ValueError:
            return kind, None, "invalid_conversation"
    elif record is None:
        return kind, None, "unsupported_schema"
    else:
        try:
            rendered = render_complete_supervised_prefix(
                tokenizer, record, context + 1, tokenizer.encode_special("<|assistant_end|>"),
            )
        except ValueError:
            return kind, None, "invalid_conversation"
        if rendered is None:
            return kind, None, "no_complete_reply_in_context"
        ids, mask, _, cropped = rendered
        record.update(task=kind, inputs=len(ids) - 1, supervised=sum(mask), cropped=cropped)
    if kind == "tools" and any(isinstance(turn["content"], list) for turn in record["messages"]):
        kind = "reasoning_tools"
    return kind, record, None


def _split_keys(record):
    # Match the training stage's exact, compact and transcript identities.
    guard = SplitGuard("distill", include_documents=True, session_isolation=True)
    keys = guard.check(record, True)
    for text in prompts(record):
        keys.update((("prompt", prompt_key(text)), ("compact_prompt", compact_hash(text))))
    return sorted(f"{kind}:{value.hex() if isinstance(value, bytes) else value}" for kind, value in keys)


def _assign_sft(db, keys, proposed, val_full):
    seen = {row[0] for key in keys for row in db.execute("SELECT split FROM prompts WHERE key = ?", (key,))}
    if len(seen) > 1:
        return None, "cross_split_identity"
    split = next(iter(seen), proposed)
    if split == "val" and val_full:
        return None, "validation_group_overflow"
    db.executemany("INSERT OR IGNORE INTO prompts VALUES (?, ?)", ((key, split) for key in keys))
    return split, None


def prepare(source, output, expected, *, tokenizer=None, context=768, seed=42,
            dev_permyriad=100, max_dev_rows=2048):
    is_sft = source.name in SFT_FILES
    if (source.name not in BASE_FILES | SFT_FILES or is_sft != (tokenizer is not None)
            or not 0 < dev_permyriad < 10000 or min(context, max_dev_rows) < 1):
        raise ValueError("Invalid MiniMind source, tokenizer, context or validation split settings")
    schema = SFT_SCHEMA if is_sft else BASE_SCHEMA
    quality = configuration({"near_method": "off", "reject": []})
    seen, rejected, coverage = Counter(), defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    with _publish(output, [(source, expected)]) as stage, ExitStack() as stack:
        db = stack.enter_context(closing(sqlite3.connect(stage.parent / "prompts.sqlite"))) if is_sft else None
        if db is not None:
            db.execute("CREATE TABLE prompts (key PRIMARY KEY, split TEXT NOT NULL) WITHOUT ROWID")
        writers = {}
        pending = {"train": [], "val": []}
        val_rows = 0
        per_kind_val_limit = max(1, max_dev_rows // len(SFT_KINDS))
        for number, _, row in _rows(source, expected):
            sample = dict(sample_id=sample_identity(expected, number))
            if is_sft:
                kind, record, reason = _sft_record(row, tokenizer, context, quality)
                seen[kind] += 1
                if record is None:
                    rejected[kind][reason] += 1
                    continue
                messages = record["messages"]
                keys = _split_keys(record)
                text = "\n".join(turn["content"] if isinstance(turn["content"], str)
                                 else "\n".join(part["text"] for part in turn["content"]) for turn in messages)
                sample.update(text=text, messages_json=json.dumps({"messages": messages, "task": kind},
                              ensure_ascii=False, separators=(",", ":")),
                              source_file=source.name, source_position=number)
            else:
                kind = "text"
                seen[kind] += 1
                text = row.get("text")
                if (not isinstance(text, str) or "\x00" in text
                        or not unicodedata.normalize("NFKC", text).strip()):
                    rejected[kind]["empty_or_invalid_text"] += 1
                    continue
                keys = [compact_hash(text)]
                sample["text"] = text
            # Prefer the question for placement, including when transcript keys differ.
            group = prompt_key(next(prompts(record))).hex() if is_sft else keys[0]
            bucket = int(raw_hash([seed, group]), 16) % 10000
            val_kind_rows = coverage.get("val", {}).get(kind, {}).get("rows", 0)
            val_full = is_sft and (val_rows >= max_dev_rows or val_kind_rows >= per_kind_val_limit)
            split = "val" if bucket < dev_permyriad and not val_full else "train"
            if is_sft:
                split, reason = _assign_sft(db, keys, split, val_full)
                if split is None:
                    rejected[kind][reason] += 1
                    continue
                val_rows += split == "val"
                coverage[split][kind].update(inputs=record["inputs"], supervised=record["supervised"],
                                             cropped_rows=bool(record.get("cropped")))
                if number % 4096 == 0:
                    db.commit()
            coverage[split][kind]["rows"] += 1
            if split not in writers:
                folder = stage / split
                folder.mkdir()
                writers[split] = stack.enter_context(pq.ParquetWriter(folder / "part-000.parquet", schema,
                                                                      compression="zstd"))
            pending[split].append(sample)
            if len(pending[split]) == 1024:
                writers[split].write_table(pa.Table.from_pylist(pending[split], schema=schema))
                pending[split].clear()
        if writers.keys() != pending.keys():
            raise ValueError("MiniMind conversion requires nonempty train and validation splits")
        for split, batch in pending.items():
            if batch:
                writers[split].write_table(pa.Table.from_pylist(batch, schema=schema))
        for writer in writers.values():
            writer.close()
        report = dict(source=source.name, source_sha256=expected, seed=seed, dev_permyriad=dev_permyriad,
                      max_dev_rows=max_dev_rows if is_sft else None, context=context if is_sft else None,
                      per_kind_val_limit=per_kind_val_limit if is_sft else None,
                      source_rows=seen, rejected=rejected, coverage=coverage,
                      files={p.relative_to(stage).as_posix(): sha256_file(p) for p in sorted(stage.rglob("*.parquet"))})
        if is_sft:
            report.update(tokenizer_sha256=tokenizer_sha256(tokenizer), chat_protocol=chat_protocol_record(),
                          vocab_size=tokenizer.get_vocab_size())
        (stage / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--context", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-permyriad", type=int, default=100)
    parser.add_argument("--max-dev-rows", type=int, default=2048)
    args = parser.parse_args()
    name = args.source.name
    if name not in BASE_FILES | SFT_FILES or args.source.stat().st_size != SIZES[name]:
        parser.error("The input must match an official MiniMind Base or SFT file and size")
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir) if args.tokenizer_dir else None
    print(json.dumps(prepare(args.source, args.output, PINS[name], tokenizer=tokenizer, context=args.context,
                             seed=args.seed, dev_permyriad=args.dev_permyriad, max_dev_rows=args.max_dev_rows),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
