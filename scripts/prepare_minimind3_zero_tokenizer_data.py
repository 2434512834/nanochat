"""Convert MiniMind-3 Zero JSONL to a shared tokenizer-training Parquet schema."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.parquet.quality import raw_hash
from scripts.convert_candidates import _publish, _rows
from scripts.fetch_training_corpora import PINS, resolve_minimind_training_sources


SCHEMA = pa.schema([
    ("text", pa.string()), ("source_id", pa.string()), ("source_position", pa.int64()),
    ("messages_json", pa.string()),
])


def normalize(row, source_id):
    if source_id == "pretrain":
        text = row.get("text")
        return (text, text, None) if isinstance(text, str) else ("", "", None)
    turns = row.get("conversations")
    if not isinstance(turns, list) or any(not isinstance(turn, dict) for turn in turns):
        return "", "", None
    messages = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    fields = []
    for turn in turns:
        for field in ("content", "reasoning_content", "tool_calls"):
            value = turn.get(field)
            if value:
                fields.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
    prompt = next((turn.get("content") for turn in turns if turn.get("role") == "user"), None)
    return "\n".join(fields), prompt or messages, messages


def convert(root, output):
    sources = resolve_minimind_training_sources(root, "minimind-mini")
    inputs = [(path, PINS[path.name]) for path in sources.values()]
    counts = {}
    with _publish(output, inputs) as stage:
        for key, path in sources.items():
            source_id = "pretrain" if key == "base" else key
            counts[source_id] = dict(train=0, val=0, skipped=0)
            print(f"Converting {path.name}", flush=True)
            with ExitStack() as stack:
                writers, batches = {}, {"train": [], "val": []}
                for position, _, row in _rows(path, PINS[path.name]):
                    text, group, messages = normalize(row, source_id)
                    if not text.strip() or "\0" in text:
                        counts[source_id]["skipped"] += 1
                        continue
                    split = "val" if int(raw_hash([42, group]), 16) % 100 == 0 else "train"
                    if split not in writers:
                        folder = stage / split
                        folder.mkdir(exist_ok=True)
                        writers[split] = stack.enter_context(
                            pq.ParquetWriter(folder / f"{source_id}.parquet", SCHEMA, compression="zstd")
                        )
                    batch = batches[split]
                    batch.append(dict(text=text, source_id=source_id, source_position=position,
                                      messages_json=messages))
                    counts[source_id][split] += 1
                    if len(batch) == 1024:
                        writers[split].write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                        batch.clear()
                for split, batch in batches.items():
                    if not counts[source_id][split]:
                        raise ValueError(f"{source_id} has no {split} rows")
                    if batch:
                        writers[split].write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            print(source_id, counts[source_id], flush=True)
        (stage / "conversion.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.root, args.output)


if __name__ == "__main__":
    main()
