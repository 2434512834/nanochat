"""Stream accepted LCCC Parquet splits and record exact text and turn statistics."""

import argparse
from array import array
import json
from pathlib import Path

import pyarrow.parquet as pq


def _quantile(sorted_values, percent):
    if not sorted_values:
        return None
    return sorted_values[((len(sorted_values) - 1) * percent + 99) // 100]


def scan_split(dataset, shards):
    lengths = array("I")
    result = {
        "rows": 0, "characters": 0, "utf8_bytes": 0, "total_turns": 0,
        "single_turn_rows": 0, "multi_turn_rows": 0,
        "empty_text_rows": 0, "whitespace_only_rows": 0,
        "invalid_text_rows": 0, "invalid_turn_rows": 0,
    }
    for name in shards:
        file = pq.ParquetFile(dataset / name)
        if not {"text", "turns"}.issubset(file.schema_arrow.names):
            raise ValueError(f"Missing text or turns: {name}")
        for batch in file.iter_batches(batch_size=8192, columns=["text", "turns"]):
            texts = batch.column(0).to_pylist()
            turns = batch.column(1).to_pylist()
            for text, row_turns in zip(texts, turns):
                result["rows"] += 1
                if not isinstance(text, str):
                    result["invalid_text_rows"] += 1
                    continue
                length = len(text)
                if length > 0xFFFFFFFF:
                    raise ValueError("Text length exceeds statistics counter capacity")
                lengths.append(length)
                result["characters"] += length
                result["utf8_bytes"] += len(text.encode("utf-8"))
                result["empty_text_rows"] += length == 0
                result["whitespace_only_rows"] += not text.strip()
                if not isinstance(row_turns, list) or not all(isinstance(turn, str) for turn in row_turns):
                    result["invalid_turn_rows"] += 1
                    continue
                count = len(row_turns)
                result["total_turns"] += count
                result["single_turn_rows"] += count == 1
                result["multi_turn_rows"] += count > 1
    lengths = sorted(lengths)
    result["text_length_characters"] = {
        "p50": _quantile(lengths, 50),
        "p90": _quantile(lengths, 90),
        "p95": _quantile(lengths, 95),
        "p99": _quantile(lengths, 99),
        "maximum": lengths[-1] if lengths else None,
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    manifest = json.loads((args.dataset_path / "manifest.json").read_text(encoding="utf-8"))
    report = {"scope": "accepted derived Parquet rows, after conversion and isolation",
              "manifest_source_fingerprint": manifest["source_fingerprint"], "splits": {}}
    for split in ("train", "val", "test"):
        info = manifest["splits"][split]
        result = scan_split(args.dataset_path, info["shards"])
        if result["rows"] != info["rows"]:
            raise ValueError(f"{split}: row count differs from manifest")
        report["splits"][split] = result
        print(f"{split}: {result['rows']} rows", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
