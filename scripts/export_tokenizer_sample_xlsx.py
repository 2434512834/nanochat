"""Report MiniMind tokenizer differences on the first 500 rows of each Zero corpus."""

import argparse
from heapq import merge
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from data.parquet.quality import sha256_file
from nanochat.tokenizer import RustBPETokenizer
from scripts.export_minimind3_zero_tokenizer_diff import (
    HEADERS, new_sheet, official_token_bytes, token_excerpt, write_row,
)
from scripts.minimind_eval import BASELINE_FILES


MAX_BYTES = 10_000_000
ROWS_PER_SOURCE = 500


def parquet_rows(path):
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=128, columns=["source_position", "text"]):
            yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)


def export_sample(corpus, tokenizer_dir, official_path, output):
    if sha256_file(official_path) != BASELINE_FILES["tokenizer.json"]:
        raise ValueError("Expected the pinned MiniMind-3 official tokenizer")
    native = RustBPETokenizer.from_directory(tokenizer_dir)
    official = Tokenizer.from_file(str(official_path))
    local_bytes = {i: native.decode_single_token_bytes(i) for i in range(native.get_vocab_size())}
    reference_bytes = official_token_bytes(official_path, official)
    results, summary = [], []
    for source in ("pretrain", "sft"):
        rows = merge(*(parquet_rows(corpus / split / f"{source}.parquet") for split in ("train", "val")),
                     key=lambda row: row[0])
        checked = different = 0
        for line, raw in islice(rows, ROWS_PER_SOURCE):
            checked += 1
            ours = native.encode(raw)
            theirs = official.encode(raw, add_special_tokens=False).ids
            left = [local_bytes[i] for i in ours]
            right = [reference_bytes[i] for i in theirs]
            if left == right:
                continue
            different += 1
            index = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                         min(len(left), len(right)))
            offset = sum(map(len, left[:index]))
            excerpt = raw.encode("utf-8")[max(0, offset - 72):offset + 288].decode("utf-8", "replace")
            results.append((source, line, index + 1, offset, excerpt, len(ours), len(theirs),
                            token_excerpt(ours, local_bytes, index),
                            token_excerpt(theirs, reference_bytes, index)))
        if checked != ROWS_PER_SOURCE:
            raise ValueError(f"{source}: expected {ROWS_PER_SOURCE} rows, found {checked}")
        summary.append((source, checked, different, checked - different))

    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()

        def save(rows):
            nonlocal count
            path = stage / f"tokenizer_diff_part{count + 1:02d}.xlsx"
            book = Workbook(write_only=True)
            totals = new_sheet(book, "汇总", ("语料", "检查行数", "分词不同", "分词相同"), (18, 16, 16, 16))
            for row in summary:
                write_row(totals, row)
            detail = new_sheet(book, "差异", ("语料", *HEADERS[:-2], "NanoChat分词器", "MiniMind分词器"),
                               (15, 15, 22, 20, 58, 15, 15, 42, 42))
            for row in rows:
                write_row(detail, row)
            book.save(path)
            if path.stat().st_size >= MAX_BYTES:
                path.unlink()
                mid = len(rows) // 2
                if not mid:
                    raise ValueError("A single difference row exceeds the Excel size limit")
                save(rows[:mid])
                save(rows[mid:])
            else:
                count += 1

        save(results)
        stage.rename(output)
    print(json.dumps({"workbooks": count, "output": str(output), "summary": summary}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "tokenizer-dir", "official-tokenizer", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    export_sample(args.corpus, args.tokenizer_dir, args.official_tokenizer, args.output)


if __name__ == "__main__":
    main()
