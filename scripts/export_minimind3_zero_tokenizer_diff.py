"""Compare every Zero Parquet row against the pinned MiniMind tokenizer in Excel."""

import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from data.parquet.quality import sha256_file
from nanochat.tokenizer import RustBPETokenizer
from scripts.minimind_eval import BASELINE_FILES


HEADERS = ("JSONL 行号", "首处分歧 Token 序号", "UTF-8 字节位置", "原文片段",
           "本地 Token 数", "官方 Token 数", "本地分词片段", "官方分词片段")
INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
SHEET_ROWS = 1_048_575  # Excel row limit, less the column header.


def official_token_bytes(path, official):
    """Invert the ByteLevel alphabet while preserving literal added tokens."""
    spec = json.loads(path.read_text(encoding="utf8"))
    added = {token["id"] for token in spec["added_tokens"]}
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    direct_set = set(direct)
    alphabet = {chr(byte): byte for byte in direct}
    alphabet.update({chr(256 + index): byte for index, byte in
                     enumerate(byte for byte in range(256) if byte not in direct_set)})
    return {
        index: token.encode("utf8") if index in added else bytes(alphabet[char] for char in token)
        for token, index in official.get_vocab().items()
    }


def new_sheet(book, name, headers, widths):
    sheet = book.create_sheet(name)
    sheet.freeze_panes = "B2"
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    cells = []
    for label in headers:
        cell = WriteOnlyCell(sheet, label)
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="174A65")
        cells.append(cell)
    sheet.append(cells)
    return sheet


def write_row(sheet, values):
    cells = []
    for value in values:
        if isinstance(value, str):
            value = INVALID_XML.sub(lambda match: f"\\u{ord(match[0]):04x}", value)
            cell = WriteOnlyCell(sheet, value)
            cell.data_type = "s"
            cells.append(cell)
        else:
            cells.append(value)
    sheet.append(cells)


def token_excerpt(ids, pieces, index):
    return json.dumps([pieces[token].decode("utf8", errors="backslashreplace")
                       for token in ids[max(0, index - 2):index + 6]], ensure_ascii=False)


def export(corpus, tokenizer_dir, official_path, output):
    if output.exists():
        raise FileExistsError(output)
    if sha256_file(official_path) != BASELINE_FILES["tokenizer.json"]:
        raise ValueError("MiniMind tokenizer differs from the pinned official release")
    native = RustBPETokenizer.from_directory(tokenizer_dir)
    official = Tokenizer.from_file(str(official_path))
    vocab_size = official.get_vocab_size()
    if native.get_vocab_size() != vocab_size:
        raise ValueError(f"Expected native vocabulary to match the pinned official size of {vocab_size}")
    native_bytes = {index: native.decode_single_token_bytes(index) for index in range(vocab_size)}
    reference_bytes = official_token_bytes(official_path, official)
    native_ids = {value: index for index, value in native_bytes.items()}
    comparable = {index: native_ids.get(value, -1) for index, value in reference_bytes.items()}

    book = Workbook(write_only=True)
    summary = new_sheet(book, "汇总", ("语料", "分区", "比较行数", "分词不同", "分词相同"),
                        (18, 12, 16, 16, 16))
    for source in ("pretrain", "sft"):
        for split in ("train", "val"):
            path = corpus / split / f"{source}.parquet"
            name = f"{source}-{split}"
            sheet = None
            counts = Counter()
            with pq.ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(batch_size=256, columns=["text", "source_position"]):
                    texts, positions = (column.to_pylist() for column in batch.columns)
                    local = native.encode(texts, num_threads=4)
                    baseline = official.encode_batch(texts, add_special_tokens=False)
                    for text, position, ours, other in zip(texts, positions, local, baseline, strict=True):
                        theirs = other.ids
                        mapped = [comparable[token] for token in theirs]
                        counts["rows"] += 1
                        if counts["rows"] % 100_000 == 0:
                            print(f"{name}: compared {counts['rows']:,} rows", flush=True)
                        if ours == mapped:
                            continue
                        diff = next(index for index, pair in enumerate(zip_longest(ours, mapped))
                                    if pair[0] != pair[1])
                        offset = sum(len(native_bytes[token]) for token in ours[:diff])
                        raw = text.encode("utf8")
                        excerpt = raw[max(0, offset - 72):offset + 288].decode("utf8", errors="replace")
                        if counts["different"] % SHEET_ROWS == 0:
                            ordinal = counts["different"] // SHEET_ROWS + 1
                            sheet = new_sheet(book, f"{name}-{ordinal}", HEADERS,
                                              (14, 23, 20, 64, 16, 16, 48, 48))
                        write_row(sheet, (position, diff + 1, offset, excerpt, len(ours), len(theirs),
                                          token_excerpt(ours, native_bytes, diff),
                                          token_excerpt(theirs, reference_bytes, diff)))
                        counts["different"] += 1
            write_row(summary, (source, split, counts["rows"], counts["different"],
                                counts["rows"] - counts["different"]))
            print(name, dict(counts), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / output.name
        book.save(staging)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--official-tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.corpus, args.tokenizer_dir, args.official_tokenizer, args.output)


if __name__ == "__main__":
    main()
