"""Read and normalize local SFT records during data preparation."""

import os
from pathlib import Path

from data.parquet_records import iter_records as iter_parquet_records
from data.raw_records import (
    JSON_WRAPPERS,
    STRUCTURED_SUFFIXES,
    decode_csv_fields,
    iter_structured_rows,
    unique_json_wrapper,
)
from nanochat.post_training import sft_records


def load_records(path):
    return [row for _, row in iter_records(path)]


def iter_records(path, *, exclude_path=None, allow_raw_parquet=False):
    path = os.fspath(path)
    if exclude_path is not None and Path(path).resolve() == exclude_path:
        return
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.lower().endswith(STRUCTURED_SUFFIXES):
                yield from iter_records(
                    os.path.join(path, name), exclude_path=exclude_path,
                    allow_raw_parquet=allow_raw_parquet,
                )
        return
    if path.lower().endswith(".parquet"):
        yield from iter_parquet_records(path, stage="sft", source=path, allow_raw=allow_raw_parquet)
        return
    if path.lower().endswith(".csv"):
        for source, row in iter_structured_rows(path):
            yield source, decode_csv_fields(
                row, (*sft_records.MESSAGE_LIST_KEYS, "sft_options"), source=source
            )
        return
    yield from iter_structured_rows(
        path, wrappers=JSON_WRAPPERS,
        select_wrapper=lambda row: _sft_json_wrapper(row, path),
    )


def _sft_json_wrapper(row, path):
    if sft_records.has_any_key(row, sft_records.MESSAGE_LIST_KEYS + sft_records.OUTPUT_KEYS):
        return None
    key = unique_json_wrapper(row, source=path)
    if key is not None:
        return key
    raise ValueError(f"JSON file must contain an SFT record, list, or data/train/examples/rows: {path}")
