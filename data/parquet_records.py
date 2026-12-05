"""Storage contracts and atomic Parquet I/O for local SFT and RLVR records."""

import json
import os
import tempfile
from itertools import islice
from pathlib import Path

from data.raw_records import iter_parquet_rows
from nanochat.fingerprints import strict_json_loads
from nanochat.report_artifacts import validate_output_target


def record_schema(stage, *, legacy=False):
    import pyarrow as pa

    text = pa.string()
    if stage == "sft":
        message = pa.struct(
            [
                pa.field("role", text, nullable=False),
                pa.field("content", text, nullable=False),
                pa.field("reasoning_content", text),
            ]
        )
        fields = [
            pa.field("messages", pa.list_(pa.field("element", message)), nullable=False),
            pa.field("sft_options", text),
        ]
        if not legacy:
            fields.append(pa.field("metadata", text))
    elif stage == "rl":
        fields = [
            pa.field(name, text, nullable=False)
            for name in ("id", "domain", "prompt", "system", "target", "verifier", "process_checks", "metadata")
        ]
    else:
        raise ValueError(f"unsupported Parquet record stage: {stage}")
    version = 2 if stage == "sft" and not legacy else 1
    return pa.schema(fields, metadata={b"nanochat.record_schema": f"{stage}.v{version}".encode()})


def _json_fields(stage):
    return ("sft_options", "metadata") if stage == "sft" else ("verifier", "process_checks", "metadata")


def _encode_row(row, fields):
    encoded = dict(row)
    for key in fields:
        if key in encoded:
            encoded[key] = json.dumps(encoded[key], ensure_ascii=False, allow_nan=False, sort_keys=True)
    return encoded


def write_records(path, rows, *, stage, overwrite=False):
    """Write normalized records in bounded batches and publish a complete file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = validate_output_target(path, overwrite=overwrite)
    if path.suffix != ".parquet":
        raise ValueError("output must end in .parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = record_schema(stage)
    fields = _json_fields(stage)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temporary = Path(name)
    count = 0
    rows = iter(rows)
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            while batch := list(islice(rows, 1024)):
                table = pa.Table.from_pylist([_encode_row(row, fields) for row in batch], schema)
                writer.write_table(table)
                count += len(batch)
        if not count:
            raise ValueError("no records to convert")
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def iter_records(file, *, stage, source, allow_raw=False):
    """Read the stage's versioned schema and restore optional or JSON fields."""
    import pyarrow.parquet as pq

    fields = _json_fields(stage)
    with pq.ParquetFile(file) as parquet:
        actual = parquet.schema_arrow
        expected = record_schema(stage)
        version = (actual.metadata or {}).get(b"nanochat.record_schema")
        if allow_raw and version is None:
            for row_number, row in enumerate(iter_parquet_rows(parquet), 1):
                yield f"{source}:{row_number}", row
            return
        if stage == "sft" and version == b"sft.v1":
            expected = record_schema(stage, legacy=True)
        if not actual.equals(expected) or version != expected.metadata[b"nanochat.record_schema"]:
            expected_version = expected.metadata[b"nanochat.record_schema"].decode()
            raise ValueError(f"{source}: expected {expected_version} Parquet records")
        for row_number, row in enumerate(iter_parquet_rows(parquet), 1):
            location = f"{source}:{row_number}"
            for key in fields:
                value = row.pop(key, None)
                if value is None and stage == "sft":
                    continue
                if value is None:
                    raise ValueError(f"{location}: missing {key}")
                row[key] = strict_json_loads(value, source=f"{location}: {key}")
            if stage == "sft" and isinstance(row["messages"], list):
                for message in row["messages"]:
                    if isinstance(message, dict) and message.get("reasoning_content") is None:
                        message.pop("reasoning_content", None)
            yield location, row
