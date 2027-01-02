"""Normalize local datasets into JSONL and optionally build audited Parquet splits."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from decimal import Decimal
from decimal import Decimal
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.adapters import minimind
from data.dataset_reader import detect_format, iter_raw_records
from data.manifest import file_info, write_manifest
from data.parquet.quality import normalized_hash, raw_hash, sample_identity, sha256_file
from data.text_fields import join_text_fields, text_fields
from data.text_signals import has_visible_text
from nanochat.training_ops.quality import _serialized, audit_sources
from nanochat.training_ops.quality_rules import content, invalid_value
from nanochat.training_routes.admission import prompt_key


ADAPTERS = {"minimind-pretrain": minimind.pretrain, "minimind-sft": minimind.sft}
SPLITS = ("train", "val", "test")
ROLES = {"system", "developer", "user", "assistant", "tool", "function"}


@contextmanager
def publish_directory(output):
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as tmp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage = Path(tmp) / "publish"
        stage.mkdir()
        yield stage
        stage.rename(output)


def write_row(stream, row):
    stream.write(_serialized(row) + "\n")


def text_or_messages(raw, options, fields):
    if isinstance(raw, dict):
        if not {"text_field", "text_columns"}.intersection(options) and "messages" in raw:
            return {key: raw[key] for key in ("messages", "metadata") if key in raw}
        return {"text": join_text_fields(raw, fields)}
    return {"text": raw}


def validate_payload(row):
    if issue := invalid_value(row):
        raise ValueError(issue)
    if "text" in row:
        if not isinstance(row["text"], str) or not has_visible_text(row["text"]):
            raise ValueError("Expected nonempty text")
        return
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages list")
    for message in messages:
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or message["role"] not in ROLES):
            raise ValueError("Expected a message with a supported role")
        value = message.get("content")
        if not isinstance(value, (str, list)) and not (value is None and message.get("tool_calls")):
            raise ValueError("Expected message content or a tool call")


def normalize(source, output, *, dataset, adapter="generic", options=None):
    """Write normalized.jsonl, errors.jsonl and a byte-bound provenance manifest."""
    source = Path(source).resolve(strict=True)
    if not source.is_file() or not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Expected one source file and a nonempty dataset name")
    options = dict(options or {})
    source_format = detect_format(source, options.get("format"))
    fields = text_fields(options)
    mapper = None if adapter == "generic" else ADAPTERS.get(adapter)
    if adapter != "generic" and mapper is None:
        raise ValueError(f"Unknown adapter: {adapter}")
    original = file_info(source)
    source_id = raw_hash([dataset, original["sha256"]])
    counts = {"converted": 0, "errors": 0, "source_errors": 0}
    with publish_directory(output) as stage:
        normalized, errors = (stage / name for name in ("normalized.jsonl", "errors.jsonl"))
        with normalized.open("x", encoding="utf-8") as accepted, errors.open("x", encoding="utf-8") as rejected:
            with closing(iter_raw_records(source, options)) as records:
                for record in records:
                    origin = {"source_file": str(source), "source_position": record.position,
                              "source_id": source_id, "dataset_name": dataset}
                    try:
                        if record.error:
                            raise ValueError(record.error)
                        raw = record.raw
                        if source_format == "txt" and options.get("text_mode", "line") == "line":
                            raw = raw.rstrip("\r\n")
                        payload = mapper(raw) if mapper else text_or_messages(raw, options, fields)
                        validate_payload(payload)
                        write_row(accepted, {**origin, **payload,
                                            "sample_id": sample_identity(source_id, record.position)})
                    except (ValueError, RecursionError) as exc:
                        write_row(rejected, {**origin, "error": str(exc), "fatal": record.fatal})
                        counts["errors"] += 1
                        counts["source_errors"] += int(record.fatal)
                    else:
                        counts["converted"] += 1
        if file_info(source) != original:
            raise ValueError(f"Source changed while reading: {source}")
        report = {"version": 1, "dataset": dataset, "source_id": source_id, "adapter": adapter,
                  "format": source_format, "reader": options, "source": original, "counts": counts,
                  "outputs": {path.name: file_info(path, name=path.name) for path in (normalized, errors)}}
        write_manifest(stage / "manifest.json", report)
    return report


def split_cleaned(source, output, *, ratios, seed):
    if len(ratios) != len(SPLITS) or any(not math.isfinite(ratio) or ratio < 0 for ratio in ratios):
        raise ValueError("Expected three nonnegative split ratios")
    if not math.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to 1")
    with publish_directory(output) as stage:
        counts = {}
        with ExitStack() as stack:
            writers = {}
            rows = stack.enter_context(Path(source).open(encoding="utf-8"))
            for line in rows:
                row = json.loads(line, parse_float=Decimal)
                kind = "sft" if "messages" in row else "base"
                if kind == "sft":
                    issues = set()
                    _, pairs = content(row, None, issues)
                    grouping = prompt_key(pairs[0][0]).hex()
                else:
                    grouping = normalized_hash(row["text"])
                bucket = int(raw_hash([seed, grouping])[:13], 16) / 16**13
                split = SPLITS[0 if bucket < ratios[0] else 1 if bucket < sum(ratios[:2]) else 2]
                name = f"{kind}/{split}.jsonl"
                if name not in writers:
                    path = stage / name
                    path.parent.mkdir(exist_ok=True)
                    writers[name] = stack.enter_context(path.open("x", encoding="utf-8"))
                    counts[name] = 0
                writers[name].write(line)
                counts[name] += 1
        if not counts:
            raise ValueError("Cleaning left no records for Parquet")
        report = {"seed": seed, "ratios": dict(zip(SPLITS, ratios, strict=True)),
                  "outputs": {name: {**file_info(stage / name, name=name), "rows": count}
                              for name, count in counts.items()}}
        write_manifest(stage / "manifest.json", report)
    return report


def export_parquet(splits, output, split_report):
    import pyarrow as pa
    import pyarrow.parquet as pq

    with publish_directory(output) as stage:
        outputs = {}
        for name, info in split_report["outputs"].items():
            kind, filename = name.split("/")
            relative = Path(kind) / Path(filename).stem / "part-00000.parquet"
            target = stage / relative
            target.parent.mkdir(parents=True)
            schema = pa.schema([("text", pa.string()), ("source_id", pa.string()),
                                ("sample_id", pa.string()), ("source_file", pa.string()),
                                ("source_position", pa.int64()), ("dataset_name", pa.string())])
            if kind == "sft":
                schema = schema.append(pa.field("messages_json", pa.string()))
            source = Path(splits) / name
            if sha256_file(source) != info["sha256"]:
                raise ValueError(f"Split file changed: {source}")
            batch, rows = [], 0
            with source.open(encoding="utf-8") as stream, pq.ParquetWriter(target, schema, compression="zstd") as writer:
                for line in stream:
                    row = json.loads(line, parse_float=Decimal)
                    if kind == "sft":
                        row["text"], _ = content(row, None, set())
                        row["messages_json"] = _serialized({"messages": row["messages"], "task": "sft"})
                    batch.append({field: row[field] for field in schema.names})
                    rows += 1
                    if len(batch) == 1024:
                        writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                        batch.clear()
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            if rows != info["rows"] or sha256_file(source) != info["sha256"]:
                raise ValueError(f"Split file changed during Parquet export: {source}")
            outputs[relative.as_posix()] = {**file_info(target, name=relative.as_posix()), "rows": rows}
        write_manifest(stage / "manifest.json", {"version": 1, "outputs": outputs})
    return outputs


def run_pipeline(output, report, *, ratios=(.9, .05, .05), seed=42):
    if report["counts"]["source_errors"]:
        raise ValueError("Cannot publish training data from an incompletely read source")
    output = Path(output).resolve()
    source = {"source_id": report["source_id"], "dataset_name": report["dataset"], "split": "train",
              "path": output / "normalized.jsonl", "sha256": report["outputs"]["normalized.jsonl"]["sha256"]}
    audit_sources([source], options={"near_method": "off"}, output=output / "audit")
    cleaned = audit_sources([source], options={"policy": "quarantine", "near_method": "off",
                                              "reject": ["duplicate_normalized", "min_chars", "max_control_ratio"]},
                            output=output / "clean")
    accepted = output / "clean" / "0000.accepted.jsonl"
    if sha256_file(accepted) != cleaned["artifacts"][accepted.name]:
        raise ValueError("Cleaned corpus does not match its audit manifest")
    split_report = split_cleaned(accepted, output / "splits", ratios=ratios, seed=seed)
    return export_parquet(output / "splits", output / "parquet", split_report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--adapter", choices=("generic", *ADAPTERS), default="generic")
    parser.add_argument("--format")
    parser.add_argument("--text-field")
    parser.add_argument("--sheet")
    parser.add_argument("--pipeline", action="store_true", help="Also audit, clean, split and export Parquet")
    parser.add_argument("--split-ratios", nargs=3, type=float, default=(.9, .05, .05), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    options = {key: getattr(args, key) for key in ("format", "text_field", "sheet")
               if getattr(args, key) is not None}
    report = normalize(args.source, args.output_dir, dataset=args.dataset, adapter=args.adapter, options=options)
    if args.pipeline:
        report["parquet"] = run_pipeline(args.output_dir, report, ratios=args.split_ratios, seed=args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["counts"]["source_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
