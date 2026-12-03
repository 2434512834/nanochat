"""Stream JSONL into a strict pretraining input while reporting rejected rows."""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
from pathlib import Path

from nanochat.data_quality.data_safety import scan_text_safety
from nanochat.fingerprints import strict_json_loads
from nanochat.report_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.text import normalize_pretrain_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument(
        "--max-output-chars",
        type=int,
        default=0,
        help="Keep an input-order prefix of whole documents; 0 scans all input. Not a sampling option.",
    )
    return parser.parse_args(argv)


def _text(record, field):
    value = record
    for part in field.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(field)
        value = value[part]
    if not isinstance(value, str):
        raise TypeError("text field must be a string")
    return value


def _set_text(record, field, text):
    value = record
    parts = field.split(".")
    for part in parts[:-1]:
        if not isinstance(value, dict) or part not in value:
            raise KeyError(field)
        value = value[part]
    if not isinstance(value, dict) or not parts or parts[-1] not in value:
        raise KeyError(field)
    value[parts[-1]] = text


def _same_regular_file(path: Path, identity: tuple[int, int]) -> bool:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino) == identity


def main(argv=None):
    args = parse_args(argv)
    if args.max_output_chars < 0:
        raise ValueError("--max-output-chars must be non-negative")
    output = Path(args.output)
    report_path = Path(args.report)
    paths = {f"input {index}": path for index, path in enumerate(args.input)}
    paths.update({"output": output, "report": report_path})
    ensure_distinct_paths(paths)
    validate_output_target(output)
    validate_output_target(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {
        "accepted": 0,
        "accepted_chars": 0,
        "blank": 0,
        "invalid_json": 0,
        "invalid_text": 0,
        "unicode_replacement": 0,
        "normalization_rejected": 0,
        "high_risk_safety": 0,
    }
    fd, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as destination:
            limit_reached = False
            for raw_path in args.input:
                path = Path(raw_path)
                with path.open("r", encoding="utf-8", errors="strict") as source:
                    for line_number, line in enumerate(source, 1):
                        if not line.strip():
                            counts["blank"] += 1
                            continue
                        try:
                            record = strict_json_loads(line, source=f"{path}:{line_number}")
                        except ValueError:
                            counts["invalid_json"] += 1
                            continue
                        try:
                            text = _text(record, args.text_field)
                        except (KeyError, TypeError):
                            counts["invalid_text"] += 1
                            continue
                        if "\ufffd" in text:
                            counts["unicode_replacement"] += 1
                            continue
                        try:
                            # Keep this gate identical to convert_to_parquet so a
                            # row accepted here cannot later fail on BOM/control
                            # characters or an empty normalized document.
                            normalized_text = normalize_pretrain_text(text)
                        except ValueError:
                            counts["normalization_rejected"] += 1
                            continue
                        findings = scan_text_safety(normalized_text)
                        if any(item.severity in {"high", "critical"} for item in findings):
                            counts["high_risk_safety"] += 1
                            continue
                        _set_text(record, args.text_field, normalized_text)
                        destination.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False))
                        destination.write("\n")
                        counts["accepted"] += 1
                        counts["accepted_chars"] += len(normalized_text)
                        if (
                            args.max_output_chars
                            and counts["accepted_chars"] >= args.max_output_chars
                        ):
                            limit_reached = True
                            break
                if limit_reached:
                    break
            destination.flush()
            os.fsync(destination.fileno())
        try:
            temporary_stat = temporary.stat()
            output_identity = temporary_stat.st_dev, temporary_stat.st_ino
            os.link(temporary, output)
        except FileExistsError as exc:
            raise FileExistsError(f"output already exists: {output}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    report = {
        "schema": "nanochat.clean_pretrain_jsonl.v1",
        "inputs": [str(Path(path).resolve()) for path in args.input],
        "output": str(output.resolve()),
        "text_field": args.text_field,
        "max_output_chars": args.max_output_chars,
        "truncated": limit_reached,
        "counts": counts,
    }
    try:
        atomic_write_json(report_path, report, pretty=True)
    except BaseException:
        # The data and its audit report form one logical artifact.  Roll back
        # only the inode published by this process if report publication loses
        # a race or otherwise fails.
        if _same_regular_file(output, output_identity):
            output.unlink()
        raise
    print(json.dumps(report, ensure_ascii=False))
    return 0 if counts["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
