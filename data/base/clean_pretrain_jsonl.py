"""Stream JSONL into a strict pretraining input while reporting rejected rows."""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
from pathlib import Path

from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.fingerprints import strict_json_loads
from nanochat.report_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.data_quality.text_cleaning import EmptyPretrainTextError, InvalidTextControlError, normalize_pretrain_text
from nanochat.data_quality.unicode_controls import UNICODE_POLICY_VERSION, UnicodeFormatControlError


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
    args = parser.parse_args(argv)
    args.text_parts = args.text_field.split(".")
    if any(not part for part in args.text_parts):
        parser.error("--text-field must be a non-empty dotted field path")
    return args


def _text_location(value, parts):
    for part in parts[:-1]:
        if not isinstance(value, dict) or part not in value:
            raise KeyError(part)
        value = value[part]
    key = parts[-1]
    if not isinstance(value, dict) or not isinstance(value.get(key), str):
        raise TypeError("text field must be a string")
    return value, key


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
        "invalid_utf8": 0,
        "invalid_text": 0,
        "unicode_replacement": 0,
        "normalization_rejected": 0,
        "invalid_control": 0,
        "empty_text": 0,
        "high_risk_safety": 0,
        "personal_information": 0,
    }
    unicode_counts = {}
    unicode_examples = []
    unicode_rejected = 0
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
                with path.open("rb") as source:
                    for line_number, line in enumerate(source, 1):
                        if not line.strip():
                            counts["blank"] += 1
                            continue
                        try:
                            record = strict_json_loads(line, source=f"{path}:{line_number}")
                        except (ValueError, RecursionError) as exc:
                            if isinstance(exc.__cause__, UnicodeDecodeError):
                                counts["invalid_utf8"] += 1
                            counts["invalid_json"] += 1
                            continue
                        try:
                            parent, key = _text_location(record, args.text_parts)
                            text = parent[key]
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
                        except UnicodeFormatControlError as exc:
                            unicode_rejected += 1
                            counts["normalization_rejected"] += 1
                            for item in exc.findings:
                                unicode_counts[item.codepoint] = unicode_counts.get(item.codepoint, 0) + 1
                                if len(unicode_examples) < 20:
                                    unicode_examples.append({
                                        "path": str(path), "line": line_number,
                                        "codepoint": item.codepoint, "offset": item.offset,
                                        "severity": item.severity, "allowed": item.allowed,
                                    })
                            continue
                        except ValueError as exc:
                            counts["normalization_rejected"] += 1
                            if isinstance(exc, InvalidTextControlError):
                                counts["invalid_control"] += 1
                            if isinstance(exc, EmptyPretrainTextError):
                                counts["empty_text"] += 1
                            continue
                        findings = scan_text_safety(normalized_text)
                        if any(item.severity in BLOCKING_SEVERITIES for item in findings):
                            counts["high_risk_safety"] += 1
                            continue
                        if any(item.category in BLOCKING_CATEGORIES for item in findings):
                            counts["personal_information"] += 1
                            continue
                        candidate_chars = counts["accepted_chars"] + len(normalized_text)
                        if args.max_output_chars and candidate_chars > args.max_output_chars:
                            limit_reached = True
                            break
                        parent[key] = normalized_text
                        destination.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False))
                        destination.write("\n")
                        counts["accepted"] += 1
                        counts["accepted_chars"] = candidate_chars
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
        "unicode_policy_version": UNICODE_POLICY_VERSION,
        "unicode_format_control_rejected": unicode_rejected,
        "unicode_format_control_counts": unicode_counts,
        "unicode_format_control_examples": unicode_examples,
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
