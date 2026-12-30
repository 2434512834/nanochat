"""Verify the pinned ModelScope Wikipedia payload and adapt its JSONL records."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from data.parquet.quality import sha256_file


DATASET = "AI-ModelScope/wikipedia-cn-20230720-filtered"
REVISION = "e370236e81d76e94f45dde40e724d469d224c8c2"
FILENAME = "wikipedia-cn-20230720-filtered.jsonl"
SOURCE_BYTES = 520_671_126
SOURCE_SHA256 = "019a353455d4d4d456461d6d0bc8a1279e33313f84c3021592689a3d0d10d9d5"
CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
VISIBLE = re.compile(r"[\w]", re.UNICODE)


def canonical_record(raw, line_number):
    """Keep the actual article body and retain a link to its original record."""
    row = json.loads(raw.decode("utf-8"))
    if not isinstance(row, dict) or not isinstance(row.get("completion"), str):
        raise ValueError("missing article completion")
    text, replacements = CONTROLS.subn(" ", row["completion"])
    text.encode("utf-8")  # Reject unpaired surrogates introduced by JSON escapes.
    if not VISIBLE.search(text):
        raise ValueError("no article content")
    identifier = row.get("id")
    if type(identifier) not in (int, str) or not str(identifier).strip():
        identifier = f"{FILENAME}:{line_number}"
    return {"doc_id": str(identifier), "text": text, "source_line": line_number,
            "source_label": row.get("source")}, replacements


def prepare(raw, source_dir):
    if raw.stat().st_size != SOURCE_BYTES or sha256_file(raw) != SOURCE_SHA256:
        raise ValueError("Raw Wikipedia file differs from the pinned ModelScope LFS object")
    dest = source_dir / "wiki_canonical"
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / FILENAME
    manifest = source_dir / "source_manifest.json"
    if target.exists() or manifest.exists():
        raise FileExistsError("Canonical corpus is already published")
    canonical_tmp = dest / f".{FILENAME}.tmp"
    rejects_tmp = source_dir / ".raw_rejections.jsonl.tmp"
    errors = Counter()
    read = accepted = changed = replacements = 0
    try:
        with raw.open("rb") as records, canonical_tmp.open("x", encoding="utf-8", newline="\n") as output, \
                rejects_tmp.open("x", encoding="utf-8", newline="\n") as rejects:
            for read, line in enumerate(records, 1):
                try:
                    row, count = canonical_record(line, read)
                except UnicodeError:
                    reason = "invalid_utf8"
                except json.JSONDecodeError:
                    reason = "invalid_json"
                except ValueError as error:
                    reason = str(error)
                else:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    replacements += count
                    changed += bool(count)
                    accepted += 1
                    continue
                errors[reason] += 1
                rejects.write(json.dumps({"source_line": read, "reason": reason}) + "\n")
        if not accepted or read != accepted + errors.total():
            raise ValueError("Wikipedia source accounting failed")
        report = {
            "dataset": DATASET, "revision": REVISION, "license": "CC BY-SA 3.0",
            "original": {"file": FILENAME, "bytes": SOURCE_BYTES, "sha256": SOURCE_SHA256,
                         "records": read, "text_field": "completion"},
            "canonical": {"file": str(target.relative_to(source_dir)), "rows": accepted,
                          "sha256": sha256_file(canonical_tmp)},
            "rejected": dict(errors), "rows_with_control_replacements": changed,
            "control_replacements": replacements,
        }
        canonical_tmp.replace(target)
        rejects_tmp.replace(source_dir / "raw_rejections.jsonl")
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        canonical_tmp.unlink(missing_ok=True)
        rejects_tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw, args.source_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
