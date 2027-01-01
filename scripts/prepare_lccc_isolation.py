"""Select a bounded isolation probe directly from the pinned LCCC archive."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import ijson
import pyarrow as pa
import pyarrow.parquet as pq

from data.parquet.quality import _character_shingles, normalized_hash, raw_hash, sha256_file, verify_manifest
from data.session_identity import compact_text, session_hash, session_keys
from tasks.lccc import classify_lccc_turns


DATASET = "OmniData/LCCC"
REVISION = "f10e2a940db862dd744a4f92faa4c90f58f4c567"
ARCHIVE_SHA256 = "f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886"
PARTITIONS = (("test", "test", 128), ("val", "valid", 128), ("train", "train", 1024))
FRAGMENT_CHARS = 24


def windows(text):
    text = compact_text(text)
    return {text[index:index + FRAGMENT_CHARS] for index in range(len(text) - FRAGMENT_CHARS + 1)}


def near(shingles, other):
    shorter, longer = sorted((len(shingles), len(other)))
    if 20 * shorter < 17 * longer:
        return False
    overlap = len(shingles & other)
    return 20 * overlap >= 17 * (shorter + longer - overlap)


def select(archive):
    selected, rejected, duplicate_rows = {}, [], []
    protected_keys, protected_windows, protected_shingles = set(), set(), []
    with ZipFile(archive) as source:
        for split, member_suffix, limit in PARTITIONS:
            member = f"LCCC-base_{member_suffix}.json"
            accepted, local_keys = [], set()
            with source.open(member) as stream:
                for position, turns in enumerate(ijson.items(stream, "item")):
                    if position >= 100_000:
                        raise ValueError(f"LCCC sampling reached its row limit for {split}")
                    location = f"{member}:{position}"
                    decision = classify_lccc_turns(turns)
                    if decision["status"] != "accepted" or len(turns) % 2:
                        rejected.append(dict(split=split, source_document_id=location, reason="incomplete_dialogue"))
                        continue
                    text = "\n".join(turns)
                    if not 2 <= len(text) <= 512:
                        rejected.append(dict(split=split, source_document_id=location, reason="length"))
                        continue
                    pairs = list(zip(turns[::2], turns[1::2]))
                    keys = session_keys(text, pairs)
                    fragments = windows(text)
                    shingles = _character_shingles(text)
                    group = session_hash(turns)
                    reason = None
                    if group in local_keys:
                        reason = "same_split_session"
                    elif keys & protected_keys:
                        reason = "cross_split_exact_session_or_prompt"
                    elif fragments & protected_windows:
                        reason = "cross_split_fragment"
                    elif any(near(shingles, other) for other in protected_shingles):
                        reason = "cross_split_jaccard"
                    if reason:
                        record = dict(split=split, source_document_id=location, reason=reason)
                        rejected.append(record)
                        duplicate_rows.append(record)
                        continue
                    local_keys.add(group)
                    accepted.append(dict(
                        text=text, turns=turns, dataset_id=DATASET, dataset_revision=REVISION,
                        source_id=f"{DATASET}/{member}", source_file=member, source_position=position,
                        source_document_id=location, group_id=group, identity_basis="archive_row_and_content_session",
                        sample_id=raw_hash([ARCHIVE_SHA256, member, position]),
                        raw_sha256=raw_hash(turns), normalized_sha256=normalized_hash(text),
                    ))
                    if len(accepted) == limit:
                        break
            if len(accepted) != limit:
                raise ValueError(f"LCCC {split} supplied {len(accepted)} of {limit} eligible rows")
            if split != "train":
                for row in accepted:
                    text, turns = row["text"], row["turns"]
                    protected_keys.update(session_keys(text, list(zip(turns[::2], turns[1::2]))))
                    protected_windows.update(windows(text))
                    protected_shingles.append(_character_shingles(text))
            selected[split] = accepted
    return selected, rejected, duplicate_rows


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_record(path):
    return {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def publish(staging, selected, rejected, duplicate_rows):
    splits, integrity = {}, {}
    counts = Counter(row["split"] for row in rejected)
    for split, rows in selected.items():
        path = staging / split / "part-00000.parquet"
        path.parent.mkdir()
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=64, compression="zstd")
        relative = path.relative_to(staging).as_posix()
        splits[split] = {"rows": len(rows), "shards": [relative]}
        integrity[relative] = file_record(path)
    report = dict(
        rows_accepted=sum(map(len, selected.values())), rows_rejected=len(rejected),
        by_split={split: dict(rows_accepted=len(rows), rows_rejected=counts[split])
                  for split, rows in selected.items()},
        exclusion_counts=dict(Counter(row["reason"] for row in rejected)),
        exact_duplicates={
            "policy": "drop", "cross_split": sum(row["reason"] == "cross_split_exact_session_or_prompt"
                                                 for row in duplicate_rows),
            "total": sum(row["reason"] in ("same_split_session", "cross_split_exact_session_or_prompt")
                         for row in duplicate_rows),
            "remaining_cross_split": 0,
        },
    )
    report["exact_duplicates"]["dropped"] = report["exact_duplicates"]["total"]
    report["rows_read"] = report["rows_accepted"] + report["rows_rejected"]
    write_jsonl(staging / "rejections.jsonl", rejected)
    write_jsonl(staging / "exact_duplicates.jsonl", [
        row for row in duplicate_rows if row["reason"] in ("same_split_session", "cross_split_exact_session_or_prompt")
    ])
    (staging / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 2, "name": "lccc_isolation_acceptance", "dataset_id": DATASET, "dataset_revision": REVISION,
        "source_archive_sha256": ARCHIVE_SHA256, "normalization_version": "nfc-newlines-v1",
        "selection": {"order": "original Test, Validation, Train; original row order within all partitions",
                      "identity_basis": "preserved archive member and row; source session IDs absent",
                      "fragment_chars": FRAGMENT_CHARS, "jaccard_threshold": .85},
        "rows_read": report["rows_read"], "rows_skipped": len(rejected),
        "splits": splits, "shard_integrity": integrity, "quality_report": report,
        "audit_integrity": {name: file_record(staging / name) for name in
                            ("rejections.jsonl", "exact_duplicates.jsonl", "quality_report.json")},
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verify_manifest(staging, reject_cross_split=True, require_split_identities=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The dataset output already exists")
    if sha256_file(args.archive) != ARCHIVE_SHA256:
        parser.error("LCCC archive SHA256 changed")
    if args.source_manifest is not None and args.source_manifest.exists():
        parser.error("The source manifest output already exists")
    with ZipFile(args.archive) as source:
        members = {entry.filename: entry.file_size for entry in source.infolist()}
    selected, rejected, duplicates = select(args.archive)
    if sha256_file(args.archive) != ARCHIVE_SHA256:
        parser.error("LCCC archive changed while selecting the acceptance data")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        publish(stage, selected, rejected, duplicates)
        stage.rename(args.output)
    if args.source_manifest is not None:
        source = {"dataset": DATASET, "revision": REVISION, "url": "https://www.modelscope.cn/datasets/OmniData/LCCC",
                  "source_name": "raw/LCCC-base-split.zip", "license_label": "LCCC Custom",
                  "license_evidence": "ModelScope historical source manifest",
                  "local_archive": str(args.archive.resolve()), "bytes": args.archive.stat().st_size,
                  "sha256": ARCHIVE_SHA256, "members": members}
        with args.source_manifest.open("x", encoding="utf-8") as stream:
            json.dump(source, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps({split: len(rows) for split, rows in selected.items()}))


if __name__ == "__main__":
    main()
