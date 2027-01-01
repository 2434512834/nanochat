"""Prepare a BASE preflight snapshot or an isolated LCCC dataset from a pinned local archive."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from data.parquet.quality import normalized_hash, sha256_file, verify_manifest

ARCHIVE = "f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886"
SPLITS = (("val", "valid", 20000), ("test", "test", 10000), ("train", "train", 6820506))


def _isolated(archive, source, tmp):
    from data.parquet.convert_to_parquet import convert_datasets
    from nanochat.disk_preflight import check_free_space

    names = {split: f"LCCC-base_{suffix}.json" for split, suffix, _ in SPLITS}
    if any(source.namelist().count(name) != 1 for name in names.values()):
        raise ValueError("Missing or repeated LCCC archive member")
    raw_size = sum(source.getinfo(name).file_size for name in names.values())
    check_free_space(tmp, 4 * raw_size + 1024 * sum(n for _, _, n in SPLITS),
                     label="isolated LCCC conversion and indexes")
    raw = tmp / "raw"
    raw.mkdir()
    for name in names.values():
        with source.open(name) as stream, (raw / name).open("xb") as dest:
            shutil.copyfileobj(stream, dest)
    config = {"datasets": [{
        "name": "base", "path": "raw", "record_type": "dialogue_turns", "json_layout": "array",
        "split_files": names, "row_group_size": 128, "rows_per_shard": 100000,
        "duplicate_policy": "drop", "session_isolation": True,
    }]}
    [manifest] = convert_datasets(config, tmp, tmp / "converted", preserve_turns=True)
    staging = tmp / "converted" / "base"
    audit = manifest["quality_report"]["exact_duplicates"]
    report = {"archive_sha256": ARCHIVE, "splits": {}, "exact_duplicates": audit}
    # Bind the member paths to the source archive, not to the ephemeral extraction directory.
    manifest.update(source=str(archive.resolve()), archive_sha256=ARCHIVE)
    by_split = {f["split"]: f for f in manifest["files"]}
    for split, _, expected in SPLITS:
        item = by_split[split]
        if item["rows_read"] != expected:
            raise ValueError(f"Unexpected row count for {split}")
        item["path"] = f"{manifest['source']}!/{item['source_file']}"
        info = manifest["splits"][split]
        if expected != info["rows"] + audit["by_split"][split]:
            raise ValueError(f"Inconsistent row counts for {split}")
        report["splits"][split] = {
            "source_sha256": item["source_sha256"], "original": expected, "kept": info["rows"],
            "files": {Path(p).name: manifest["shard_integrity"][p]["sha256"] for p in info["shards"]},
        }
    path = staging / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verify_manifest(staging, reject_cross_split=True, require_split_identities=False)
    report["manifest_sha256"] = sha256_file(path)
    return staging, report


def _publish(archive, staging, report, output):
    (staging / "preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with FileLock(output.parent / ".nanochat-d32-lccc.lock"):
        if output.is_symlink() or output.exists():
            raise FileExistsError(output)
        if sha256_file(archive) != ARCHIVE:
            raise ValueError("LCCC archive changed during conversion")
        staging.rename(output)


def prepare(archive, output, *, session_isolation=False):
    if type(session_isolation) is not bool:
        raise ValueError("session_isolation must be a boolean")
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    if sha256_file(archive) != ARCHIVE:
        raise ValueError("Expected OmniData/LCCC raw/LCCC-base-split.zip")
    seen = set()
    report = {"archive_sha256": ARCHIVE, "splits": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, ZipFile(archive) as source:
        if session_isolation:
            staging, report = _isolated(archive, source, Path(tmp))
            _publish(archive, staging, report, output)
            return
        staging = Path(tmp) / "base"
        for split, suffix, expected in SPLITS:
            dest = staging / split
            dest.mkdir(parents=True)
            raw = source.read(f"LCCC-base_{suffix}.json")
            info = {"source_sha256": hashlib.sha256(raw).hexdigest(), "files": {}}
            rows = json.loads(raw)
            del raw
            if not isinstance(rows, list) or len(rows) != expected:
                raise ValueError(f"Unexpected row count for {split}")
            start = len(seen)
            for offset in range(0, expected, 100000):
                batch = []
                for turns in rows[offset:offset+100000]:
                    if (not isinstance(turns, list) or len(turns) < 2
                            or not all(isinstance(t, str) and t.strip() for t in turns)):
                        raise ValueError(f"Invalid turns in {split}")
                    text = "\n".join(turns)
                    key = bytes.fromhex(normalized_hash(text))
                    if key not in seen:
                        seen.add(key)
                        batch.append(text)
                if batch:
                    path = dest / f"{offset//100000:05d}.parquet"
                    pq.write_table(pa.table({"text": batch}), path, row_group_size=128)
                    info["files"][path.name] = sha256_file(path)
            del rows
            info.update(original=expected, kept=len(seen)-start)
            report["splits"][split] = info
            print(split, expected, info["kept"], flush=True)
        _publish(archive, staging, report, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--session-isolation", action="store_true",
                        help="Use standard Parquet conversion with protected held-out sessions and a manifest")
    args = parser.parse_args(argv)
    prepare(args.archive, args.output, session_isolation=args.session_isolation)


if __name__ == "__main__":
    main()
