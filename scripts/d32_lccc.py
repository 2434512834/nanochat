"""Prepare a compact BASE-only preflight snapshot from the pinned ModelScope archive."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from data.parquet.quality import normalized_hash, sha256_file

ARCHIVE = "f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886"
SPLITS = (("val", "valid", 20000), ("test", "test", 10000), ("train", "train", 6820506))


def prepare(archive, output):
    if output.exists():
        raise FileExistsError(output)
    if sha256_file(archive) != ARCHIVE:
        raise ValueError("Expected OmniData/LCCC raw/LCCC-base-split.zip")
    seen = set()
    report = {"archive_sha256": ARCHIVE, "splits": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, ZipFile(archive) as source:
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
        (staging / "preflight.json").write_text(json.dumps(report, indent=2)+"\n")
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
