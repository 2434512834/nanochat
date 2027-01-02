"""Record corpus source and output identities."""

import json
from pathlib import Path

from data.parquet.quality import sha256_file


def file_info(path, *, name=None):
    path = Path(path)
    return {"path": str(path if name is None else name),
            "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def write_manifest(path, report):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
