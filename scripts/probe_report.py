"""Publish a complete numeric probe result in one rename."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
    try:
        staged.write_text(payload, encoding="utf8")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
