"""Run the offline quality audit. Exit 2 for blocking findings or unusable input."""

import argparse
import json
from pathlib import Path
import sqlite3

from nanochat.training_ops.quality import audit_sources
from nanochat.training_routes.admission import parse_training_row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--config", type=Path, help="JSON document with sources and optional options")
    sources.add_argument("--source", nargs=3, action="append", metavar=("ID", "SPLIT", "FILE"))
    parser.add_argument("--output", type=Path, help="New directory for manifest and per-source findings")
    args = parser.parse_args(argv)
    try:
        if args.source is not None:
            spec = {"sources": [{"source_id": name, "split": split, "path": path}
                                for name, split, path in args.source]}
        else:
            spec = parse_training_row(args.config.read_bytes())
        if set(spec) - {"sources", "options"} or not isinstance(spec.get("sources"), list):
            raise ValueError("Expected a JSON object with sources array and optional options")
        result = audit_sources(spec["sources"], options=spec.get("options"), output=args.output)
    except (OSError, ValueError, TypeError, KeyError, ImportError, sqlite3.Error) as exc:
        print(json.dumps({"status": "BLOCKED", "blockers": [str(exc)]}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True))
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
