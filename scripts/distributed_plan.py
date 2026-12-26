"""Produce a static distributed BASE plan without initializing torch or a launcher."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from nanochat.distributed.collectives import check_trace
from nanochat.distributed.planning import build_plan
from nanochat.distributed.recovery import inspect_resume
from nanochat.distributed.topology import parse_document


def publish(path, plan, inputs):
    """Publish a complete new report by hard link. Never replace historical output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stage = Path(stream.name)
        try:
            json.dump(plan, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            for source, digest in inputs.items():
                if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"source changed while planning: {source}")
            os.link(stage, path)
        finally:
            stage.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", required=True, action="store_true")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trace", type=Path, help="logical communication JSON to check")
    parser.add_argument("--resume-meta", type=Path, help="native BASE v2 meta_STEP.json")
    parser.add_argument("--resume-sha256", help="independently recorded digest of that metadata")
    args = parser.parse_args(argv)
    if bool(args.resume_meta) != bool(args.resume_sha256):
        parser.error("--resume-meta and --resume-sha256 are required together")

    inputs = {}

    def read(path):
        raw = path.read_bytes()
        inputs[path] = hashlib.sha256(raw).hexdigest()
        return parse_document(raw)

    try:
        plan = build_plan(read(args.config))
        if args.trace:
            check_trace(plan["communication"], read(args.trace))
            plan["trace_checked"] = True
        if args.resume_meta:
            plan["resume"] = inspect_resume(plan, args.resume_meta, args.resume_sha256)
            inputs[args.resume_meta] = args.resume_sha256
        plan["source_sha256"] = {str(path.resolve()): digest for path, digest in inputs.items()}
        path = args.out / "plan.json"
        publish(path, plan, inputs)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"static only, runtime unverified: {path} ({plan['world_size']} ranks)")


if __name__ == "__main__":
    main()
