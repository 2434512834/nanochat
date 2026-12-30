"""JSON helpers that preserve each caller's encoding and formatting choices."""

import json
from pathlib import Path
import tempfile


OUTPUT_ROOT = Path("dev-ignore/4060")


def new_run(root, experiment):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    result = Path(tempfile.mkdtemp(prefix=f"{experiment}-", dir=root))
    print(result, flush=True)
    return result


def read_json(path, *, encoding="utf-8"):
    return json.loads(path.read_text(encoding=encoding))


def read_jsonl(path, *, encoding="utf-8"):
    return [json.loads(line) for line in path.read_text(encoding=encoding).splitlines()]


def attempt_events(checkpoint_dir, metadata):
    identity = (metadata.get("optimization_run") or {}).get("finalized_by") or metadata["run_identity"]
    path = checkpoint_dir / "run_records" / identity["run_id"] / identity["attempt_id"] / "events.jsonl"
    return read_jsonl(path)


def write_json(path, value, *, indent=None, ensure_ascii=True, encoding="utf-8", trailing_newline=False):
    text = json.dumps(value, indent=indent, ensure_ascii=ensure_ascii, allow_nan=False)
    path.write_text(text + ("\n" if trailing_newline else ""), encoding=encoding)


def write_audit_report(path, report):
    """Keep the first audit and publish subsequent checks as separate evidence."""
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError:
        stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f"{path.stem}-",
                                             suffix=path.suffix, mode="w", encoding="utf-8", delete=False)
    with stream:
        stream.write(payload)
    print(stream.name, flush=True)


def write_jsonl(path, rows, *, ensure_ascii=True, encoding="utf-8"):
    with path.open("w", encoding=encoding, newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=ensure_ascii, allow_nan=False) + "\n")
