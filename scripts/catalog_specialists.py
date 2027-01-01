"""Publish a read-only inventory of the small, structured specialist corpora.

Original records stay in their native schemas. No loader consumes this catalog
implicitly. In particular, index material is never interpreted as QA pairs.
"""
import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from data.corpus_tags import classify
from data.data_auditor.data_reader.readers.jsonl_reader import _reject_nonfinite_number, _unique_fields
from data.parquet.quality import normalized_hash, sha256_bytes, sha256_file


TEACHER = "data/teachers/qwen4_35b_a3b"
VERIFIERS = {"logic": "logic", "math": "calculation", "science": "calculation", "evidence": "evidence"}


def sources():
    """Routing from configs/training/formal_cycle.json, domain_repair.json and continual/formal.json."""
    for domain in VERIFIERS:
        yield f"data/formal/{domain}.jsonl", "formal", "train", domain
    yield "data/formal/validation.jsonl", "formal", "validation", ""
    for split in ("train", "validation", "dev", "calibration", "test"):
        yield f"data/repair/{split}.jsonl", "repair", split, ""
    for split in ("train", "validation"):
        yield f"data/formal/index-{split}.jsonl", "index", split, "mixed"
        yield f"data/formal/cold-{split}.jsonl", "cold", split, "math"
        yield f"data/repair/project-{split}.jsonl", "project", split, "code"
        yield f"{TEACHER}/{split}.jsonl", "teacher", split, ""
        for domain in ("code", "math", "logic", "chinese"):
            yield f"data/continual/{domain}.{split}.jsonl", "continual", split, domain


def _decode(raw):
    row = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields,
                     parse_constant=_reject_nonfinite_number)
    if not isinstance(row, dict):
        raise ValueError("expected object")
    # Reject escaped lone surrogates and floats outside the finite range, even in metadata.
    json.dumps(row, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return row


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"invalid {key}")
    return value


def _describe(row, purpose, split, domain):
    if row.get("split", split) != split:
        raise ValueError("split mismatch")
    if purpose == "index":
        if set(row) != {"text"}:
            raise ValueError("invalid index schema")
        text = _text(row, "text")
        language = classify([text])["language"]
        return {"topic": "mixed", "language": language, "category": "index", "pairs": 0,
                "form": "text", "labels": [language, "text", "mixed_topics", "index"]}, text
    if any(key in row for key in ("text", "messages", "turns")):
        raise ValueError("mixed record layouts")
    prompt = _text(row, "prompt")
    if purpose in ("formal", "repair"):
        declared = _text(row, "domain")
        if declared not in VERIFIERS or (domain and declared != domain):
            raise ValueError("domain mismatch")
        domain = declared
    elif "domain" in row and row["domain"] != domain:
        raise ValueError("unexpected domain")
    verifier = {"project": "agent", "cold": "process"}.get(purpose)
    if purpose in ("formal", "repair"):
        verifier = VERIFIERS[domain]
    if verifier:
        if row.get("verifier") != verifier or not isinstance(row.get("environment"), dict) or not row["environment"]:
            raise ValueError("invalid verifier or environment")
        if purpose != "project":
            _text(row, "group_id")
    if purpose == "cold" and row.get("teacher") != "verified-arithmetic":
        raise ValueError("unexpected arithmetic teacher")
    if purpose == "teacher":
        if "split" not in row:
            raise ValueError("missing teacher split")
        _text(row, "teacher")
        _text(row, "sample_id")
    if purpose == "continual" and set(row) - {"prompt", "response", "split", "domain"}:
        raise ValueError("invalid continual schema")
    if purpose != "continual":
        _text(row, "answer")
    reply = _text(row, "response" if purpose in ("teacher", "continual", "cold") else "answer")
    tags = classify([prompt, reply], domain=domain, pairs=1)
    if domain and tags["topic"] != domain:
        raise ValueError("classifier discarded declared topic")
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", tags["topic"]):
        raise ValueError("invalid topic")
    return tags, prompt


def publish(root, output):
    root = Path(root).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    inventory = list(sources())
    teacher_manifest = f"{TEACHER}/manifest.json"
    paths = [name for name, *_ in inventory] + [teacher_manifest]
    for name in paths:
        path = root / name
        if path.resolve(strict=True) != path or output.resolve().is_relative_to(path.parent):
            raise ValueError(f"unsafe source or output location for {name}")
    digests = {name: sha256_file(root / name) for name in paths}
    metadata = _decode((root / teacher_manifest).read_bytes())
    records = []
    holdout = set()
    for name, purpose, split, domain in inventory:
        content = (root / name).read_bytes()
        lines = content.splitlines()
        if not lines or sha256_bytes(content) != digests[name]:
            raise ValueError(f"empty or changed source {name}")
        if purpose == "teacher" and (metadata[split]["sha256"] != digests[name]
                                     or metadata[split]["count"] != len(lines)):
            raise ValueError(f"teacher manifest mismatch for {name}")
        for number, line in enumerate(lines, 1):
            try:
                row = _decode(line)
                tags, prompt = _describe(row, purpose, split, domain)
            except (ValueError, RecursionError) as error:
                raise ValueError(f"{name}:{number}: {error}") from error
            identity = normalized_hash(prompt)
            if split != "train":
                holdout.add(identity)
            records.append((line, dict(source=name, line=number, purpose=purpose,
                                       split=split, prompt_sha256=identity, **tags)))
    files = defaultdict(list)
    counts = Counter()
    catalog = []
    for line, entry in records:
        purpose, split, topic = entry["purpose"], entry["split"], entry["topic"]
        if split == "train" and entry["prompt_sha256"] in holdout:
            raise ValueError(f"training prompt overlaps holdout at {entry['source']}:{entry['line']}")
        path = f"{purpose}/{topic}/{split}.jsonl"
        files[path].append(line)
        counts[topic] += 1
        catalog.append(json.dumps(dict(entry, file=path, output_line=len(files[path])),
                                  ensure_ascii=False, sort_keys=True).encode("utf-8"))
    files["catalog.jsonl"] = catalog
    manifest = {"schema": 1, "source_sha256": digests, "records": len(records),
                "by_topic": dict(counts), "files": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        dest = Path(stage) / "catalog"
        for name, lines in files.items():
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\n".join(lines) + b"\n")
            manifest["files"][name] = {"rows": len(lines), "sha256": sha256_file(path)}
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
        if any(sha256_file(root / name) != digest for name, digest in digests.items()):
            raise ValueError("source changed during catalog publication")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        dest.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = publish(args.root, args.output)
    print(json.dumps({"records": result["records"], "by_topic": result["by_topic"]}, sort_keys=True))
