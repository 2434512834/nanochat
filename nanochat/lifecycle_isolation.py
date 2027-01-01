"""Produce and verify byte-bound local dataset admission without scoring Test."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata

import pyarrow.parquet as pq

from data.document_identity import IDENTITY_VERSION, LINEAGE_COLUMNS
from data.parquet.quality import FULL_SCAN_METHOD, SPLIT_IDENTITY_FIELDS, near_duplicate_full_scan, verify_manifest
from data.session_identity import compact_hash, compact_text, session_keys
from nanochat.dataset_isolation import NORMALIZATION_VERSION, audit_split_isolation, checked_sha256
from nanochat.run_identity import git_revision, source_fingerprint
from nanochat.training_routes.admission import SplitGuard, parse_training_row, prompt_key


PROTOCOL = "lifecycle-isolation-v1"
PROTECTED = ("test", "val", "train")
FRAGMENT_CHARS = 24
FRAGMENT_WORDS = 13


def write_json(path, value):
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    staged.replace(path)


def file_binding(path):
    path = Path(path).resolve()
    digest, stamp = checked_sha256(path)
    return {"path": str(path), "sha256": digest, "size_bytes": stamp[2]}


def corpus_binding(exact):
    return {
        "manifests": [{key: row[key] for key in ("path", "sha256")} for row in exact["manifests"]],
        "shards": [{key: row[key] for key in ("split", "path", "source", "sha256")}
                   for row in exact["shards"]],
    }


def _rows(path, columns):
    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        present = [key for key in columns if key in names]
        if not present or any(names.count(key) != 1 for key in present):
            raise ValueError(f"Ambiguous data audit columns in {path}")
        for batch in parquet.iter_batches(batch_size=1024, columns=present, use_threads=False):
            yield from batch.to_pylist()


def _windows(text, chars, words):
    compact = compact_text(text)
    tokens = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return ({("characters", compact[index:index + chars]) for index in range(len(compact) - chars + 1)}
            | {("words", tuple(tokens[index:index + words])) for index in range(len(tokens) - words + 1)})


def scan_fragments(shards, *, chars=FRAGMENT_CHARS, words=FRAGMENT_WORDS, max_docs=100_000,
                   max_chars=100_000, max_postings=2_000_000, max_lookups=10_000_000, max_pairs=1000):
    """Find exact shared windows at declared lengths. Short texts are outside this signal."""
    if any(type(value) is not int or value < 1 for value in
           (chars, words, max_docs, max_chars, max_postings, max_lookups, max_pairs)):
        raise ValueError("Fragment limits must be positive integers")
    index = defaultdict(list)
    documents = lookups = postings = pairs = short = 0
    candidates = []
    for shard in sorted(shards, key=lambda entry: (PROTECTED.index(entry["split"]), entry["path"])):
        split, path = shard["split"], shard["path"]
        for number, row in enumerate(_rows(path, ("text", "sample_id"))):
            text = row["text"]
            documents += 1
            if documents > max_docs or not isinstance(text, str) or len(text) > max_chars:
                raise ValueError("Fragment scan reached its document count or length limit")
            windows = _windows(text, chars, words)
            short += int(not windows)
            lookups += len(windows)
            if lookups > max_lookups:
                raise ValueError("Fragment scan exceeds max_lookups")
            coordinate = (split, path, number)
            matches = set()
            for key in sorted(windows):
                matches.update(value for value in index.get(key, ()) if value[0] != split)
                if split != "train":
                    postings += 1
                    if postings > max_postings:
                        raise ValueError("Fragment scan exceeds max_postings")
                    index[key].append(coordinate)
            pairs += len(matches)
            for other in sorted(matches)[:max(0, max_pairs - len(candidates))]:
                candidates.append({"first": other, "second": coordinate})
    return {
        "method": "shared-normalized-contiguous-window-v1", "character_window": chars, "word_window": words,
        "documents": documents, "below_window": short, "candidate_pairs": pairs,
        "truncated": pairs > len(candidates), "candidates": candidates,
        "limits": dict(max_docs=max_docs, max_chars=max_chars, max_postings=max_postings,
                       max_lookups=max_lookups, max_pairs=max_pairs),
    }


def _sealed_keys(shards):
    keys = set()
    guard = SplitGuard("cpt", held_out=keys, include_documents=True, session_isolation=True)
    for shard in shards:
        if shard["split"] != "test":
            continue
        for row in _rows(shard["path"], ("text", "turns", *LINEAGE_COLUMNS)):
            guard.check(row, True, test=True)
            turns = row.get("turns") or ()
            keys.update(session_keys(row["text"], list(zip(turns[::2], turns[1::2]))))
            for question in turns[::2]:
                keys.add(("compact_prompt", compact_hash(question)))
                keys.add(("prompt", prompt_key(question)))
    return sorted((kind, value.hex() if isinstance(value, bytes) else value, isinstance(value, bytes))
                  for kind, value in keys)


def audit_corpus(directory, output, *, casefold=False):
    directory, output = Path(directory), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    exact = audit_split_isolation(directory, casefold=casefold)
    report = {"protocol": PROTOCOL, "git_commit": git_revision(root), "status": exact["status"],
              "source_sha256": source_fingerprint(root)["sha256"],
              "normalization": NORMALIZATION_VERSION, "identity_protocol": IDENTITY_VERSION,
              "casefold": casefold, "corpus": corpus_binding(exact),
              "splits": exact["splits"], "counts": exact.get("counts", {}),
              "identity_coverage": exact.get("identity_coverage", {})}
    dependencies = {}
    try:
        if exact["status"] != "PASS":
            raise ValueError(exact.get("error", "Exact scan incomplete"))
        if any(not exact["splits"].get(split, {}).get("documents") for split in PROTECTED):
            raise ValueError("Strict data isolation requires populated Train, Validation and Test")
        report["split_identities"] = verify_manifest(directory, require_split_identities=True)["split_identities"]
        near = near_duplicate_full_scan(directory, output_dir=output)
        for name in ("near_duplicate_report.json", "near_duplicate_review.jsonl"):
            dependencies[name] = file_binding(output / name)
        fragments = scan_fragments(exact["shards"])
        write_json(output / "fragment_report.json", fragments)
        dependencies["fragment_report.json"] = file_binding(output / "fragment_report.json")
        if corpus_binding(audit_split_isolation(directory, check_text=False)) != report["corpus"]:
            raise ValueError("Dataset changed across isolation scans")
        if near["status"] == "INCOMPLETE" or fragments["truncated"]:
            report["status"] = "INCOMPLETE"
        elif near["candidate_pairs"] or fragments["candidate_pairs"]:
            report["status"] = "NEEDS_REVIEW"
        else:
            sealed_keys = _sealed_keys(exact["shards"])
            if corpus_binding(audit_split_isolation(directory, check_text=False)) != report["corpus"]:
                raise ValueError("Dataset changed while deriving sealed Test identities")
            write_json(output / "sealed_test_keys.json", sealed_keys)
            dependencies["sealed_test_keys.json"] = file_binding(output / "sealed_test_keys.json")
        report["near"] = {"method": near["method"], "candidate_pairs": near["candidate_pairs"],
                          "compared_documents": near["compared_documents"]}
        report["fragments"] = {key: fragments[key] for key in
                               ("method", "documents", "below_window", "candidate_pairs", "truncated")}
    except (OSError, ValueError) as error:
        if report["status"] == "PASS":
            report["status"] = "INCOMPLETE"
        report["error"] = str(error)
    report["dependencies"] = dependencies
    write_json(output / "split_isolation_report.json", report)
    return report


def bind_report(path, inventory):
    """Verify a completed independent audit against the active byte inventory."""
    path = Path(path).resolve()
    binding = file_binding(path)
    report = parse_training_row(path.read_bytes())
    if (report.get("protocol") != PROTOCOL or report.get("status") != "PASS"
            or report.get("normalization") != NORMALIZATION_VERSION
            or report.get("identity_protocol") != IDENTITY_VERSION):
        raise ValueError("A completed strict data isolation report is required")
    if not inventory["passed"] or report["corpus"] != corpus_binding(inventory):
        raise ValueError("Dataset inventory differs from its isolation report")
    documents = sum(report["splits"][split]["documents"] for split in PROTECTED)
    if documents <= 0 or report.get("split_identities") != {
        "total_rows": documents, "represented_rows": dict.fromkeys(SPLIT_IDENTITY_FIELDS, documents), "exemptions": [],
    }:
        raise ValueError("Isolation report has incomplete split identity coverage; rerun the strict audit")
    if (report["near"] != {"method": FULL_SCAN_METHOD, "candidate_pairs": 0, "compared_documents": documents}
            or report["fragments"]["documents"] != documents or report["fragments"]["candidate_pairs"]
            or report["fragments"]["truncated"]):
        raise ValueError("Isolation report has incomplete near-duplicate or fragment coverage")
    expected = {"near_duplicate_report.json", "near_duplicate_review.jsonl", "fragment_report.json",
                "sealed_test_keys.json"}
    if set(report["dependencies"]) != expected:
        raise ValueError("Isolation report is missing audit dependencies")
    for name, record in report["dependencies"].items():
        if record != file_binding(path.parent / name):
            raise ValueError(f"Isolation report dependency changed: {name}")
    near = parse_training_row((path.parent / "near_duplicate_report.json").read_bytes())
    fragments = parse_training_row((path.parent / "fragment_report.json").read_bytes())
    if (near.get("status") != "PASS" or near.get("candidate_pairs") != 0
            or near.get("compared_documents") != documents or near.get("review_truncated") is not False
            or fragments.get("candidate_pairs") != 0 or fragments.get("documents") != documents
            or fragments.get("truncated") is not False):
        raise ValueError("Isolation audit dependencies do not attest clean, full coverage")
    if file_binding(path) != binding:
        raise ValueError("Isolation report changed during admission")
    return {"protocol": PROTOCOL, "status": "PASS", "report": binding,
            "sealed_test_keys": report["dependencies"]["sealed_test_keys.json"],
            "splits": report["splits"],
            "train_shards": [row for row in report["corpus"]["shards"] if row["split"] == "train"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--casefold", action="store_true")
    args = parser.parse_args(argv)
    report = audit_corpus(args.dataset, args.output, casefold=args.casefold)
    print(json.dumps({key: report[key] for key in ("status", "counts", "identity_coverage")}))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
