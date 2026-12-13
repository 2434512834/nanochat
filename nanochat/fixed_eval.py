"""Reproducible, locally supplied generative evaluation suites.

The suite is intentionally external to the codebase. It records the exact
prompt and answer for every item; this module pins its bytes, checks declared
unseen items against known training hashes, and reports item-level outcomes.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow.parquet as pq


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?![\w.])")
_METRICS = {"exact", "numeric_last"}
_SLICES = {"fixed", "unseen"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_sha256(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _validate_messages(messages, line_number):
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Suite line {line_number}: messages must be a nonempty list")
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError(f"Suite line {line_number}: invalid message at index {index}")
        role, content = message["role"], message["content"]
        if index == 0 and role == "system":
            if not isinstance(content, str) or not content:
                raise ValueError(f"Suite line {line_number}: system content must be nonempty")
            continue
        if role != expected or not isinstance(content, str) or not content:
            raise ValueError(f"Suite line {line_number}: invalid role/content at index {index}")
        expected = "assistant" if expected == "user" else "user"
    if expected != "assistant":
        raise ValueError(f"Suite line {line_number}: final message must be from user")


def load_suite(path: str | Path, *, expected_sha256: str):
    """Return (validated cases, file SHA256), rejecting any silent suite edit."""
    if not _valid_sha256(expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA256 hex digest")
    path = Path(path)
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"Evaluation suite SHA256 mismatch: expected {expected_sha256}, got {actual}")
    cases = []
    seen_ids = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Suite line {line_number}: invalid JSON") from error
            if not isinstance(case, dict):
                raise ValueError(f"Suite line {line_number}: expected an object")
            case_id = case.get("id")
            if not isinstance(case_id, str) or not case_id:
                raise ValueError(f"Suite line {line_number}: id must be a nonempty string")
            if case_id in seen_ids:
                raise ValueError(f"Suite line {line_number}: duplicate id {case_id!r}")
            seen_ids.add(case_id)
            domain = case.get("domain")
            if not isinstance(domain, str) or not domain:
                raise ValueError(f"Suite line {line_number}: domain must be a nonempty string")
            if case.get("slice") not in _SLICES:
                raise ValueError(f"Suite line {line_number}: slice must be fixed or unseen")
            if case.get("metric") not in _METRICS:
                raise ValueError(f"Suite line {line_number}: metric must be exact or numeric_last")
            if not isinstance(case.get("answer"), str) or not case["answer"]:
                raise ValueError(f"Suite line {line_number}: answer must be nonempty text")
            if case["metric"] == "numeric_last":
                try:
                    Decimal(case["answer"].strip())
                except InvalidOperation as error:
                    raise ValueError(f"Suite line {line_number}: invalid numeric answer") from error
            _validate_messages(case.get("messages"), line_number)
            hashes = case.get("source_hashes", [])
            if not isinstance(hashes, list) or any(not _valid_sha256(value) for value in hashes):
                raise ValueError(f"Suite line {line_number}: source_hashes must contain SHA256 digests")
            if case["slice"] == "unseen" and not hashes:
                raise ValueError(f"Suite line {line_number}: unseen case requires source_hashes")
            cases.append(case)
    if not cases:
        raise ValueError("Evaluation suite has no cases")
    return cases, actual


def load_train_hashes_file(path: str | Path) -> set[str]:
    """Read one raw/normalized training document SHA256 per line."""
    hashes = set()
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            value = line.strip()
            if not value:
                continue
            if not _valid_sha256(value):
                raise ValueError(f"Train hashes line {line_number} is not a lowercase SHA256")
            hashes.add(value)
    if not hashes:
        raise ValueError("Train hash file is empty")
    return hashes


def load_train_hashes_from_dataset(dataset_dir: str | Path) -> set[str]:
    """Read exact source hashes from a converted dataset's train Parquet shards."""
    dataset_dir = Path(dataset_dir)
    if (dataset_dir / "manifest.json").exists():
        from data.parquet.quality import verify_manifest
        verify_manifest(dataset_dir)
    paths = sorted((dataset_dir / "train").rglob("*.parquet"))
    if not paths:
        raise ValueError(f"No train Parquet shards in {dataset_dir}")
    hashes = set()
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            columns = [name for name in ("raw_sha256", "normalized_sha256")
                       if name in parquet.schema_arrow.names]
            if not columns:
                raise ValueError(f"Train shard has no source hash columns: {path}")
            for group_index in range(parquet.num_row_groups):
                for column in parquet.read_row_group(group_index, columns=columns).to_pydict().values():
                    for value in column:
                        if value is not None:
                            if not _valid_sha256(value):
                                raise ValueError(f"Invalid source hash in {path}")
                            hashes.add(value)
    if not hashes:
        raise ValueError(f"No source hashes in train shards of {dataset_dir}")
    return hashes


def check_unseen_exact_overlap(cases, train_hashes: set[str] | None) -> dict:
    """Reject exact overlap of declared unseen source hashes with training data."""
    unseen = [case for case in cases if case["slice"] == "unseen"]
    if unseen and train_hashes is None:
        raise ValueError("Unseen cases require --train-hashes or --train-dataset-dir")
    overlaps = [case["id"] for case in unseen
                if any(value in train_hashes for value in case["source_hashes"])]
    if overlaps:
        raise ValueError(f"Unseen cases have exact train-source hash overlap: {overlaps}")
    return {"exact_overlap_checked": train_hashes is not None,
            "unseen_cases_checked": len(unseen), "train_hash_count": len(train_hashes or ())}


def score_completion(metric: str, answer: str, completion: str) -> bool:
    if metric == "exact":
        normalize = lambda value: unicodedata.normalize("NFC", value).strip()
        return normalize(answer) == normalize(completion)
    if metric == "numeric_last":
        matches = _NUMBER.findall(completion)
        if not matches:
            return False
        try:
            return Decimal(answer.strip()) == Decimal(matches[-1])
        except InvalidOperation as error:
            raise ValueError(f"Invalid numeric answer: {answer!r}") from error
    raise ValueError(f"Unknown evaluation metric: {metric!r}")


def summarize_results(cases, predictions: dict[str, str]) -> dict:
    """Produce item-level, domain, slice, and overall accuracy."""
    if set(predictions) != {case["id"] for case in cases}:
        raise ValueError("Predictions must match the suite's case IDs exactly")
    by_domain = defaultdict(lambda: [0, 0])
    by_slice = defaultdict(lambda: [0, 0])
    by_domain_slice = defaultdict(lambda: [0, 0])
    items = []
    for case in cases:
        completion = predictions[case["id"]]
        if not isinstance(completion, str):
            raise ValueError(f"Completion for {case['id']!r} must be text")
        correct = score_completion(case["metric"], case["answer"], completion)
        for bucket in (by_domain[case["domain"]], by_slice[case["slice"]],
                       by_domain_slice[(case["domain"], case["slice"])]):
            bucket[0] += int(correct)
            bucket[1] += 1
        items.append({"id": case["id"], "domain": case["domain"], "slice": case["slice"],
                      "metric": case["metric"], "correct": correct,
                      "answer": case["answer"], "completion": completion})
    aggregate = lambda values: {
        key: {"correct": value[0], "total": value[1], "accuracy": value[0] / value[1]}
        for key, value in sorted(values.items())
    }
    total_correct = sum(item["correct"] for item in items)
    return {"overall": {"correct": total_correct, "total": len(items),
                        "accuracy": total_correct / len(items)},
            "by_domain": aggregate(by_domain), "by_slice": aggregate(by_slice),
            "by_domain_slice": {
                domain: {slice_name: aggregate({slice_name: by_domain_slice[(domain, slice_name)]})[slice_name]
                         for candidate_domain, slice_name in sorted(by_domain_slice)
                         if candidate_domain == domain}
                for domain in sorted(by_domain)
            },
            "items": items}


def fingerprint_protocol(*, suite_sha256: str, tokenizer_sha256: str,
                         checkpoint_id: str, settings: dict) -> dict:
    """Separate comparable protocol identity from one model's evaluated run."""
    payload = {"version": 1, "suite_sha256": suite_sha256,
               "tokenizer_sha256": tokenizer_sha256, "settings": settings}
    canonical = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":")).encode("utf-8")
    protocol_sha256 = hashlib.sha256(canonical(payload)).hexdigest()
    run_sha256 = hashlib.sha256(canonical({**payload, "checkpoint_id": checkpoint_id})).hexdigest()
    return {"protocol_sha256": protocol_sha256, "run_sha256": run_sha256,
            "checkpoint_id": checkpoint_id, **payload}
