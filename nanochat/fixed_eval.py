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

from nanochat.eval_buckets import DEFAULT_LENGTH_EDGES_BYTES, length_bucket


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?![\w.])")
_METRICS = {"exact", "numeric_last"}
_SLICES = {"fixed", "unseen"}
SCORING_RULES_VERSION = 2
SCORING_RULES = {
    "legacy_exact_v1", "legacy_numeric_last_v1", "literal_v2",
    "nfc_trim_v2", "zh_short_v2", "decimal_literal_v2",
}
_LEGACY_RULES = {"exact": "legacy_exact_v1", "numeric_last": "legacy_numeric_last_v1"}
_DECIMAL_LITERAL = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z")
_NUMERIC_TRANSLATION = str.maketrans({
    **{ord(chr(0xFF10 + digit)): str(digit) for digit in range(10)},
    ord("＋"): "+", ord("－"): "-", ord("−"): "-", ord("．"): ".",
})
_ZH_TERMINAL_PUNCTUATION = "。！？!?"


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
            rule = case.get("scoring_rule", _LEGACY_RULES[case["metric"]])
            if rule not in SCORING_RULES:
                raise ValueError(f"Suite line {line_number}: unknown scoring_rule {rule!r}")
            if not isinstance(case.get("answer"), str) or not case["answer"]:
                raise ValueError(f"Suite line {line_number}: answer must be nonempty text")
            if case["metric"] == "numeric_last":
                try:
                    Decimal(case["answer"].strip())
                except InvalidOperation as error:
                    raise ValueError(f"Suite line {line_number}: invalid numeric answer") from error
            if rule == "decimal_literal_v2" and _decimal_literal_value(case["answer"]) is None:
                raise ValueError(f"Suite line {line_number}: invalid decimal_literal_v2 answer")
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


def _decimal_literal_value(value: str) -> Decimal | None:
    candidate = value.strip().translate(_NUMERIC_TRANSLATION)
    if _DECIMAL_LITERAL.fullmatch(candidate) is None:
        return None
    try:
        return Decimal(candidate)
    except InvalidOperation:
        return None


def score_case(case: dict, completion: str) -> dict:
    """Return raw equality and a declared, versioned task-rule judgment."""
    answer = case["answer"]
    rule = case.get("scoring_rule", _LEGACY_RULES[case["metric"]])
    if rule not in SCORING_RULES:
        raise ValueError(f"Unknown scoring rule: {rule!r}")
    strict = answer == completion
    if rule == "literal_v2":
        normalized = strict
    elif rule in ("legacy_exact_v1", "nfc_trim_v2"):
        normalized = (unicodedata.normalize("NFC", answer).strip()
                      == unicodedata.normalize("NFC", completion).strip())
    elif rule == "zh_short_v2":
        def normalize(value):
            value = unicodedata.normalize("NFC", value).strip()
            return value[:-1] if value.endswith(tuple(_ZH_TERMINAL_PUNCTUATION)) else value
        normalized = normalize(answer) == normalize(completion)
    elif rule == "decimal_literal_v2":
        expected = _decimal_literal_value(answer)
        observed = _decimal_literal_value(completion)
        normalized = expected is not None and observed is not None and expected == observed
    else:
        normalized = score_completion("numeric_last", answer, completion)
    return {"strict_correct": strict, "normalized_correct": normalized, "scoring_rule": rule}


def summarize_results(cases, predictions: dict[str, str], *, prompt_info: dict | None = None) -> dict:
    """Produce backward-compatible normalized and explicit dual-score reports."""
    if set(predictions) != {case["id"] for case in cases}:
        raise ValueError("Predictions must match the suite's case IDs exactly")
    if prompt_info is not None and set(prompt_info) != set(predictions):
        raise ValueError("Prompt info must match the suite's case IDs exactly")
    items = []
    for case in cases:
        completion = predictions[case["id"]]
        if not isinstance(completion, str):
            raise ValueError(f"Completion for {case['id']!r} must be text")
        scores = score_case(case, completion)
        question_bytes = len(case["messages"][-1]["content"].encode("utf-8"))
        prompt = prompt_info.get(case["id"], {}) if prompt_info is not None else {}
        truncated = bool(prompt.get("truncated", False))
        items.append({"id": case["id"], "domain": case["domain"], "slice": case["slice"],
                      "metric": case["metric"], "correct": scores["normalized_correct"],
                      **scores, "answer": case["answer"], "completion": completion,
                      "question_utf8_bytes": question_bytes,
                      "length_bucket": length_bucket(question_bytes),
                      "rendered_prompt_tokens": prompt.get("tokens"),
                      "truncated": truncated})

    def aggregate(score_field):
        by_domain = defaultdict(lambda: [0, 0])
        by_slice = defaultdict(lambda: [0, 0])
        by_domain_slice = defaultdict(lambda: [0, 0])
        by_length = defaultdict(lambda: [0, 0, 0, 0])
        for item in items:
            for bucket in (by_domain[item["domain"]], by_slice[item["slice"]],
                           by_domain_slice[(item["domain"], item["slice"])]):
                bucket[0] += int(item[score_field])
                bucket[1] += 1
            length_counts = by_length[item["length_bucket"]]
            length_counts[0] += int(item[score_field])
            length_counts[1] += 1
            length_counts[2] += item["question_utf8_bytes"]
            length_counts[3] += int(item["truncated"])

        def rows(values):
            return {key: {"correct": counts[0], "total": counts[1],
                          "accuracy": counts[0] / counts[1]}
                    for key, counts in sorted(values.items())}

        total_correct = sum(item[score_field] for item in items)
        length_labels = [length_bucket(0), *(length_bucket(edge) for edge in DEFAULT_LENGTH_EDGES_BYTES)]
        return {"overall": {"correct": total_correct, "total": len(items),
                            "accuracy": total_correct / len(items)},
                "by_domain": rows(by_domain), "by_slice": rows(by_slice),
                "by_length": {
                    label: {"correct": by_length[label][0], "total": by_length[label][1],
                            "accuracy": (by_length[label][0] / by_length[label][1]
                                         if by_length[label][1] else None),
                            "question_utf8_bytes": by_length[label][2],
                            "truncated": by_length[label][3],
                            "truncated_ratio": (by_length[label][3] / by_length[label][1]
                                                if by_length[label][1] else None)}
                    for label in length_labels
                },
                "by_domain_slice": {
                    domain: {slice_name: rows({slice_name: by_domain_slice[(domain, slice_name)]})[slice_name]
                             for candidate_domain, slice_name in sorted(by_domain_slice)
                             if candidate_domain == domain}
                    for domain in sorted(by_domain)
                }}

    strict_report = aggregate("strict_correct")
    normalized_report = aggregate("normalized_correct")
    return {**normalized_report, "items": items,
            "scoring": {"rules_version": SCORING_RULES_VERSION,
                        "strict": strict_report, "normalized": normalized_report}}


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
