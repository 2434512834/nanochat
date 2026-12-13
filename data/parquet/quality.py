"""Conservative corpus quality rules and verifiable Parquet provenance.

The default rule set does not reject readable text. Thresholds must be chosen
per domain after reviewing a sample of both accepted and rejected records.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import unicodedata
from collections.abc import Mapping
from pathlib import Path


NORMALIZATION_VERSION = "nfc-newlines-v1"
RULESET_VERSION = "explicit-thresholds-v1"
RULE_KEYS = frozenset({"min_chars", "max_chars", "max_replacement_ratio", "max_control_ratio"})


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_hash(raw: object) -> str:
    if isinstance(raw, str):
        encoded = raw.encode("utf-8", errors="surrogatepass")
    else:
        encoded = json.dumps(
            raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=repr,
        ).encode("utf-8", errors="surrogatepass")
    return sha256_bytes(encoded)


def normalized_hash(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return sha256_bytes(normalized.encode("utf-8"))


def source_identity(dataset_name: str, relative_path: str) -> str:
    return sha256_bytes(f"{dataset_name}\0{relative_path}".encode("utf-8"))


def sample_identity(source_id: str, position: int) -> str:
    return sha256_bytes(f"{source_id}\0{position}".encode("ascii"))


def validate_quality_rules(rules: object) -> dict:
    if rules is None:
        return {}
    if not isinstance(rules, Mapping) or set(rules) - RULE_KEYS:
        raise ValueError(f"quality_rules must contain only {', '.join(sorted(RULE_KEYS))}")
    checked = dict(rules)
    for key, value in checked.items():
        if key in ("min_chars", "max_chars"):
            if type(value) is not int or value < 0:
                raise ValueError(f"quality_rules.{key} must be a nonnegative integer")
        elif type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError(f"quality_rules.{key} must be between 0 and 1")
    if checked.get("min_chars", 0) > checked.get("max_chars", float("inf")):
        raise ValueError("quality_rules.min_chars cannot exceed max_chars")
    return checked


def evaluate_quality(text: str, rules: Mapping) -> list[dict]:
    """Return every triggered reason, rather than the first matching reason."""
    reasons = []
    length = len(text)
    if "min_chars" in rules and length < rules["min_chars"]:
        reasons.append({"rule_id": "min_chars", "observed": length, "threshold": rules["min_chars"]})
    if "max_chars" in rules and length > rules["max_chars"]:
        reasons.append({"rule_id": "max_chars", "observed": length, "threshold": rules["max_chars"]})
    if length:
        replacement_ratio = text.count("\ufffd") / length
        control_ratio = sum(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in text) / length
        for key, observed in (("max_replacement_ratio", replacement_ratio), ("max_control_ratio", control_ratio)):
            if key in rules and observed > rules[key]:
                reasons.append({"rule_id": key, "observed": observed, "threshold": rules[key]})
    return reasons


def verify_manifest(dataset_dir: str | Path, *, reject_cross_split: bool = False) -> dict:
    """Read every shard and compare its bytes and size with the manifest.

    This detects accidental mutation; SHA256 does not authenticate a manifest
    against a malicious actor who can rewrite both it and the data.
    """
    directory = Path(dataset_dir).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest.get("shard_integrity")
    if not isinstance(expected, dict):
        raise ValueError("manifest has no shard_integrity index")
    listed = {shard for split in manifest["splits"].values() for shard in split["shards"]}
    if set(expected) != listed:
        raise ValueError("shard_integrity does not match listed shards")
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*.parquet")}
    if actual != listed:
        raise ValueError("Parquet files on disk do not match listed shards")
    for relative, metadata in expected.items():
        candidate = (directory / relative).resolve()
        if not candidate.is_relative_to(directory) or candidate.suffix != ".parquet":
            raise ValueError(f"invalid shard path: {relative}")
        if candidate.stat().st_size != metadata["size_bytes"] or sha256_file(candidate) != metadata["sha256"]:
            raise ValueError(f"shard integrity mismatch: {relative}")
    audit_integrity = manifest.get("audit_integrity")
    if not isinstance(audit_integrity, dict) or set(audit_integrity) != {
        "rejections.jsonl", "exact_duplicates.jsonl", "quality_report.json",
    }:
        raise ValueError("manifest has an incomplete audit_integrity index")
    for relative, metadata in audit_integrity.items():
        candidate = (directory / relative).resolve()
        if not candidate.is_relative_to(directory) or candidate.suffix not in (".json", ".jsonl"):
            raise ValueError(f"invalid audit path: {relative}")
        if candidate.stat().st_size != metadata["size_bytes"] or sha256_file(candidate) != metadata["sha256"]:
            raise ValueError(f"audit integrity mismatch: {relative}")
    cross_split = manifest.get("quality_report", {}).get("exact_duplicates", {}).get("cross_split", 0)
    if reject_cross_split and cross_split:
        raise ValueError(f"{cross_split} exact duplicates cross dataset splits")
    return {"dataset": manifest["name"], "verified_shards": len(expected), "status": "ok"}


def near_duplicate_review(
    dataset_dir: str | Path, *, threshold: float = 0.85, max_docs: int = 1000,
    max_pairs: int = 1000, min_chars: int = 20, max_chars: int = 10000,
) -> dict:
    """Opt-in, bounded character-shingle pilot; never removes source records.

    This quadratic pilot is for calibrating a candidate threshold with human
    review. It deliberately refuses a corpus larger than max_docs.
    """
    import pyarrow.parquet as pq

    if not isinstance(threshold, (float, int)) or not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if any(type(value) is not int or value < 1 for value in (max_docs, max_pairs, min_chars, max_chars)):
        raise ValueError("max_docs, max_pairs, min_chars, and max_chars must be positive integers")
    if max_docs > 5000 or max_chars > 100000:
        raise ValueError("pilot limits are max_docs <= 5000 and max_chars <= 100000")
    directory = Path(dataset_dir).resolve()
    verify_manifest(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    documents = []
    skipped_short = skipped_long = 0
    for split, info in manifest["splits"].items():
        for shard in info["shards"]:
            for batch in pq.ParquetFile(directory / shard).iter_batches(
                batch_size=1024, columns=["text", "sample_id", "normalized_sha256"],
            ):
                for row in batch.to_pylist():
                    text = unicodedata.normalize("NFC", row["text"].replace("\r\n", "\n").replace("\r", "\n"))
                    if len(text) < min_chars:
                        skipped_short += 1
                        continue
                    if len(text) > max_chars:
                        skipped_long += 1
                        continue
                    if len(documents) >= max_docs:
                        raise ValueError("near-duplicate pilot exceeds max_docs; use a smaller input dataset")
                    shingles = {text[index:index + 5] for index in range(max(1, len(text) - 4))}
                    documents.append((row["sample_id"], row["normalized_sha256"], split, shingles))
    top_pairs = []
    candidates = 0
    for index, left in enumerate(documents):
        for right in documents[index + 1:]:
            if left[1] == right[1]:
                continue  # Exact duplicates are in exact_duplicates.jsonl.
            overlap = len(left[3] & right[3])
            similarity = overlap / (len(left[3]) + len(right[3]) - overlap)
            if similarity < threshold:
                continue
            candidates += 1
            pair = (similarity, left[0], right[0], left[2], right[2])
            if len(top_pairs) < max_pairs:
                heapq.heappush(top_pairs, pair)
            elif pair > top_pairs[0]:
                heapq.heapreplace(top_pairs, pair)
    with (directory / "near_duplicate_review.jsonl").open("w", encoding="utf-8") as stream:
        for similarity, first_id, second_id, first_split, second_split in sorted(top_pairs, reverse=True):
            stream.write(json.dumps({
                "first_sample_id": first_id, "second_sample_id": second_id,
                "first_split": first_split, "second_split": second_split,
                "cross_split": first_split != second_split,
                "character_5gram_jaccard": similarity,
                "manual_review_required": True,
            }) + "\n")
    report = {
        "method": "character-5gram-jaccard-experimental",
        "threshold": threshold, "compared_documents": len(documents),
        "skipped_short": skipped_short, "skipped_long": skipped_long,
        "candidate_pairs": candidates, "review_pairs": len(top_pairs),
        "review_truncated": candidates > len(top_pairs),
        "auto_removed": 0, "manual_review_required": True,
        "review_file": "near_duplicate_review.jsonl",
    }
    (directory / "near_duplicate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def summarize_quality(output_dir: str | Path) -> dict:
    """Measure domain proportions before filtering and after each cleaning step."""
    root = Path(output_dir).resolve()
    manifests = [root / "manifest.json"] if (root / "manifest.json").is_file() else sorted(root.glob("*/manifest.json"))
    if not manifests:
        raise ValueError(f"no converted dataset manifests found in {root}")
    domains = {}
    datasets = []
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        quality = manifest["quality_report"]
        domain = quality["domain"]
        row = domains.setdefault(domain, {
            "rows_before_filter": 0, "rows_after_quality_rules": 0, "rows_after_exact_dedup": 0,
        })
        row["rows_before_filter"] += quality["rows_read"]
        row["rows_after_quality_rules"] += quality["rows_after_quality_rules"]
        row["rows_after_exact_dedup"] += quality["rows_after_exact_dedup"]
        datasets.append({"name": manifest["name"], "domain": domain, "cleaning_fingerprint": manifest["cleaning_fingerprint"]})
    totals = {
        key: sum(row[key] for row in domains.values())
        for key in ("rows_before_filter", "rows_after_quality_rules", "rows_after_exact_dedup")
    }
    for row in domains.values():
        for key, total in totals.items():
            row[key.replace("rows_", "share_")] = row[key] / total if total else 0.0
    return {"datasets": datasets, "totals": totals, "domains": dict(sorted(domains.items()))}
