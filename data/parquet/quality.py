"""Conservative corpus quality rules and verifiable Parquet provenance.

The default rule set does not reject readable text. Thresholds must be chosen
per domain after reviewing a sample of both accepted and rejected records.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import random
import sqlite3
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from uuid import uuid4
from filelock import FileLock

from data.text_fields import lookup_field, valid_names
from data.text_signals import count_control_characters, has_visible_text
from nanochat.training_routes.admission import parse_training_row

NORMALIZATION_VERSION = "nfc-newlines-v1"
RULESET_VERSION = "explicit-thresholds-v2"
FULL_SCAN_METHOD = "character-5gram-jaccard-prefix-full-scan-v2"
RULE_KEYS = frozenset({"min_chars", "max_chars", "max_replacement_ratio", "max_control_ratio",
                       "required_text_columns"})


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remaining_cross_split_count(exact_report: Mapping) -> int:
    """Distinguish duplicates found during conversion from rows left in shards."""
    if not isinstance(exact_report, Mapping):
        raise ValueError("manifest has invalid exact duplicate audit")
    detected = exact_report.get("cross_split", 0)
    if type(detected) is not int or detected < 0:
        raise ValueError("manifest has invalid exact cross-split audit")
    if exact_report.get("policy") == "drop":
        total, dropped = exact_report.get("total"), exact_report.get("dropped")
        if (type(total) is not int or type(dropped) is not int or total < detected
                or dropped != total or
                ("remaining_cross_split" in exact_report
                 and exact_report["remaining_cross_split"] != 0)):
            raise ValueError("manifest has incomplete exact duplicate removal")
        return 0
    if ("remaining_cross_split" in exact_report
            and exact_report["remaining_cross_split"] != detected):
        raise ValueError("manifest has inconsistent exact cross-split audit")
    return detected


def _character_shingles(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return {normalized[index:index + 5] for index in range(max(1, len(normalized) - 4))}


def _shingle_prefix(shingles: set[str], threshold: float | Fraction, order=None) -> list[str]:
    # If Jaccard >= t, the first shared shingle must occur within both
    # globally ordered prefixes of length |S| - ceil(t*|S|) + 1.
    ordered = sorted(shingles, key=order)
    ratio = threshold if isinstance(threshold, Fraction) else Fraction(str(threshold))
    minimum = (ratio.numerator * len(ordered) + ratio.denominator - 1) // ratio.denominator
    return ordered[:len(ordered) - minimum + 1]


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
        if key == "required_text_columns":
            if not valid_names(value):
                raise ValueError("quality_rules.required_text_columns must contain distinct, non-empty column names")
        elif key in ("min_chars", "max_chars"):
            if type(value) is not int or value < 0:
                raise ValueError(f"quality_rules.{key} must be a nonnegative integer")
        elif type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError(f"quality_rules.{key} must be between 0 and 1")
    if checked.get("min_chars", 0) > checked.get("max_chars", float("inf")):
        raise ValueError("quality_rules.min_chars cannot exceed max_chars")
    return checked


def evaluate_quality(text: str, rules: Mapping, *, raw=None) -> list[dict]:
    """Return every triggered reason, rather than the first matching reason."""
    reasons = []
    if "required_text_columns" in rules:
        # The reader has already rejected absent and non-string fields. A
        # remaining null or blank can otherwise disappear during joining.
        if not isinstance(raw, Mapping):
            raise ValueError("required_text_columns needs a record with named fields")
        empty = [name for name in rules["required_text_columns"]
                 if not has_visible_text(lookup_field(raw, name) or "")]
        if empty:
            reasons.append({"rule_id": "required_text_columns", "empty_columns": empty})
    length = len(text)
    if "min_chars" in rules and length < rules["min_chars"]:
        reasons.append({"rule_id": "min_chars", "observed": length, "threshold": rules["min_chars"]})
    if "max_chars" in rules and length > rules["max_chars"]:
        reasons.append({"rule_id": "max_chars", "observed": length, "threshold": rules["max_chars"]})
    if length:
        for key in ("max_replacement_ratio", "max_control_ratio"):
            if key not in rules:
                continue
            count = text.count("\ufffd") if key == "max_replacement_ratio" else count_control_characters(text)
            observed = count / length
            if observed > rules[key]:
                reasons.append({"rule_id": key, "observed": observed, "threshold": rules[key]})
    return reasons


def listed_shards(splits):
    """Reject repeated or misplaced paths before comparing the inventory as a set."""
    if not isinstance(splits, dict) or not splits:
        raise ValueError("manifest has invalid splits")
    listed = set()
    for split, info in splits.items():
        if not split or not isinstance(info, dict) or not isinstance(info.get("shards"), list):
            raise ValueError(f"manifest has invalid shard list for {split}")
        for shard in info["shards"]:
            if not isinstance(shard, str) or shard in listed or not shard.startswith(split + "/"):
                raise ValueError(f"Duplicate or misplaced shard in {split}: {shard}")
            listed.add(shard)
    return listed


def _verify_file_integrity(path, metadata, label, *, hash_file=sha256_file, raw=None):
    size = path.stat().st_size if raw is None else len(raw)
    if (not isinstance(metadata, dict) or type(metadata.get("size_bytes")) is not int
            or metadata["size_bytes"] != size
            or metadata.get("sha256") != (hash_file(path) if raw is None else sha256_bytes(raw))):
        raise ValueError(f"{label} integrity mismatch: {path}")


def verify_quality_report(directory, manifest):
    path = directory / "quality_report.json"
    audits = manifest.get("audit_integrity")
    if not isinstance(audits, dict) or path.name not in audits:
        raise ValueError("manifest has no audit_integrity index")
    if not path.resolve().is_relative_to(directory):
        raise ValueError("Invalid quality report path")
    raw = path.read_bytes()
    _verify_file_integrity(path, audits[path.name], "audit", raw=raw)
    report = parse_training_row(raw)
    # Python equality treats true, 1 and 1.0 as equal, even inside nested maps.
    if json.dumps(report, sort_keys=True) != json.dumps(manifest.get("quality_report"), sort_keys=True):
        raise ValueError("Manifest quality_report differs from verified quality_report.json")


def _verify_row_counts(manifest, shard_rows):
    """Compare the published row counts against the verified Parquet footers."""
    report = manifest["quality_report"]
    by_split = report.get("by_split", {})
    if not isinstance(by_split, dict) or set(by_split) - set(manifest["splits"]) - {"unassigned"}:
        raise ValueError("invalid quality_report/by_split")

    def require(count, expected, label):
        if type(count) is not int or count != expected:
            raise ValueError(f"row count mismatch: {label}")

    rejected_total = 0
    for split, counts in by_split.items():
        n = counts.get("rows_rejected") if isinstance(counts, dict) else None
        if type(n) is not int or n < 0:
            raise ValueError(f"invalid row count: {split}/rows_rejected")
        rejected_total += n
        if split == "unassigned":
            require(counts.get("rows_accepted"), 0, split)
    for split, info in manifest["splits"].items():
        count = sum(shard_rows[path] for path in info["shards"])
        require(info.get("rows"), count, split)
        counts = by_split.get(split, {})
        require(counts.get("rows_accepted"), count, f"quality_report/{split}")
        if "rows_read" in counts:
            require(counts["rows_read"], count + counts["rows_rejected"], f"{split}/rows_read")
    total = sum(shard_rows.values())
    require(report.get("rows_accepted"), total, "rows_accepted")
    rejected = report.get("rows_rejected")
    if type(rejected) is not int or rejected < 0:
        raise ValueError("invalid row count: rows_rejected")
    require(rejected, rejected_total, "by_split/rows_rejected")
    require(manifest.get("rows_skipped"), rejected, "rows_skipped")
    require(report.get("rows_read"), total + rejected, "quality_report/rows_read")
    require(manifest.get("rows_read"), total + rejected, "rows_read")


SPLIT_IDENTITY_FIELDS = ("group_id", "source_document_id")


def _split_identity_audit(directory, splits):
    """Count represented identities and conflicts without retaining rows in memory."""
    import pyarrow.parquet as pq

    represented_rows = Counter()
    populated_rows = Counter()
    with tempfile.TemporaryDirectory(prefix="nanochat-split-audit-") as temporary_dir:
        index = Path(temporary_dir) / "identities.sqlite3"
        with closing(sqlite3.connect(index)) as connection, connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA cache_size=-16384")
            connection.execute(
                "CREATE TABLE identities (field TEXT, id TEXT, split TEXT NOT NULL, conflict INTEGER DEFAULT 0, "
                "PRIMARY KEY (field, id)) WITHOUT ROWID"
            )
            for split, info in splits.items():
                for shard in info["shards"]:
                    with pq.ParquetFile(directory / shard) as parquet:
                        available = set(parquet.schema_arrow.names)
                        columns = [name for name in SPLIT_IDENTITY_FIELDS if name in available]
                        if not columns:
                            continue
                        for batch in parquet.iter_batches(batch_size=4096, columns=columns):
                            for name, values in batch.to_pydict().items():
                                populated_rows[name] += sum(value is not None for value in values)
                                identities = [str(value).strip() for value in values
                                              if type(value) in (str, int) and str(value).strip() and "\0" not in str(value)]
                                represented_rows[name] += len(identities)
                                connection.executemany(
                                    "INSERT INTO identities (field, id, split) VALUES (?, ?, ?) "
                                    "ON CONFLICT (field, id) DO UPDATE SET conflict = 1 "
                                    "WHERE split != excluded.split AND conflict = 0",
                                    ((name, identity, split) for identity in identities),
                                )
            conflicts = dict(connection.execute(
                "SELECT field, count(*) FROM identities WHERE conflict = 1 GROUP BY field"
            ))
    total = sum(info["rows"] for info in splits.values())
    return {
        "group_cross_split_count": conflicts.get("group_id", 0),
        "group_audit_available": 0 < represented_rows["group_id"] == total,
        "document_cross_split_count": conflicts.get("source_document_id", 0),
        "document_audit_available": 0 < represented_rows["source_document_id"] == total,
        "represented_rows": {field: represented_rows[field] for field in SPLIT_IDENTITY_FIELDS},
        "populated_rows": {field: populated_rows[field] for field in SPLIT_IDENTITY_FIELDS},
        "total_rows": total,
    }


def verify_manifest(dataset_dir: str | Path, *, reject_cross_split: bool = False,
                    require_split_identities: bool | None = None, identity_exemptions=(), shard_sha256=None) -> dict:
    """Read every shard and compare its bytes and size with the manifest.

    Cross-split admission requires complete identities by default. Conversion
    callers can explicitly request conflict checks on partial lineage.
    This detects accidental mutation; SHA256 does not authenticate a manifest
    against a malicious actor who can rewrite both it and the data.
    """
    import pyarrow.parquet as pq
    from nanochat.dataset_isolation import shard_stat

    if require_split_identities is None:
        require_split_identities = reject_cross_split
    exemptions = set(identity_exemptions)
    if exemptions - set(SPLIT_IDENTITY_FIELDS) or (exemptions and not require_split_identities):
        raise ValueError("Identity exemptions are only allowed for known fields in strict split verification")
    reject_cross_split = reject_cross_split or require_split_identities

    directory = Path(dataset_dir).resolve()
    shard_sha256 = sha256_file if shard_sha256 is None else shard_sha256
    manifest_path = directory / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = parse_training_row(manifest_bytes)
    if not isinstance(manifest.get("name"), str) or not manifest["name"]:
        raise ValueError("manifest has no dataset name")
    expected = manifest.get("shard_integrity")
    if not isinstance(expected, dict):
        raise ValueError("manifest has no shard_integrity index")
    listed = listed_shards(manifest.get("splits"))
    if set(expected) != listed:
        raise ValueError("shard_integrity does not match listed shards")
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*.parquet")}
    if actual != listed:
        raise ValueError("Parquet files on disk do not match listed shards")
    shard_rows = {}
    snapshots = {}
    physical_shards = set()
    for relative, metadata in expected.items():
        logical = directory / relative
        candidate = logical.resolve()
        if not candidate.is_relative_to(directory) or candidate.suffix != ".parquet":
            raise ValueError(f"invalid shard path: {relative}")
        if reject_cross_split:
            state = shard_stat(logical)
            if candidate != logical or state[:2] in physical_shards:
                raise ValueError(f"Parquet shard aliases another path: {relative}")
            physical_shards.add(state[:2])
            snapshots[logical] = state
        _verify_file_integrity(candidate, metadata, "shard", hash_file=shard_sha256)
        count = pq.read_metadata(candidate).num_rows
        if "rows" in metadata and (type(metadata["rows"]) is not int or metadata["rows"] != count):
            raise ValueError(f"row count mismatch: {relative}")
        shard_rows[relative] = count
    audit_integrity = manifest.get("audit_integrity")
    if not isinstance(audit_integrity, dict) or set(audit_integrity) != {
        "rejections.jsonl", "exact_duplicates.jsonl", "quality_report.json",
    }:
        raise ValueError("manifest has an incomplete audit_integrity index")
    verify_quality_report(directory, manifest)
    _verify_row_counts(manifest, shard_rows)
    for relative, metadata in audit_integrity.items():
        if relative == "quality_report.json":
            continue
        candidate = (directory / relative).resolve()
        if not candidate.is_relative_to(directory) or candidate.suffix not in (".json", ".jsonl"):
            raise ValueError(f"invalid audit path: {relative}")
        _verify_file_integrity(candidate, metadata, "audit")
    exact = manifest["quality_report"].get("exact_duplicates", {})
    cross_split = remaining_cross_split_count(exact)
    if reject_cross_split and "cross_split" not in exact:
        raise ValueError("Missing exact cross-split audit")
    if reject_cross_split and cross_split:
        raise ValueError(f"{cross_split} exact duplicates cross dataset splits")
    if reject_cross_split:
        identities = _split_identity_audit(directory, manifest["splits"])
        for kind in ("group", "document"):
            if conflicts := identities[f"{kind}_cross_split_count"]:
                raise ValueError(f"Source {kind} identity crosses dataset splits ({conflicts} conflicting IDs)")
        if (manifest_path.read_bytes() != manifest_bytes
                or {path.relative_to(directory).as_posix() for path in directory.rglob("*.parquet")} != listed
                or any(path.resolve() != path or shard_stat(path) != state for path, state in snapshots.items())):
            raise ValueError("Dataset changed during split identity verification")
    result = {"dataset": manifest["name"], "verified_shards": len(expected), "status": "ok"}
    if require_split_identities:
        total = identities["total_rows"]
        covered = identities["represented_rows"]
        if not total:
            raise ValueError("Strict split identity audit requires a nonempty corpus")
        for field in SPLIT_IDENTITY_FIELDS:
            if field in exemptions:
                if populated := identities["populated_rows"][field]:
                    raise ValueError(f"Identity exemption for {field} requires the field to be absent in all rows: "
                                     f"{populated}/{total} rows contain a value")
            elif covered[field] != total:
                raise ValueError(f"Incomplete split identity coverage for {field}: {covered[field]}/{total} rows")
        result["split_identities"] = {"total_rows": total, "represented_rows": covered,
                                      "exemptions": sorted(exemptions)}
    return result


def _publish_near_review(directory, staged_candidates, report):
    candidates = directory / "near_duplicate_review.jsonl"
    report_path = directory / "near_duplicate_report.json"
    with FileLock(directory / ".nanochat-near.lock"):
        if any(path.exists() or path.is_symlink() for path in (candidates, report_path)):
            raise FileExistsError("near-duplicate report already exists for this dataset version")
        report.update(review_file=candidates.name, review_candidates_sha256=sha256_file(staged_candidates))
        staged_report = staged_candidates.with_suffix(".json")
        with staged_report.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged_candidates, candidates)
        try:
            os.link(staged_report, report_path)
        except BaseException:
            candidates.unlink()
            raise
        finally:
            staged_report.unlink(missing_ok=True)
    return report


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
    manifest = parse_training_row((directory / "manifest.json").read_text(encoding="utf-8"))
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
                    shingles = _character_shingles(text)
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
    report = {
        "method": "character-5gram-jaccard-experimental",
        "source_manifest_sha256": sha256_file(directory / "manifest.json"),
        "threshold": threshold, "max_docs": max_docs, "max_pairs": max_pairs,
        "min_chars": min_chars, "max_chars": max_chars,
        "compared_documents": len(documents),
        "skipped_short": skipped_short, "skipped_long": skipped_long,
        "candidate_pairs": candidates, "review_pairs": len(top_pairs),
        "review_truncated": candidates > len(top_pairs),
        "auto_removed": 0, "manual_review_required": True,
    }
    with tempfile.TemporaryDirectory(dir=directory, prefix=".near-review-") as stage:
        candidates_path = Path(stage) / "candidates.jsonl"
        with candidates_path.open("x", encoding="utf-8") as stream:
            for similarity, first_id, second_id, first_split, second_split in sorted(top_pairs, reverse=True):
                stream.write(json.dumps({
                    "first_sample_id": first_id, "second_sample_id": second_id,
                    "first_split": first_split, "second_split": second_split,
                    "cross_split": first_split != second_split,
                    "character_5gram_jaccard": similarity,
                    "manual_review_required": True,
                }) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return _publish_near_review(directory, candidates_path, report)


def near_duplicate_full_scan(
    dataset_dir: str | Path, *, threshold: float = 0.85,
    max_docs: int = 10_000_000, max_pairs: int = 1000,
    max_chars: int = 100_000, max_index_docs: int = 50_000,
    max_index_postings: int = 5_000_000,
    max_index_shingles: int = 5_000_000,
    max_candidate_comparisons: int = 10_000_000,
    output_dir: str | Path | None = None,
) -> dict:
    """Scan all cross-split pairs using an exact-recall Jaccard prefix filter.

    Only val/test shingles are retained; train rows stream through the index.
    Every accepted candidate is scored with exact 5-gram Jaccard. Any resource
    ceiling aborts before a report is published, so a partial scan cannot pass
    split-audit. The candidate list itself may be capped for manual review;
    that is reported as truncated and likewise cannot pass split-audit.
    """
    import pyarrow.parquet as pq
    from nanochat.dataset_isolation import checked_sha256, shard_stat

    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not 0 < threshold <= 1):
        raise ValueError("threshold must be in (0, 1]")
    limits = (max_docs, max_pairs, max_chars, max_index_docs,
              max_index_postings, max_index_shingles, max_candidate_comparisons)
    if any(type(value) is not int or value < 1 for value in limits):
        raise ValueError("full-scan resource limits must be positive integers")
    directory = Path(dataset_dir).resolve()
    manifest_path = directory / "manifest.json"
    manifest_digest, manifest_stamp = checked_sha256(manifest_path)
    manifest = parse_training_row(manifest_path.read_text(encoding="utf-8"))
    inventory = listed_shards(manifest.get("splits"))
    stamps = {shard: shard_stat(directory / shard) for shard in inventory}
    verify_manifest(directory)
    if not {"train", "val", "test"}.issubset(manifest["splits"]):
        raise ValueError("full-scan requires train, val and test splits")
    output = directory if output_dir is None else Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    candidate_path = output / "near_duplicate_review.jsonl"
    report_path = output / "near_duplicate_report.json"
    if candidate_path.exists() or report_path.exists():
        raise FileExistsError("near-duplicate report already exists for this dataset version")

    heldout = []
    postings = defaultdict(list)
    posting_count = shingle_count = compared = comparisons = candidates = written = 0
    temporary = output / f".near_duplicate_review.{uuid4().hex}.tmp"
    ratio = Fraction(str(threshold))
    # Any fixed order gives the same prefix-filter recall. Visit rare held-out
    # shingles first so common Wikipedia phrases do not flood the candidate set.
    frequency = Counter()
    frequency_rows = frequency_entries = 0
    for split in ("val", "test"):
        for shard in manifest["splits"][split]["shards"]:
            with pq.ParquetFile(directory / shard) as parquet:
                for batch in parquet.iter_batches(batch_size=1024, columns=["text"]):
                    for text in batch.column(0).to_pylist():
                        if not isinstance(text, str) or not text or len(text) > max_chars:
                            raise ValueError("full-scan encountered empty or oversized text")
                        frequency_rows += 1
                        shingles = _character_shingles(text)
                        frequency_entries += len(shingles)
                        if frequency_rows > max_index_docs:
                            raise ValueError("full-scan held-out prefix order exceeds max_index_docs")
                        if frequency_entries > max_index_shingles:
                            raise ValueError("full-scan held-out prefix order exceeds max_index_shingles")
                        frequency.update(shingles)

    def shingle_order(shingle):
        return frequency[shingle], shingle

    try:
        with temporary.open("x", encoding="utf-8") as review_stream:
            for split in ("val", "test", "train"):
                for shard in manifest["splits"][split]["shards"]:
                    for batch in pq.ParquetFile(directory / shard).iter_batches(
                            batch_size=1024, columns=["text", "sample_id", "normalized_sha256"]):
                        for row in batch.to_pylist():
                            compared += 1
                            if compared > max_docs:
                                raise ValueError("full-scan exceeds max_docs")
                            text = row["text"]
                            if not isinstance(text, str) or not text or len(text) > max_chars:
                                raise ValueError("full-scan encountered empty or oversized text")
                            shingles = _character_shingles(text)
                            prefix = _shingle_prefix(shingles, ratio, shingle_order)
                            candidate_ids = set()
                            for shingle in prefix:
                                candidate_ids.update(postings.get(shingle, ()))
                            for index in sorted(candidate_ids):
                                other = heldout[index]
                                if other["split"] == split or other["digest"] == row["normalized_sha256"]:
                                    continue  # Same-split and exact repeats have separate audits.
                                comparisons += 1
                                if comparisons > max_candidate_comparisons:
                                    raise ValueError("full-scan exceeds max_candidate_comparisons")
                                other_size = len(other["shingles"])
                                size = len(shingles)
                                if min(size, other_size) * ratio.denominator < max(size, other_size) * ratio.numerator:
                                    continue
                                overlap = len(shingles & other["shingles"])
                                union = size + other_size - overlap
                                if overlap * ratio.denominator < union * ratio.numerator:
                                    continue
                                similarity = overlap / union
                                candidates += 1
                                if written < max_pairs:
                                    review_stream.write(json.dumps({
                                        "first_sample_id": other["sample_id"],
                                        "second_sample_id": row["sample_id"],
                                        "first_split": other["split"], "second_split": split,
                                        "cross_split": True,
                                        "character_5gram_jaccard": similarity,
                                        "manual_review_required": True,
                                    }) + "\n")
                                    written += 1
                            if split != "train":
                                if len(heldout) >= max_index_docs:
                                    raise ValueError("full-scan exceeds max_index_docs")
                                shingle_count += len(shingles)
                                if shingle_count > max_index_shingles:
                                    raise ValueError("full-scan exceeds max_index_shingles")
                                index = len(heldout)
                                heldout.append({"sample_id": row["sample_id"],
                                                "digest": row["normalized_sha256"],
                                                "split": split, "shingles": shingles})
                                for shingle in prefix:
                                    posting_count += 1
                                    if posting_count > max_index_postings:
                                        raise ValueError("full-scan exceeds max_index_postings")
                                    postings[shingle].append(index)
            review_stream.flush()
            os.fsync(review_stream.fileno())
        expected_rows = sum(info["rows"] for info in manifest["splits"].values())
        if compared != expected_rows:
            raise ValueError("full-scan did not cover every manifest row")
        if (checked_sha256(manifest_path) != (manifest_digest, manifest_stamp)
                or {path.relative_to(directory).as_posix() for path in directory.rglob("*.parquet")} != inventory
                or any(shard_stat(directory / shard) != stamp for shard, stamp in stamps.items())):
            raise ValueError("Dataset changed during the full near-duplicate scan")
        report = {
            "method": FULL_SCAN_METHOD,
            "prefix_order": "held-out-document-frequency-then-lexical",
            "source_manifest_sha256": manifest_digest,
            "threshold": threshold, "max_docs": max_docs, "max_pairs": max_pairs,
            "min_chars": 1, "max_chars": max_chars,
            "max_index_docs": max_index_docs,
            "max_index_postings": max_index_postings,
            "max_index_shingles": max_index_shingles,
            "max_candidate_comparisons": max_candidate_comparisons,
            "compared_documents": compared, "heldout_index_docs": len(heldout),
            "heldout_index_postings": posting_count,
            "heldout_index_shingles": shingle_count,
            "candidate_comparisons": comparisons,
            "skipped_short": 0, "skipped_long": 0,
            "candidate_pairs": candidates, "review_pairs": written,
            "review_truncated": candidates > written,
            "status": "INCOMPLETE" if candidates > written else "NEEDS_REVIEW" if candidates else "PASS",
            "auto_removed": 0, "manual_review_required": True,
        }
        return _publish_near_review(output, temporary, report)
    finally:
        temporary.unlink(missing_ok=True)
        temporary.with_suffix(".json").unlink(missing_ok=True)


def audit_split_contamination(
    dataset_dir: str | Path, *, review_file: str | Path | None = None,
) -> dict:
    """Audit exact and reviewed near duplicates against a verified split manifest.

    A near-duplicate pilot is deliberately incomplete when it skipped documents
    or truncated candidate pairs. Such a report cannot certify its split.
    Review labels are kept separately from the immutable candidate report.
    """
    directory = Path(dataset_dir).resolve()
    verify_manifest(directory)
    manifest_path = directory / "manifest.json"
    manifest = parse_training_row(manifest_path.read_text(encoding="utf-8"))
    fingerprint = sha256_file(manifest_path)
    exact_report = manifest.get("quality_report", {}).get("exact_duplicates", {})
    exact = remaining_cross_split_count(exact_report)

    identities = _split_identity_audit(directory, manifest["splits"])

    near_report_path = directory / "near_duplicate_report.json"
    near_available = near_report_path.is_file()
    candidates: dict[tuple[str, str], dict] = {}
    near_report = None
    review_file_rows = 0
    if near_available:
        near_report = parse_training_row(near_report_path.read_text(encoding="utf-8"))
        if near_report.get("review_file") != "near_duplicate_review.jsonl":
            raise ValueError("near-duplicate report has an invalid candidate file")
        if near_report.get("source_manifest_sha256") != fingerprint:
            raise ValueError("near-duplicate report is stale for this dataset manifest")
        candidate_path = directory / near_report.get("review_file", "")
        if not candidate_path.is_file() or sha256_file(candidate_path) != near_report.get("review_candidates_sha256"):
            raise ValueError("near-duplicate candidate file does not match its report")
        with candidate_path.open("r", encoding="utf-8") as candidate_stream:
            for line in candidate_stream:
                review_file_rows += 1
                candidate = parse_training_row(line)
                first, second = candidate.get("first_split"), candidate.get("second_split")
                if (not all(isinstance(s, str) and s in manifest["splits"] for s in (first, second))
                        or candidate.get("cross_split") is not (first != second)):
                    raise ValueError("invalid near-duplicate candidate split")
                if not candidate["cross_split"]:
                    continue
                key = (candidate.get("first_sample_id"), candidate.get("second_sample_id"))
                if not all(isinstance(s, str) and s for s in key) or key[0] == key[1]:
                    raise ValueError("invalid near-duplicate candidate identifiers")
                if key in candidates:
                    raise ValueError("near-duplicate report repeats a candidate pair")
                candidates[key] = candidate

    decisions: dict[tuple[str, str], str] = {}
    review_hash = None
    if review_file is not None:
        if not near_available:
            raise ValueError("run near-duplicates before supplying human review labels")
        review_path = Path(review_file).resolve()
        if review_path == (directory / near_report["review_file"]).resolve():
            raise ValueError("keep human review labels separate from generated candidates")
        review_hash = sha256_file(review_path)
        with review_path.open("r", encoding="utf-8") as review_stream:
            for line in review_stream:
                if not line.strip():
                    continue
                row = parse_training_row(line)
                key = (row.get("first_sample_id"), row.get("second_sample_id"))
                if not all(isinstance(s, str) for s in key) or key not in candidates or key in decisions:
                    raise ValueError("unknown or duplicate near-duplicate review pair")
                decision = row.get("decision")
                if decision not in ("distinct", "leakage"):
                    raise ValueError("review decision must be 'distinct' or 'leakage'")
                decisions[key] = decision
    reviewed_distinct = sum(value == "distinct" for value in decisions.values())
    reviewed_leakage = sum(value == "leakage" for value in decisions.values())
    pending = len(candidates) - len(decisions)
    near_method = near_report.get("method") if near_report is not None else None
    near_parameters_valid = bool(
        near_report is not None
        and near_method in ("character-5gram-jaccard-experimental",
                            "character-5gram-jaccard-prefix-full-scan-v1", FULL_SCAN_METHOD)
        and isinstance(near_report.get("threshold"), (int, float))
        and not isinstance(near_report["threshold"], bool)
        and math.isfinite(near_report["threshold"])
        and 0 < near_report["threshold"] <= 0.85
        and all(type(near_report.get(key)) is int and near_report[key] > 0
                for key in ("max_docs", "max_pairs", "min_chars", "max_chars"))
        and near_report["min_chars"] <= near_report["max_chars"]
        and type(near_report.get("compared_documents")) is int
        and 0 < near_report["compared_documents"] <= near_report["max_docs"]
        and type(near_report.get("candidate_pairs")) is int
        and type(near_report.get("review_pairs")) is int
        and near_report["candidate_pairs"] >= 0
        and near_report["review_pairs"] >= 0
        and near_report["review_pairs"] <= near_report["max_pairs"]
        and near_report["review_pairs"] == review_file_rows
        and (
            (near_method == "character-5gram-jaccard-experimental"
             and near_report["max_docs"] <= 5000
             and near_report["max_chars"] <= 100000)
            or
            (near_method in ("character-5gram-jaccard-prefix-full-scan-v1", FULL_SCAN_METHOD)
             and near_report["min_chars"] == 1
             and all(type(near_report.get(key)) is int and near_report[key] > 0
                     for key in ("max_index_docs", "max_index_postings", "max_index_shingles",
                                 "max_candidate_comparisons"))
             and type(near_report.get("heldout_index_docs")) is int
             and near_report["heldout_index_docs"] == sum(
                 info["rows"] for split, info in manifest["splits"].items()
                 if split in ("val", "test"))
             and near_report["heldout_index_docs"] <= near_report["max_index_docs"]
             and type(near_report.get("heldout_index_postings")) is int
             and 0 <= near_report["heldout_index_postings"] <= near_report["max_index_postings"]
             and type(near_report.get("heldout_index_shingles")) is int
             and 0 <= near_report["heldout_index_shingles"] <= near_report["max_index_shingles"]
             and type(near_report.get("candidate_comparisons")) is int
             and 0 <= near_report["candidate_comparisons"] <= near_report["max_candidate_comparisons"])
        )
    )
    near_scope_complete = bool(
        near_report is not None
        and near_method != "character-5gram-jaccard-prefix-full-scan-v1"
        and near_parameters_valid
        and near_report.get("compared_documents") == sum(
            info["rows"] for info in manifest["splits"].values())
        and near_report["candidate_pairs"] == near_report["review_pairs"]
        and near_report.get("review_truncated") is False
        and all(type(near_report.get(k)) is int and near_report[k] == 0
                for k in ("skipped_short", "skipped_long"))
    )
    failed = bool(
        exact or identities["group_cross_split_count"] or identities["document_cross_split_count"] or reviewed_leakage
    )
    complete = near_scope_complete and (identities["group_audit_available"] or identities["document_audit_available"])
    status = "fail" if failed else ("pass" if complete and pending == 0 else "needs_review")
    return {
        "schema_version": 1,
        "dataset": manifest["name"],
        "source_manifest_sha256": fingerprint,
        "exact_cross_split_count": exact,
        "exact_cross_split_detected_count": exact_report.get("cross_split", 0),
        **identities,
        "near_cross_split_candidates": len(candidates),
        "near_reviewed_distinct": reviewed_distinct,
        "near_reviewed_leakage": reviewed_leakage,
        "near_pending_review": pending,
        "near_scope_complete": near_scope_complete,
        "near_method": near_method,
        "near_threshold": near_report.get("threshold") if near_report is not None else None,
        "near_report_sha256": sha256_file(near_report_path) if near_available else None,
        "review_file": str(review_path) if review_file is not None else None,
        "review_sha256": review_hash,
        "status": status,
        "passed": status == "pass",
    }


def sample_quality_review(
    dataset_dir: str | Path, output_file: str | Path, *, per_group: int = 20,
    seed: int = 42, include_accepted_text: bool = False,
) -> dict:
    """Sample accepted and rejected rows independently within each domain.

    Rejected rows retain a source position and hashes, but the converter does
    not store their text. Reviewers can find the original record by source
    file and position.
    No error rate is inferred before human labels exist.
    """
    import pyarrow.parquet as pq

    if type(per_group) is not int or per_group < 1:
        raise ValueError("per_group must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    directory = Path(dataset_dir).resolve()
    output = Path(output_file).resolve()
    verify_manifest(directory)
    manifest = parse_training_row((directory / "manifest.json").read_text(encoding="utf-8"))
    protected = {
        directory / "manifest.json", directory / "rejections.jsonl",
        directory / "exact_duplicates.jsonl", directory / "quality_report.json",
    }
    protected.update(directory / shard for split in manifest["splits"].values()
                     for shard in split["shards"])
    if output in protected:
        raise ValueError("review output cannot overwrite a converted dataset or audit file")
    if output.exists():
        raise FileExistsError(f"review output already exists: {output}")
    rng = random.Random(seed)
    strata: dict[tuple[str, str], dict] = {}

    def consider(row: dict) -> None:
        key = (row["domain"], row["decision"])
        stratum = strata.setdefault(key, {"population": 0, "selected": []})
        stratum["population"] += 1
        count = stratum["population"]
        selected = stratum["selected"]
        if len(selected) < per_group:
            selected.append(row)
        else:
            index = rng.randrange(count)
            if index < per_group:
                selected[index] = row

    for split, info in sorted(manifest["splits"].items()):
        for shard in info["shards"]:
            for batch in pq.ParquetFile(directory / shard).iter_batches(
                batch_size=1024,
                columns=["text", "source_id", "sample_id", "source_file",
                         "source_position", "domain", "raw_sha256", "normalized_sha256"],
            ):
                for source in batch.to_pylist():
                    row = {
                        "sample_id": source["sample_id"], "source_id": source["source_id"],
                        "source_file": source["source_file"],
                        "source_position": source["source_position"],
                        "domain": source["domain"], "split": split,
                        "decision": "accepted", "reason_codes": [],
                        "raw_sha256": source["raw_sha256"],
                        "normalized_sha256": source["normalized_sha256"],
                        "should_keep": None,
                    }
                    if include_accepted_text:
                        row["text"] = source["text"]
                    consider(row)
    required = {"sample_id", "source_id", "source_file", "source_position", "domain", "split",
                "reason_codes", "raw_sha256", "normalized_sha256"}
    rejected = 0
    with (directory / "rejections.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            source = parse_training_row(line)
            if (not required.issubset(source) or type(source["source_position"]) is not int
                    or not isinstance(source["domain"], str) or not isinstance(source["reason_codes"], list)):
                raise ValueError("invalid rejection record")
            rejected += 1
            consider({
                "sample_id": source["sample_id"], "source_id": source["source_id"],
                "source_file": source["source_file"],
                "source_position": source["source_position"],
                "domain": source["domain"], "split": source["split"],
                "decision": "rejected", "reason_codes": source["reason_codes"],
                "raw_sha256": source["raw_sha256"],
                "normalized_sha256": source["normalized_sha256"],
                "should_keep": None,
            })

    if rejected != manifest["rows_skipped"]:
        raise ValueError("rejection log row count mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for key, stratum in sorted(strata.items()):
            for row in sorted(stratum["selected"], key=lambda item: item["sample_id"]):
                row["stratum_population"] = stratum["population"]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "review_file": str(output),
        "per_group": per_group,
        "seed": seed,
        "strata": [
            {"domain": domain, "decision": decision,
             "population": stratum["population"], "sampled": len(stratum["selected"])}
            for (domain, decision), stratum in sorted(strata.items())
        ],
        "sampled_rows": sum(len(stratum["selected"]) for stratum in strata.values()),
        "manual_label_required": True,
    }


def summarize_quality_review_labels(review_file: str | Path) -> dict:
    """Estimate review error rates from explicit human ``should_keep`` labels.

    Rates are fractions of *labeled samples* in each domain and decision
    stratum. The report exposes their denominators and does not extrapolate
    to unlabeled strata or claim a whole-corpus error rate.
    """
    counts: dict[tuple[str, str], dict[str, int]] = {}
    with Path(review_file).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = parse_training_row(line)
            domain, decision = row.get("domain"), row.get("decision")
            if not isinstance(domain, str) or not domain or decision not in ("accepted", "rejected"):
                raise ValueError(f"review row {line_number} has invalid domain or decision")
            label = row.get("should_keep")
            if label is not None and type(label) is not bool:
                raise ValueError(f"review row {line_number} should_keep must be true, false, or null")
            bucket = counts.setdefault((domain, decision), {"sampled": 0, "labeled": 0, "errors": 0})
            bucket["sampled"] += 1
            if label is not None:
                bucket["labeled"] += 1
                if (decision == "rejected" and label) or (decision == "accepted" and not label):
                    bucket["errors"] += 1
    return {
        "review_file": str(Path(review_file).resolve()),
        "strata": [
            {"domain": domain, "decision": decision, **bucket,
             "sample_error_rate": bucket["errors"] / bucket["labeled"] if bucket["labeled"] else None}
            for (domain, decision), bucket in sorted(counts.items())
        ],
        "interpretation": "Rejected-row errors estimate false deletions; accepted-row errors estimate false acceptances among labeled samples only.",
    }


def summarize_quality(output_dir: str | Path) -> dict:
    """Measure domain proportions before filtering and after each cleaning step."""
    root = Path(output_dir).resolve()
    manifests = [root / "manifest.json"] if (root / "manifest.json").is_file() else sorted(root.glob("*/manifest.json"))
    if not manifests:
        raise ValueError(f"no converted dataset manifests found in {root}")
    domains = {}
    datasets = []
    for path in manifests:
        manifest = parse_training_row(path.read_text(encoding="utf-8"))
        verify_quality_report(path.parent, manifest)
        if not all(isinstance(manifest.get(k), str) and manifest[k] for k in ("name", "cleaning_fingerprint")):
            raise ValueError("invalid dataset name or cleaning fingerprint")
        quality = manifest["quality_report"]
        groups = quality.get("by_domain")
        if groups is None and isinstance(quality.get("domain"), str):
            groups = {quality["domain"]: quality}
        if not isinstance(groups, dict) or not groups:
            raise ValueError("missing domain counts")
        fields = ("rows_read", "rows_after_quality_rules", "rows_accepted", "rows_rejected")
        for domain, counts in groups.items():
            if (not domain or not isinstance(counts, dict)
                    or any(type(counts.get(k)) is not int or counts[k] < 0 for k in fields)
                    or not counts["rows_accepted"] <= counts["rows_after_quality_rules"] <= counts["rows_read"]
                    or counts["rows_accepted"] + counts["rows_rejected"] != counts["rows_read"]):
                raise ValueError("invalid domain counts")
            row = domains.setdefault(domain, {
                "rows_before_filter": 0, "rows_after_quality_rules": 0, "rows_after_exact_dedup": 0,
            })
            row["rows_before_filter"] += counts["rows_read"]
            row["rows_after_quality_rules"] += counts["rows_after_quality_rules"]
            row["rows_after_exact_dedup"] += counts["rows_accepted"]
            datasets.append({"name": manifest["name"], "domain": domain,
                             "cleaning_fingerprint": manifest["cleaning_fingerprint"]})
        for key in fields:
            if type(quality.get(key)) is not int or sum(c[key] for c in groups.values()) != quality[key]:
                raise ValueError(f"domain totals differ from {key}")
        if (type(quality.get("rows_after_exact_dedup")) is not int
                or quality["rows_after_exact_dedup"] != quality["rows_accepted"]):
            raise ValueError("invalid rows_after_exact_dedup")
    totals = {
        key: sum(row[key] for row in domains.values())
        for key in ("rows_before_filter", "rows_after_quality_rules", "rows_after_exact_dedup")
    }
    for row in domains.values():
        for key, total in totals.items():
            row[key.replace("rows_", "share_")] = row[key] / total if total else 0.0
    return {"datasets": datasets, "totals": totals, "domains": dict(sorted(domains.items()))}
