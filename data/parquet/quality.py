"""Conservative corpus quality rules and verifiable Parquet provenance.

The default rule set does not reject readable text. Thresholds must be chosen
per domain after reviewing a sample of both accepted and rejected records.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import random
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
        "source_manifest_sha256": sha256_file(directory / "manifest.json"),
        "threshold": threshold, "compared_documents": len(documents),
        "skipped_short": skipped_short, "skipped_long": skipped_long,
        "candidate_pairs": candidates, "review_pairs": len(top_pairs),
        "review_truncated": candidates > len(top_pairs),
        "auto_removed": 0, "manual_review_required": True,
        "review_file": "near_duplicate_review.jsonl",
        "review_candidates_sha256": sha256_file(directory / "near_duplicate_review.jsonl"),
    }
    (directory / "near_duplicate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def audit_split_contamination(
    dataset_dir: str | Path, *, review_file: str | Path | None = None,
) -> dict:
    """Audit exact and reviewed near duplicates against a verified split manifest.

    A near-duplicate pilot is deliberately incomplete when it skipped documents
    or truncated candidate pairs. Such a report cannot certify its split.
    Review labels are kept separately from the immutable candidate report.
    """
    import pyarrow.parquet as pq

    directory = Path(dataset_dir).resolve()
    verify_manifest(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = sha256_file(manifest_path)
    exact = manifest.get("quality_report", {}).get("exact_duplicates", {}).get("cross_split", 0)
    if type(exact) is not int or exact < 0:
        raise ValueError("manifest has invalid exact cross-split audit")

    # Optional group_id binds a complete source document, dialogue or question
    # family. No group identity is inferred from matching answers alone.
    groups: dict[str, str] = {}
    group_conflicts: set[str] = set()
    group_rows = 0
    group_rows_total = 0
    group_columns_missing = []
    for split, info in manifest["splits"].items():
        for shard in info["shards"]:
            parquet = pq.ParquetFile(directory / shard)
            if "group_id" not in parquet.schema_arrow.names:
                group_columns_missing.append(shard)
                continue
            for batch in parquet.iter_batches(batch_size=4096, columns=["group_id"]):
                for group_id in batch.column(0).to_pylist():
                    group_rows_total += 1
                    if not group_id:
                        continue
                    group_rows += 1
                    previous = groups.setdefault(str(group_id), split)
                    if previous != split:
                        group_conflicts.add(str(group_id))

    near_report_path = directory / "near_duplicate_report.json"
    near_available = near_report_path.is_file()
    candidates: dict[tuple[str, str], dict] = {}
    near_report = None
    if near_available:
        near_report = json.loads(near_report_path.read_text(encoding="utf-8"))
        if near_report.get("source_manifest_sha256") != fingerprint:
            raise ValueError("near-duplicate report is stale for this dataset manifest")
        candidate_path = directory / near_report.get("review_file", "")
        if not candidate_path.is_file() or sha256_file(candidate_path) != near_report.get("review_candidates_sha256"):
            raise ValueError("near-duplicate candidate file does not match its report")
        for line in candidate_path.read_text(encoding="utf-8").splitlines():
            candidate = json.loads(line)
            if not candidate["cross_split"]:
                continue
            key = (candidate["first_sample_id"], candidate["second_sample_id"])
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
        for line in review_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row.get("first_sample_id"), row.get("second_sample_id"))
            if key not in candidates or key in decisions:
                raise ValueError(f"unknown or duplicate near-duplicate review pair: {key}")
            decision = row.get("decision")
            if decision not in ("distinct", "leakage"):
                raise ValueError("review decision must be 'distinct' or 'leakage'")
            decisions[key] = decision
    reviewed_distinct = sum(value == "distinct" for value in decisions.values())
    reviewed_leakage = sum(value == "leakage" for value in decisions.values())
    pending = len(candidates) - len(decisions)
    group_audit_available = bool(group_rows) and group_rows == group_rows_total and not group_columns_missing
    near_scope_complete = bool(
        near_report is not None
        and not near_report.get("review_truncated")
        and near_report.get("skipped_short") == 0
        and near_report.get("skipped_long") == 0
    )
    failed = bool(exact or group_conflicts or reviewed_leakage)
    status = "fail" if failed else ("pass" if near_scope_complete and group_audit_available and pending == 0 else "needs_review")
    return {
        "schema_version": 1,
        "dataset": manifest["name"],
        "source_manifest_sha256": fingerprint,
        "exact_cross_split_count": exact,
        "group_cross_split_count": len(group_conflicts),
        "group_audit_available": group_audit_available,
        "near_cross_split_candidates": len(candidates),
        "near_reviewed_distinct": reviewed_distinct,
        "near_reviewed_leakage": reviewed_leakage,
        "near_pending_review": pending,
        "near_scope_complete": near_scope_complete,
        "near_report_sha256": sha256_file(near_report_path) if near_available else None,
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
    file and position. No error rate is inferred before human labels exist.
    """
    import pyarrow.parquet as pq

    if type(per_group) is not int or per_group < 1:
        raise ValueError("per_group must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    directory = Path(dataset_dir).resolve()
    output = Path(output_file).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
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
    verify_manifest(directory)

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
    with (directory / "rejections.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            source = json.loads(line)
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

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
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
            row = json.loads(line)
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
