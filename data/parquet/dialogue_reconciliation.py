"""Reconcile a classified dialogue view with the Parquet supplied to publish()."""

from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nanochat.training_routes.admission import parse_training_row

from .quality import sha256_file, verify_manifest

_SPLITS = ("test", "val", "train")
_LOG_FIELDS = ("source_file", "domain", "source_id", "source_position", "sample_id", "hits",
               "raw_sha256", "normalized_sha256")


class ReconciliationError(ValueError):
    """Only fixed error codes may reach the command output."""


def _require(condition, code):
    if not condition:
        raise ReconciliationError(code)


def _inventory(root, catalog, accepted):
    """Group category files and quarantine by their original input shard number."""
    files = catalog["files"]
    actual = {p.relative_to(root).as_posix(): p for p in root.rglob("*.parquet")}
    _require(set(files) == set(actual), "inventory")
    groups = defaultdict(list)
    for relative, path in actual.items():
        area, split, *rest = Path(relative).parts
        _require(split in _SPLITS and path.resolve() == path, "inventory")
        meta = files[relative]
        if area == "accepted" and len(rest) == 2:
            # The accepted-only check has already verified these bytes.
            verified = accepted["shard_integrity"][path.relative_to(root / area).as_posix()]
            _require(meta["sha256"] == verified["sha256"], "inventory")
        else:
            _require(area == "quarantine" and len(rest) == 1, "inventory")
            _require(meta["sha256"] == sha256_file(path), "quarantine")
        groups[split, path.name].append((area, path, meta["rows"]))
    return groups


def _compare_rows(original, parts):
    # Partitioning changes row order. Align by ID, then compare every source
    # column, including raw text, turn boundaries, hashes and provenance.
    _require(parts and sum(len(p) for p in parts) == len(original), "source_rows")
    output = pa.concat_tables(parts)
    ids = output["sample_id"]
    order = pc.index_in(original["sample_id"], value_set=ids)
    _require(not ids.null_count and not order.null_count and pc.count_distinct(order).as_py() == len(output),
             "source_rows")
    _require(original.equals(output.take(order)), "source_rows")


def _check_log(table, split, log, reasons):
    for row in table.select([*_LOG_FIELDS, "reason"]).to_pylist():
        reason = row.pop("reason")
        _require(isinstance(reason, str) and reason, "rejections")
        row.update(split=split, reason_codes=[reason])
        try:
            entry = parse_training_row(next(log, b""))
        except ValueError as exc:
            raise ReconciliationError("rejections") from exc
        _require(type(entry.get("source_position")) is int and entry == row, "rejections")
        reasons[reason] += 1


def _counts_match(actual, expected):
    return (isinstance(actual, dict) and all(type(v) is int for v in actual.values())
            and actual == dict(expected))


def reconcile_dialogues(root, source):
    """After accepted-only validation, reconcile both partitions one shard at a time."""
    root, source = Path(root).resolve(), Path(source).resolve()
    catalog = parse_training_row((root / "catalog.json").read_bytes())
    accepted_dir = root / "accepted"
    manifest = accepted_dir / "manifest.json"
    original = source / "manifest.json"
    _require(catalog["schema"] == "lccc-classified-v3", "catalog")
    _require(sha256_file(manifest) == catalog["training_manifest_sha256"], "catalog")
    accepted = parse_training_row(manifest.read_bytes())
    report = accepted["quality_report"]
    _require(sha256_file(original) == catalog["input_manifest_sha256"] == accepted["source_fingerprint"],
             "source_manifest")
    verify_manifest(source)
    inputs = parse_training_row(original.read_bytes())["splits"]
    _require(set(inputs) == set(catalog["splits"]) == set(_SPLITS), "catalog")
    groups = _inventory(root, catalog, accepted)
    totals = Counter(input=0, accepted=0, quarantine=0)
    rejected = Counter()
    with (accepted_dir / "rejections.jsonl").open("rb") as log:
        for split in _SPLITS:
            kept, reasons = Counter(), Counter()
            # publish() numbers files from the sorted input listing. Split
            # directories may have gaps or shards that are entirely rejected.
            names = {f"part-{i:05d}.parquet": name
                     for i, name in enumerate(sorted(inputs[split]["shards"]))}
            for name in sorted(names):
                with pq.ParquetFile(source / names[name]) as reader:
                    before = reader.read(use_threads=False)
                parts = []
                for area, path, count in groups.pop((split, name), []):
                    with pq.ParquetFile(path) as reader:
                        table = reader.read(use_threads=False)
                    _require(type(count) is int and count == len(table) > 0, "inventory")
                    parts.append(table.select(before.column_names))
                    if area == "accepted":
                        kept[path.parent.name] += len(table)
                    else:
                        _check_log(table, split, log, reasons)
                _compare_rows(before, parts)
            stats = catalog["splits"][split]
            _require(_counts_match(stats["accepted"], kept)
                     and _counts_match(stats.get("quarantine", {}), reasons), "catalog")
            expected = {"kept": kept.total(), "isolated": reasons.total(), "rows": inputs[split]["rows"]}
            _require(_counts_match({k: stats[k] for k in expected}, expected), "catalog")
            counts = report["by_split"][split]
            _require(counts["rows_read"] == stats["rows"] and counts["rows_rejected"] == reasons.total()
                     and counts["rows_accepted"] == kept.total(), "split_counts")
            totals.update(input=stats["rows"], accepted=kept.total(), quarantine=reasons.total())
            rejected.update(reasons)
        _require(not groups, "inventory")
        _require(not log.readline() and _counts_match(report["rejection_counts"], rejected), "rejections")
    return dict(totals)
