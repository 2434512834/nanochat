"""Streaming, byte-bound exact split isolation for local corpora."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from socket import gethostname
import tempfile
from typing import NamedTuple
import unicodedata
from uuid import uuid4

import pyarrow.parquet as pq

from data.document_identity import IDENTITY_VERSION, LINEAGE_COLUMNS, lineage_keys
from data.parquet.quality import sha256_file
from data.session_identity import session_hash
from nanochat.dataset import (
    DATASET_SPLITS, _dataset_directories, fingerprint_parquet_files, get_parquet_paths,
)


NORMALIZATION_VERSION = f"nfkc-whitespace-v1-ucd{unicodedata.unidata_version}"
MATCH_TYPES = ("exact", "nfkc", "whitespace")


def shard_stat(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def checked_sha256(path):
    before = shard_stat(path)
    digest = sha256_file(path)
    if shard_stat(path) != before:
        raise ValueError(f"Dataset file changed during SHA256 verification: {path}")
    return digest, before


def fingerprint_sft_files(root, paths, *, partition=None):
    """Compute the byte fingerprint stored in SFT checkpoint metadata."""
    paths = sorted(paths)
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError("SFT source shards or manifests are missing; cannot bind resume state to data")
    root = Path(root).resolve()
    digest = hashlib.sha256()
    if partition is not None:
        partition_bytes = json.dumps(partition, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest.update(b"sft_validation_partition_v1")
        digest.update(len(partition_bytes).to_bytes(4, "big"))
        digest.update(partition_bytes)
    for path in paths:
        before = shard_stat(path)
        relative_name = str(path.resolve().relative_to(root)).encode("utf-8")
        digest.update(len(relative_name).to_bytes(4, "big"))
        digest.update(relative_name)
        digest.update(before[2].to_bytes(8, "big"))
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        if shard_stat(path) != before:
            raise ValueError(f"SFT data changed during fingerprinting: {path}")
    return digest.hexdigest()


def split_inventory(data_dir):
    directories = list(_dataset_directories(data_dir))
    return {
        split: [(str(source.resolve()), os.path.abspath(path)) for source in directories
                if split != "test" or (source / split).is_dir()
                for path in get_parquet_paths(split, source)]
        for split in DATASET_SPLITS
    }


def _audit_inventory(data_dir, inventory_builder, continual_config):
    inventory = inventory_builder(data_dir)
    replay_paths = set()
    if continual_config is not None:
        from nanochat.training_routes.continual import files

        primary_paths = {Path(path).resolve() for rows in inventory.values() for _, path in rows}
        for _, split, path in files(continual_config):
            if path in primary_paths:
                raise ValueError(f"Continual replay source is also a primary dataset shard: {path}")
            inventory["val" if split == "validation" else "train"].append((str(path.parent), str(path)))
            replay_paths.add(str(path))
    return inventory, replay_paths


class _DocumentRecord(NamedTuple):
    text: object
    lineage: tuple[tuple[str, str], ...]


def _continual_documents(path):
    from nanochat.training_routes.admission import distill_messages, parse_training_row

    with Path(path).open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = parse_training_row(line)
            keys = lineage_keys(row)
            if "text" in row:
                text = row["text"]
                turns = row.get("turns")
            else:
                messages = distill_messages(dict(row, teacher="continual"))
                text = "\n".join(turn["content"] for turn in messages)
                dialogue = [turn for turn in messages if turn.get("role") in ("user", "assistant")]
                roles = [turn["role"] for turn in dialogue]
                turns = ([turn["content"] for turn in dialogue]
                         if roles and roles == ["user", "assistant"] * (len(roles) // 2) else None)
            if turns:
                keys.add(("session", session_hash(turns)))
            yield _DocumentRecord(text, tuple(sorted(keys)))


def document_fingerprints(text):
    """Return staged SHA256 digests, or None for invalid/blank documents."""
    if not isinstance(text, str):
        return None
    normalized = unicodedata.normalize("NFKC", text)
    collapsed = " ".join(normalized.split())
    if not collapsed or "\x00" in text:
        return None
    try:
        return tuple(hashlib.sha256(value.encode("utf-8")).digest()
                     for value in (text, normalized, collapsed))
    except UnicodeEncodeError:
        return None


def _counts(casefold=False):
    counts = dict(documents=0, characters=0, rejected=0, invalid=0,
                  exact=0, nfkc=0, whitespace=0, cross_source=0)
    if casefold:
        counts["casefold"] = 0
    return counts


def parquet_documents(path):
    with pq.ParquetFile(path) as parquet:
        if parquet.schema_arrow.names.count("text") != 1:
            raise ValueError(f"Expected one Parquet text column: {path}")
        for batch in parquet.iter_batches(batch_size=4096, columns=["text"], use_threads=False):
            yield from batch.column(0).to_pylist()


def _parquet_document_records(path):
    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        fields = [field for field in ("text", "turns", *LINEAGE_COLUMNS) if field in names]
        if "text" not in fields or any(names.count(field) != 1 for field in fields):
            raise ValueError(f"Expected unambiguous Parquet document columns: {path}")
        for batch in parquet.iter_batches(batch_size=4096, columns=fields, use_threads=False):
            if fields == ["text"]:
                yield from batch.column(0).to_pylist()
            else:
                for row in batch.to_pylist():
                    keys = lineage_keys(row)
                    if row.get("turns"):
                        keys.add(("session", session_hash(row["turns"])))
                    yield _DocumentRecord(row["text"], tuple(sorted(keys)))


def scan_split_rows(shards, read_documents=_parquet_document_records, *, casefold=False):
    """Count each matching row once at its strongest equality level.

    Index Val and Test, then stream Train without inserting it. Counts are
    directional by scanning order. Same-split repeats do not enter the counts.
    Explicit document IDs use a separate index so text counts keep their meaning.
    """
    with tempfile.TemporaryDirectory(prefix="nanochat-split-audit-") as directory:
        with closing(sqlite3.connect(Path(directory) / "texts.sqlite3")) as db:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA cache_size=-8192")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("""
                CREATE TABLE seen (
                    lookup BLOB, split TEXT, raw BLOB, nfkc BLOB, canonical BLOB, source TEXT,
                    shard INTEGER, row_number INTEGER,
                    PRIMARY KEY (lookup, split, raw, source)
                ) WITHOUT ROWID
            """)
            db.execute("""
                CREATE TABLE lineage (
                    kind TEXT, identity TEXT, split TEXT, shard INTEGER, row_number INTEGER,
                    PRIMARY KEY (kind, identity, split)
                ) WITHOUT ROWID
            """)
            with db:
                order = sorted(enumerate(shards), key=lambda item: item[1]["split"] == "train")
                for shard_index, shard in order:
                    split, path, source = shard["split"], shard["path"], shard["source"]
                    counts = shard["counts"] = _counts(casefold)
                    coverage = shard["identity_coverage"] = {"declared": 0, "derived_session": 0, "conflicts": 0}
                    with closing(read_documents(path)) as documents:
                        for row, content in enumerate(documents):
                            if isinstance(content, _DocumentRecord):
                                content, lineage = content
                                coverage["declared"] += int(any(kind != "session" for kind, _ in lineage))
                                coverage["derived_session"] += int(any(kind == "session" for kind, _ in lineage))
                                matched = False
                                for kind, identity in dict.fromkeys(lineage):
                                    prior = db.execute("""
                                        SELECT split, shard, row_number FROM lineage
                                        WHERE kind = ? AND identity = ? AND split != ?
                                        ORDER BY shard LIMIT 1
                                    """, (kind, identity, split)).fetchone()
                                    if prior is not None:
                                        matched = True
                                        other_split, other_shard, other_row = prior
                                        shard.setdefault("first_lineage_conflict", {
                                            "row": row, "other_row": other_row,
                                            "other_path": shards[other_shard]["path"],
                                            "other_split": other_split, "identity_kind": kind,
                                        })
                                    if split != "train":
                                        db.execute("INSERT OR IGNORE INTO lineage VALUES (?, ?, ?, ?, ?)",
                                                   (kind, identity, split, shard_index, row))
                                coverage["conflicts"] += int(matched)
                            counts["documents"] += 1
                            if isinstance(content, str):
                                counts["characters"] += len(content)
                            fingerprints = document_fingerprints(content)
                            if fingerprints is None:
                                counts["invalid"] += 1
                                counts["rejected"] += 1
                                shard.setdefault("first_invalid_row", row)
                                continue
                            raw, nfkc, canonical = fingerprints
                            lookup = (hashlib.sha256(" ".join(unicodedata.normalize("NFKC", content).split())
                                                     .casefold().encode()).digest() if casefold else canonical)
                            other = db.execute("""
                                SELECT CASE WHEN raw = ? THEN 0 WHEN nfkc = ? THEN 1
                                            WHEN canonical = ? THEN 2 ELSE 3 END,
                                       shard, row_number
                                FROM seen WHERE lookup = ? AND split != ?
                                ORDER BY 1, shard, row_number LIMIT 1
                            """, (raw, nfkc, canonical, lookup, split)).fetchone()
                            if other is not None:
                                level, other_shard, other_row = other
                                match_type = (*MATCH_TYPES, "casefold")[level]
                                counts[match_type] += 1
                                counts["rejected"] += 1
                                counts["cross_source"] += int(db.execute("""
                                    SELECT 1 FROM seen WHERE lookup = ? AND split != ?
                                    AND source != ? LIMIT 1
                                """, (lookup, split, source)).fetchone() is not None)
                                match = shards[other_shard]
                                shard.setdefault("first_duplicate", {
                                    "row": row, "kind": match_type, "other_row": other_row,
                                    "other_path": match["path"], "other_split": match["split"],
                                })
                            if split != "train":
                                db.execute("INSERT OR IGNORE INTO seen VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                           (lookup, split, raw, nfkc, canonical, source, shard_index, row))


def _check_isolation(report):
    for shard in report["shards"]:
        if match := shard.get("first_lineage_conflict"):
            raise ValueError(
                f"Document identity crosses splits ({shard['split']} and {match['other_split']}): "
                f"{shard['path']} row {match['row']} and {match['other_path']} row {match['other_row']}."
            )
    for shard in report["shards"]:
        if match := shard.get("first_duplicate"):
            dataset = "Combined dataset" if len({row["source"] for row in report["shards"]}) > 1 else "Dataset"
            raise ValueError(
                f"{dataset} has an exact duplicate across splits ({shard['split']} and "
                f"{match['other_split']}, {match['kind']}): {shard['path']} row {match['row']} "
                f"and {match['other_path']} row {match['other_row']}."
            )
    for shard in report["shards"]:
        if "first_invalid_row" in shard:
            raise ValueError(f"Invalid or blank dataset text: {shard['path']} row {shard['first_invalid_row']}.")
    for split in ("train", "val", "test"):
        entry = report["splits"][split]
        if entry["present"] and not entry["documents"]:
            raise ValueError(f"Dataset split {split} contains no documents.")


def _digest_index(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def audit_split_isolation(data_dir, *, inventory_builder=split_inventory,
                          read_documents=parquet_documents, document_view="parquet-text-v1",
                          continual_config=None, check_text=True, casefold=False):
    """Return a report even on failure. Only a complete report may attest bytes."""
    report = {
        "schema_version": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "normalization_version": NORMALIZATION_VERSION,
        "identity_protocol": IDENTITY_VERSION,
        "casefold": casefold,
        "document_view": document_view if continual_config is None else "parquet-and-continual-v1",
        "scan_host": gethostname(),
        "complete": False,
        "shards": [],
        "manifests": [],
        "splits": {},
    }
    try:
        if continual_config is not None:
            config_path = Path(continual_config).resolve()
            digest, stat = checked_sha256(config_path)
            report["manifests"].append(dict(path=str(config_path), sha256=digest, stat=stat))
        inventory, replay_paths = _audit_inventory(data_dir, inventory_builder, continual_config)
        for source in dict.fromkeys(source for source, path in inventory["train"] if path not in replay_paths):
            path = Path(source) / "manifest.json"
            digest, stat = checked_sha256(path) if path.exists() else (None, None)
            report["manifests"].append(dict(path=str(path), sha256=digest, stat=stat))
        physical_shards = {}
        for split, files in inventory.items():
            for source, path in files:
                digest, stat = checked_sha256(path)
                if stat[:2] in physical_shards:
                    raise ValueError(f"Dataset shard aliases another shard: {path} and {physical_shards[stat[:2]]}")
                physical_shards[stat[:2]] = path
                row = dict(split=split, path=path, source=source, sha256=digest, stat=stat)
                if path in replay_paths:
                    row["continual"] = True
                report["shards"].append(row)

        def documents(path):
            if path in replay_paths:
                return _continual_documents(path)
            if read_documents is parquet_documents:
                return _parquet_document_records(path)
            return read_documents(path)

        if check_text:
            scan_split_rows(report["shards"], documents, casefold=casefold)
            report["parquet_document_ids_checked"] = read_documents is parquet_documents
        else:
            report["text_scan_skipped"] = True
        # Keep the existing BPB evaluation fingerprint contract.
        report["validation_data_fingerprint"] = fingerprint_parquet_files(
            [path for _, path in inventory["val"] if path not in replay_paths]
        )
        for entry in report["shards"] + report["manifests"]:
            path = entry["path"]
            actual = checked_sha256(path) if Path(path).exists() else (None, None)
            if actual != (entry["sha256"], entry["stat"]):
                raise ValueError(f"Dataset file changed during split isolation audit: {path}")
        if _audit_inventory(data_dir, inventory_builder, continual_config) != (inventory, replay_paths):
            raise ValueError("Dataset shard inventory changed during split isolation audit.")
        for entry in report["shards"] + report["manifests"]:
            path = Path(entry["path"])
            if (shard_stat(path) if path.exists() else None) != entry["stat"]:
                raise ValueError(f"Dataset file changed during split isolation audit: {path}")
        for split in DATASET_SPLITS:
            shards = [shard for shard in report["shards"] if shard["split"] == split]
            report["splits"][split] = {
                key: sum(shard["counts"][key] for shard in shards) for key in _counts(casefold) if check_text
            }
            report["splits"][split].update(
                present=bool(shards),
                source_count=len({shard["source"] for shard in shards}),
                sha256=_digest_index([(s["path"], s["sha256"]) for s in shards]) if shards else None,
            )
        if check_text:
            report["counts"] = {
                key: sum(split[key] for split in report["splits"].values()) for key in _counts(casefold)
            }
            report["counts"]["cross_split_duplicates"] = sum(
                report["counts"].get(key, 0) for key in (*MATCH_TYPES, "casefold"))
            report["identity_coverage"] = {
                key: sum(shard["identity_coverage"][key] for shard in report["shards"])
                for key in ("declared", "derived_session", "conflicts")
            }
        report["complete"] = check_text
        if check_text:
            _check_isolation(report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    report["passed"] = "error" not in report
    report["status"] = (("PASS" if check_text else "NOT_VERIFIED") if report["passed"]
                        else ("FAIL" if report["complete"] else "INCOMPLETE"))
    return report


def dataset_identity(report):
    """Checkpoint contract excludes timestamps and mutable filesystem metadata."""
    if not report["passed"]:
        raise ValueError(report["error"])
    checked = not report.get("text_scan_skipped", False)
    return {
        "schema_version": report["schema_version"],
        "normalization_version": report["normalization_version"],
        "document_view": report["document_view"],
        "isolation": {"complete": checked, "passed": checked,
                      "splits": [split for split, row in report["splits"].items() if row["present"]]},
        "splits": report["splits"],
        "manifests": [{key: row[key] for key in ("path", "sha256")} for row in report["manifests"]],
        "shards": [{key: row[key] for key in ("split", "path", "source", "sha256")}
                   for row in report["shards"]],
    }


def publish_audit_report(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"split-isolation-{uuid4().hex}.json"
    with tempfile.TemporaryDirectory(prefix=".split-isolation-", dir=directory) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    return path


def local_audit_snapshot(report, data_dir, inventory_builder=split_inventory, continual_config=None):
    """Check the local view of the rank-zero audit, including unshared mounts."""
    inventory, replay_paths = _audit_inventory(data_dir, inventory_builder, continual_config)
    local = {}
    replay_hashes = {}
    same_host = report["scan_host"] == gethostname()
    for split, files in inventory.items():
        expected = [row for row in report["shards"] if row["split"] == split]
        if files != [(row["source"], row["path"]) for row in expected]:
            raise ValueError(f"Dataset {split} shards differ from the isolation audit.")
        local[split] = []
        for row in expected:
            stat = shard_stat(row["path"])
            if not same_host or stat != row["stat"]:
                digest, stat = checked_sha256(row["path"])
                if digest != row["sha256"]:
                    raise ValueError(f"Dataset shard differs from the isolation audit: {row['path']}")
            if row["path"] in replay_paths:
                replay_hashes[split, row["path"]] = row["sha256"]
            else:
                local[split].append({**row, "stat": stat})
    for entry in report["manifests"]:
        path = Path(entry["path"])
        stat = shard_stat(path) if path.exists() else None
        if not same_host or stat != entry["stat"]:
            digest = checked_sha256(path)[0] if stat is not None else None
            if digest != entry["sha256"]:
                raise ValueError(f"Dataset manifest differs from the isolation audit: {path}")
    return {
        "splits": local,
        "shard_hashes": {Path(row["path"]).resolve(): row["sha256"] for row in report["shards"]},
        "manifest_hashes": {Path(row["path"]): row["sha256"] for row in report["manifests"]},
        "replay_hashes": replay_hashes,
    }


def admit_base_dataset(data_dir, report_directory, *, inventory_builder=split_inventory,
                       read_documents=parquet_documents, document_view="parquet-text-v1",
                       continual_config=None, check_text=True):
    """Audit once, then require every rank to verify its local dataset view."""
    import torch.distributed as dist

    distributed = dist.is_initialized() and dist.get_world_size() > 1
    # A full corpus audit can outlast a training collective's timeout.
    backend = "gloo" if dist.is_gloo_available() or not distributed else dist.get_backend()
    group = dist.new_group(backend=backend, timeout=timedelta(hours=24)) if distributed else None
    try:
        status = [None]
        if not distributed or dist.get_rank() == 0:
            try:
                report = audit_split_isolation(
                    data_dir, inventory_builder=inventory_builder, read_documents=read_documents,
                    document_view=document_view, continual_config=continual_config, check_text=check_text,
                )
                path = publish_audit_report(report, report_directory)
                print(f"BASE dataset isolation report: {path}", flush=True)
                status[0] = (report if report["passed"] else None, report.get("error"))
            except Exception as error:
                status[0] = (None, f"{type(error).__name__}: {error}")
        if distributed:
            dist.broadcast_object_list(status, src=0, group=group)
        report, error = status[0]
        if error:
            raise ValueError(f"BASE data isolation failed: {error}")
        local_error = None
        snapshot = None
        try:
            snapshot = local_audit_snapshot(report, data_dir, inventory_builder, continual_config)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        errors = [local_error]
        if distributed:
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, local_error, group=group)
        if any(errors):
            details = "; ".join(f"rank {i}: {error}" for i, error in enumerate(errors) if error)
            raise ValueError(f"BASE dataset isolation snapshot failed: {details}")
        return report, snapshot
    finally:
        if distributed:
            dist.destroy_process_group(group)


def verify_continual_snapshot(contract, config_path, snapshot):
    """Verify the same replay bytes were consumed when building training state."""
    loaded = {
        ("val" if split == "validation" else "train", source["path"]): source["sha256"]
        for domain in contract["files"].values() for split, source in domain.items()
    }
    path = Path(config_path).resolve()
    if (loaded != snapshot["replay_hashes"]
            or checked_sha256(path)[0] != snapshot["manifest_hashes"][path]):
        raise ValueError("Continual replay files or configuration changed after the split isolation audit.")
