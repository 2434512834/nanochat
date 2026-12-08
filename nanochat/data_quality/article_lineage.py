"""Article identities shared by data conversion and split audits."""

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from urllib.parse import urlsplit, urlunsplit

SCALAR_FIELDS = ("source_group_id", "source_article_id", "source_article_sha256")
LIST_FIELDS = ("source_group_ids", "parent_document_ids")


def record_metadata(record, *, source):
    """Preserve metadata and import explicitly supplied top-level lineage."""
    metadata = record.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{source}: metadata must be an object")
    metadata = dict(metadata)
    for key in (*SCALAR_FIELDS, *LIST_FIELDS, "source_dataset", "source_revision", "source_locator", "canonical_url"):
        if key in record:
            if key in metadata and metadata[key] != record[key]:
                raise ValueError(f"{source}: conflicting {key} in record and metadata")
            metadata[key] = record[key]
    article_keys(metadata, source=source)
    return metadata


def article_keys(metadata, *, source):
    """Return all declared identities without using a derived sample identifier."""
    keys = set()
    for field in SCALAR_FIELDS:
        if field not in metadata:
            continue
        value = _identifier(metadata[field], field, source)
        if field == "source_article_sha256":
            digest = value.removeprefix("sha256:").lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError(f"{source}: invalid source_article_sha256")
            keys.add(("sha256", digest))
        elif field == "source_article_id":
            dataset = metadata.get("source_dataset")
            namespace = _identifier(dataset, "source_dataset", source) if dataset is not None else ""
            qualified = f"{namespace}:{value}" if namespace else value
            keys.add(("article_id", qualified))
            keys.add(("parent", qualified))
        else:
            keys.add(("group", value))
            keys.add(("parent", value))
    if "canonical_url" in metadata:
        value = _identifier(metadata["canonical_url"], "canonical_url", source)
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            raise ValueError(f"{source}: canonical_url must be an HTTP(S) URL without credentials")
        host = url.netloc.lower()
        if url.port == (443 if url.scheme == "https" else 80):
            host = host.rsplit(":", 1)[0]
        keys.add(("canonical_url", urlunsplit((url.scheme, host, url.path or "/", url.query, ""))))
    for field in LIST_FIELDS:
        if field not in metadata:
            continue
        values = metadata[field]
        if not isinstance(values, list):
            raise ValueError(f"{source}: {field} must be an array")
        for value in values:
            value = _identifier(value, field, source)
            keys.add(("parent", value))
            if field == "source_group_ids":
                keys.add(("group", value))
    return keys


def _identifier(value, field, source):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: {field} must be a non-empty string")
    return value.strip()


def article_isolation(train, val):
    """Audit iterables of (location, identity keys) and retain conflict locations."""
    missing = {"train": 0, "val": 0}
    counts = {"train": 0, "val": 0}
    fingerprints = {}
    overlaps = {}
    with closing(sqlite3.connect("")) as index:
        index.execute("CREATE TABLE articles (identity TEXT PRIMARY KEY, location TEXT) WITHOUT ROWID")
        for split, rows in (("train", train), ("val", val)):
            digest = hashlib.sha256()
            for source, keys in rows:
                counts[split] += 1
                if not keys:
                    missing[split] += 1
                digest.update(json.dumps(sorted(keys), ensure_ascii=False).encode() + b"\n")
                for kind, value in keys:
                    key = (kind, value)
                    encoded = json.dumps(key, ensure_ascii=False)
                    if split == "train":
                        index.execute("INSERT OR IGNORE INTO articles VALUES (?, ?)", (encoded, str(source)))
                    elif key not in overlaps:
                        first = index.execute(
                            "SELECT location FROM articles WHERE identity = ?", (encoded,)
                        ).fetchone()
                        if first:
                            overlaps[key] = {
                                "kind": kind, "identity": value, "train_source": first[0], "val_source": str(source),
                            }
            fingerprints[split] = digest.hexdigest()
    conflicts = [overlaps[key] for key in sorted(overlaps)]
    return {
        "record_counts": counts,
        "missing_lineage": missing,
        "lineage_coverage": {
            split: (counts[split] - missing[split]) / counts[split] if counts[split] else None
            for split in counts
        },
        "lineage_fingerprints": fingerprints,
        "conflicts": conflicts,
        "formal_training_allowed": all(counts.values()) and not any(missing.values()) and not conflicts,
    }
