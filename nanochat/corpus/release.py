"""Small, reviewed JSONL corpora → reproducible, trainable Parquet splits."""

import json
import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.parquet.quality import normalized_hash, raw_hash, sha256_bytes, sha256_file
from data.text_signals import CHAT_MARKER, INVALID_DIALOGUE_CHARACTER
from eval.near_overlap import _normalize, _scores, _shingles
from nanochat.corpus.scoring import Scorer
from nanochat.dataset import get_parquet_paths, parquets_iter_batched
from nanochat.training_routes.admission import (
    parse_training_row,
    read_jsonl_snapshot,
    required_text,
)


@contextmanager
def new_directory(path):
    """Publish a complete nonempty directory, serializing competing writers."""
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name("." + path.name + ".publishing")
    lock.mkdir()
    try:
        if os.path.lexists(path):
            raise FileExistsError(path)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging-") as tmp:
            yield Path(tmp)
            if not any(Path(tmp).iterdir()) or os.path.lexists(path):
                raise ValueError("Empty or conflicting publication")
            Path(tmp).rename(path)
    finally:
        lock.rmdir()


def _collect(inputs, floor):
    scorer = Scorer()
    sources, records, dropped = {}, [], []
    for split, paths in inputs.items():
        for path in paths:
            path = path.resolve(strict=True)
            raw = path.read_bytes()
            digest = sha256_bytes(raw)
            if str(path) in sources or not raw:
                raise ValueError(f"Repeated or empty source: {path}")
            sources[str(path)] = {"split": split, "sha256": digest}
            for line, row in enumerate(read_jsonl_snapshot(raw, path), 1):
                identity = {
                    "source": str(path),
                    "source_sha256": digest,
                    "line": line,
                    "record_sha256": raw_hash(row),
                    "split": split,
                }
                text = (
                    required_text(row.get("text"), "text")
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                )
                text = unicodedata.normalize("NFC", text).strip("\n")
                key = _normalize(text)
                if (
                    not key
                    or INVALID_DIALOGUE_CHARACTER.search(text)
                    or CHAT_MARKER.search(text)
                ):
                    raise ValueError(f"{path}:{line} invalid content")
                quality, *_ = scorer.inspect({"text": text}, text)
                if quality["quality_score"] < floor or quality["quality_bucket"] == "E":
                    dropped.append(
                        dict(
                            **identity,
                            reason="quality",
                            details=quality["quality_reasons"],
                        )
                    )
                    continue
                domain = "zh" if quality["dimensions"]["han_ratio"] >= 0.5 else "other"
                records.append(
                    dict(
                        **identity,
                        text=text,
                        text_sha256=normalized_hash(text),
                        domain=required_text(row.get("domain", domain), "domain"),
                        quality=quality["quality_score"],
                        bucket=quality["quality_bucket"],
                    )
                )
    return sources, records, dropped


def _deduplicate(records, dropped, threshold):
    # Index even discarded duplicates. Otherwise A≈B and B≈C can leak across splits.
    index, sizes, owners = defaultdict(list), {}, {}
    for record in sorted(records, key=lambda r: (-r["quality"], r["record_sha256"])):
        key = _normalize(record["text"])
        # Reuse the complete set for indexing even when this record is dropped.
        grams = _shingles(key, 4)
        matches = {
            other
            for other, _ in _scores(
                key, index, sizes, 4, None, grams=grams, threshold=threshold
            )
        }
        if any(owners[other] != record["split"] for other in matches):
            raise ValueError(
                f"Cross-split overlap at {record['source']}:{record['line']}"
            )
        if key not in owners:
            owners[key], sizes[key] = record["split"], len(grams)
            for gram in grams:
                index[gram].append(key)
        if matches:
            dropped.append(
                dict(record, reason="duplicate" if key in matches else "near_duplicate")
            )
        else:
            yield record


def release(train, val, out, *, quotas=None, floor=0.55, threshold=0.8):
    if (
        type(floor) not in (int, float)
        or not 0 <= floor <= 1
        or type(threshold) not in (int, float)
        or not 0 < threshold <= 1
    ):
        raise ValueError("Invalid quality or similarity threshold")
    if quotas is not None and (
        not isinstance(quotas, dict)
        or not quotas
        or any(not k.strip() or type(n) is not int or n < 1 for k, n in quotas.items())
    ):
        raise ValueError("Expected positive integer train quotas")
    out = Path(out).resolve()
    sources, records, dropped = _collect({"train": train, "val": val}, floor)
    selected = {"train": [], "val": []}
    counts = Counter()
    for row in _deduplicate(records, dropped, threshold):
        domain = row["domain"]
        if row["split"] == "train":
            if quotas is not None and counts[domain] >= quotas.get(domain, 0):
                dropped.append(dict(row, reason="quota"))
                continue
            counts[domain] += 1
        selected[row["split"]].append(row)
    if not all(selected.values()) or (quotas is not None and counts != quotas):
        raise ValueError(
            "Empty split or insufficient unique rows for requested mixture"
        )
    manifest = {
        "version": 1,
        "sources": sources,
        "train_counts": dict(counts),
        "floor": floor,
        "threshold": threshold,
        "rejected": len(dropped),
        "splits": {},
    }
    with new_directory(out) as tmp:
        for split, rows in selected.items():
            # Deterministic mixing after quality ranking and selection.
            rows.sort(key=lambda r: r["text_sha256"])
            (tmp / split).mkdir()
            part = Path(split) / "part.parquet"
            pq.write_table(pa.Table.from_pylist(rows), tmp / part, row_group_size=1024)
            manifest["splits"][split] = {
                "path": str(out / part),
                "sha256": sha256_file(tmp / part),
                "rows": len(rows),
            }
            observed = [
                t for batch in parquets_iter_batched(split, data_dir=tmp) for t in batch
            ]
            if observed != [r["text"] for r in rows]:
                raise ValueError("BASE loader readback mismatch")
        log = tmp / "excluded.jsonl"
        with log.open("x", encoding="utf8") as f:
            for row in dropped:
                print(
                    json.dumps(
                        {k: v for k, v in row.items() if k != "text"},
                        ensure_ascii=False,
                    ),
                    file=f,
                )
        manifest["excluded_sha256"] = sha256_file(log)
        (tmp / "release.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
        )
        _check_sources(sources)
    return manifest


def _check_sources(sources):
    for path, info in sources.items():
        if sha256_file(path) != info["sha256"]:
            raise ValueError(f"Input bytes changed: {path}")


def verify_release(directory, expected_sha256):
    directory = Path(directory).resolve()
    raw = (directory / "release.json").read_bytes()
    if sha256_bytes(raw) != expected_sha256:
        raise ValueError("Release manifest changed")
    manifest = parse_training_row(raw)
    if manifest["version"] != 1 or set(manifest["splits"]) != {"train", "val"}:
        raise ValueError("Incomplete release")
    _check_sources(manifest["sources"])
    if sha256_file(directory / "excluded.jsonl") != manifest["excluded_sha256"]:
        raise ValueError("Exclusion log changed")
    for split, info in manifest["splits"].items():
        paths = get_parquet_paths(split, directory)
        if (
            paths != [info["path"]]
            or sha256_file(paths[0]) != info["sha256"]
            or pq.ParquetFile(paths[0]).metadata.num_rows != info["rows"]
        ):
            raise ValueError(f"Actual loader inputs changed for {split}")
    return manifest
