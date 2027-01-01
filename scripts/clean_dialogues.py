"""Publish a separate classified LCCC view. Never edits input or normalizes output text."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import re
import tempfile
import time
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from data import text_signals
from data.corpus_tags import classify
from data.parquet.quality import NORMALIZATION_VERSION, normalized_hash, raw_hash, sha256_file, verify_manifest
from tasks.lccc import classify_lccc_turns


SPLITS = ("test", "val", "train")
KEYS = ("flat", "turns", "sft", "prompt")
SCHEMA = pa.schema([("language", pa.string()), ("form", pa.string()), ("topic", pa.string()),
                    ("pairs", pa.int32()), ("category", pa.string()), ("labels", pa.list_(pa.string())),
                    ("odd_tail", pa.bool_()), ("reason", pa.string()), ("hits", pa.list_(pa.string())),
                    ("dedup", pa.binary(32))])
_AD = re.compile(
    r"(?:加微[信芯]|加[Qq]{2}|联系微信|加群|微信号)[:：号]?"
    r"(?=[_-]*[a-zA-Z0-9])[a-zA-Z0-9_-]{6,}"  # Exclude blank form lines like 微信号：______.
)
_HAN_SPACE = re.compile(r"(?<=[\u3400-\u9fff])[ \u3000]+(?=[\u3400-\u9fff])")


def _compact_turns(turns):
    return tuple("".join(unicodedata.normalize("NFKC", s).split()) for s in turns)


def _keys(compact):
    complete = compact[:len(compact) // 2 * 2]
    yield "flat", "".join(compact)
    yield "turns", compact
    yield "sft", complete
    # Every longer prompt starts with the same first question. Its matches
    # are a subset of these IDs, so indexing all prefixes adds no hits.
    if complete:
        yield "prompt", complete[0]


def _index(paths):
    index = {k: defaultdict(list) for k in KEYS}
    for p in paths:
        with pq.ParquetFile(p) as pf:
            for batch in pf.iter_batches(columns=["turns", "sample_id"], use_threads=False):
                for turns, sid in zip(*[c.to_pylist() for c in batch.columns], strict=True):
                    if isinstance(turns, list) and len(turns) >= 2 and all(isinstance(s, str) for s in turns):
                        for kind, key in _keys(_compact_turns(turns)):
                            index[kind][key].append(sid)
    return index


def _assess(text, turns, domain, digest, held, matched):
    invalid = dict(language="other", form="invalid", topic="unknown", pairs=0, category="invalid",
                   labels=[], odd_tail=False, reason="", hits=[], dedup=None)
    decision = classify_lccc_turns(turns)
    if decision["status"] != "accepted":
        return invalid | {"reason": decision["reason_code"]}
    n = decision["retained_turns"]
    if n < len(turns) and (not isinstance(turns[n], str) or not text_signals.has_visible_text(turns[n])):
        return invalid | {"reason": "invalid_tail"}
    if text != "\n".join(turns) or normalized_hash(text) != digest:
        raise ValueError("text/turns or normalized_sha256 mismatch")
    tags = classify(turns[:n], domain=domain or "", pairs=n // 2)
    # LCCC is conversational by construction. A topic mention is never
    # evidence that a chat is a verified programming exercise or math QA.
    tags["category"] = f"{tags['language']}_{tags['form']}"
    tags["labels"] = tags["labels"][:2] + [
        f"candidate_{name}" for name in tags["labels"][2:] if name != "general"
    ]
    tags["topic"] = "dialogue"
    hits = set()
    compact_turns = _compact_turns(turns)
    for kind, key in _keys(compact_turns):
        for split, index in held.items():
            ids = index[kind].get(key)
            if ids:
                label = f"{kind}_vs_{split}"
                hits.add(label)
                matched[label].update(ids)
    reason = ""
    if text_signals.INVALID_DIALOGUE_CHARACTER.search(text):
        reason = "invalid_character"
    elif text_signals.CHAT_MARKER.search(text):
        reason = "chat_marker"
    elif hits:
        reason = "heldout_overlap"
    elif held.keys() == {"test", "val"}:
        # Training-only heuristic filters, never select easier benchmark examples.
        compact = "".join(text.split())
        # A prompt ending in 加群 and an English reply do not form one contact.
        if any(_AD.search(turn.replace("\u200b", "").replace("\ufeff", "")) for turn in compact_turns):
            reason = "contact_spam"
        elif not any(c.isalnum() for c in compact):
            reason = "symbols_only"
        elif len(compact) >= 12 and len(set(compact)) == 1:
            reason = "repeated_character"
    # Preserve role boundaries, case, punctuation and code indentation. Only
    # deduplicate identical complete dialogues, including any unanswered tail.
    canonical = [unicodedata.normalize("NFC", t.replace("\r\n", "\n").replace("\r", "\n")) for t in turns]
    if "candidate_code" not in tags["labels"] and tags["language"] == "zh" and not any(
            "\n" in t or "\t" in t for t in canonical):
        canonical = [_HAN_SPACE.sub("", t) for t in canonical]
    return tags | dict(odd_tail=n != len(turns), reason=reason, hits=sorted(hits),
                       dedup=bytes.fromhex(raw_hash(canonical)) if not reason else None)


def _init(held):
    global _held
    _held = held


def _tag(path):
    matched = defaultdict(set)
    chunks = []
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=4096, use_threads=False,
                                         columns=["text", "turns", "domain", "normalized_sha256"]):
            rows = [_assess(*row, _held, matched) for row in zip(*(c.to_pylist() for c in batch.columns), strict=True)]
            chunks.append(pa.RecordBatch.from_pylist(rows, schema=SCHEMA))
    return pa.Table.from_batches(chunks, schema=SCHEMA), dict(matched)


def _partition(path, tags, root, split, number, seen, counts):
    reason = tags["reason"].to_pylist()
    groups = defaultdict(list)
    for i, (key, category) in enumerate(zip(tags["dedup"].to_pylist(), tags["category"].to_pylist(), strict=True)):
        if split == "train" and key is not None:
            if key in seen:
                reason[i] = "duplicate_dialogue"
            else:
                seen.add(key)
        if reason[i]:
            counts["quarantine"][reason[i]] += 1
            groups["quarantine"].append(i)
        else:
            counts["accepted"][category] += 1
            groups["accepted", category].append(i)
    with pq.ParquetFile(path) as source:
        table = source.read(use_threads=False)
    if not table.num_rows or table.num_rows != len(reason):
        raise ValueError("empty or changed source shard")
    if set(table.column_names) & set(SCHEMA.names) or table["sample_id"].null_count:
        raise ValueError("ambiguous metadata columns or missing sample identity")
    for name in SCHEMA.names:
        if name != "dedup":
            table = table.append_column(name, pa.array(reason) if name == "reason" else tags[name])
    for group, ids in groups.items():
        accepted = group != "quarantine"
        directory = root / "accepted" / split / group[1] if accepted else root / "quarantine" / split
        directory.mkdir(parents=True, exist_ok=True)
        part = table.take(pa.array(ids))
        if accepted:
            for field in ("form", "language", "topic", "odd_tail"):
                counts[field].update(part[field].to_pylist())
            counts["pairs"]["total"] += sum(part["pairs"].to_pylist())
        else:
            for hits in part["hits"].to_pylist():
                counts["overlap_reasons"].update(hits)
        pq.write_table(part, directory / f"part-{number:05d}.parquet", compression="zstd",
                       compression_level=1, row_group_size=8192)


def _training_manifest(root, catalog):
    """Bind the filtered view to the strict BASE/SFT manifest contract."""
    directory = root / "accepted"
    shards, splits = {}, {}
    by_source, by_domain = defaultdict(Counter), defaultdict(Counter)
    by_split = {}
    earlier, repeats = set(), Counter()
    rejected = Counter()
    with (directory / "exact_duplicates.jsonl").open("x", encoding="utf8") as duplicates, (
        directory / "rejections.jsonl"
    ).open("x", encoding="utf8") as log:
        for split in SPLITS:
            stats = catalog["splits"][split]
            paths = sorted((directory / split).rglob("*.parquet"))
            listing = [p.relative_to(directory).as_posix() for p in paths]
            splits[split] = dict(rows=stats["kept"], shards=listing)
            by_split[split] = dict(rows_read=stats["rows"], rows_accepted=stats["kept"],
                                   rows_rejected=stats["isolated"], rows_after_quality_rules=stats["kept"])
            seen = set()
            counts = Counter()
            for kept, files in [(True, paths), (False, sorted((root / "quarantine" / split).glob("*.parquet")))]:
                for p in files:
                    meta = catalog["files"][p.relative_to(root).as_posix()]
                    if kept:
                        shards[p.relative_to(directory).as_posix()] = dict(meta, size_bytes=p.stat().st_size)
                    with pq.ParquetFile(p) as pf:
                        cols = ["source_file", "domain", "normalized_sha256"] if kept else [
                            "source_file", "domain", "source_id", "source_position", "sample_id", "reason", "hits",
                            "raw_sha256", "normalized_sha256"]
                        for batch in pf.iter_batches(columns=cols, batch_size=8192):
                            counts[kept] += batch.num_rows
                            for field, counter in (("source_file", by_source), ("domain", by_domain)):
                                for row in batch.column(field).value_counts().to_pylist():
                                    c = counter[row["values"]]
                                    c["rows_read"] += row["counts"]
                                    c["rows_accepted" if kept else "rows_rejected"] += row["counts"]
                            if not kept:
                                for row in batch.to_pylist():
                                    reason = row.pop("reason")
                                    rejected[reason] += 1
                                    log.write(json.dumps(dict(row, split=split, reason_codes=[reason])) + "\n")
                                continue
                            for digest in batch.column("normalized_sha256").to_pylist():
                                key = bytes.fromhex(digest)
                                if key in earlier:
                                    raise ValueError("exact cross-split duplicate after filtering")
                                if key in seen:
                                    # Equal flattened text can have distinct turn boundaries.
                                    repeats[split] += 1
                                    duplicates.write(json.dumps(dict(split=split, normalized_sha256=digest,
                                                                     cross_split=False, dropped=False)) + "\n")
                                seen.add(key)
            if counts[True] != stats["kept"] or counts[False] != stats["isolated"]:
                raise ValueError("published Parquet row count mismatch")
            if split != "train":
                earlier.update(seen)
    for counter in (by_source, by_domain):
        for c in counter.values():
            c.update(rows_accepted=0, rows_rejected=0)
            c["rows_after_quality_rules"] = c["rows_accepted"]
    total = sum(r["rows"] for r in splits.values())
    policy_files = (Path(__file__), Path(text_signals.__file__), Path(classify.__code__.co_filename),
                    Path(classify_lccc_turns.__code__.co_filename))
    policy = raw_hash({p.name: sha256_file(p) for p in policy_files})
    report = dict(rows_read=total + rejected.total(), rows_accepted=total, rows_rejected=rejected.total(),
                  rows_after_quality_rules=total, rows_after_exact_dedup=total, by_source=by_source,
                  by_split=by_split, by_domain=by_domain, rejection_counts=rejected,
                  rejections_file="rejections.jsonl", rejections_include_hashes=True, cleaning_fingerprint=policy,
                  exact_duplicates=dict(policy="report", total=repeats.total(), cross_split=0,
                                        within_split=repeats.total(), dropped=0, by_split=dict(repeats),
                                        records_file="exact_duplicates.jsonl"))
    (directory / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    audits = {name: dict(sha256=sha256_file(directory / name), size_bytes=(directory / name).stat().st_size)
              for name in ("exact_duplicates.jsonl", "rejections.jsonl", "quality_report.json")}
    source = catalog["input_manifest_sha256"]
    manifest = dict(name="lccc_classified", schema_version=2, splits=splits, shard_integrity=shards,
                    source_fingerprint=source, cleaning_fingerprint=policy, conversion_fingerprint=raw_hash([source, policy]),
                    normalization_version=NORMALIZATION_VERSION, duplicate_policy="report",
                    audit_integrity=audits, quality_report=report, rows_read=report["rows_read"], rows_skipped=rejected.total())
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    verify_manifest(directory, reject_cross_split=True, require_split_identities=False)
    catalog["training_manifest_sha256"] = sha256_file(directory / "manifest.json")


def _build(source, root, workers):
    started = time.monotonic()
    fingerprint = sha256_file(source / "manifest.json")
    verify_manifest(source)
    manifest = json.loads((source / "manifest.json").read_bytes())
    if set(manifest["splits"]) != set(SPLITS):
        raise ValueError("expected test, val and train splits")
    result = {"schema": "lccc-classified-v3", "input_manifest_sha256": fingerprint, "splits": {}}
    held, seen = {}, set()
    for split in SPLITS:
        info = manifest["splits"][split]
        paths = [source / p for p in sorted(info["shards"])]
        counts = defaultdict(Counter)
        matched = defaultdict(set)
        if workers == 1 or len(paths) < 2:
            _init(held)
            tagged = map(_tag, paths)
            pool = None
        else:
            pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_init, initargs=(held,))
            tagged = pool.map(_tag, paths)
        try:
            for i, (path, (tags, matches)) in enumerate(zip(paths, tagged, strict=True)):
                for key, ids in matches.items():
                    matched[key].update(ids)
                _partition(path, tags, root, split, i, seen, counts)
                print(f"{split} {i+1}/{len(paths)} {time.monotonic()-started:.1f}s", flush=True)
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
        kept, rejected = sum(counts["accepted"].values()), sum(counts["quarantine"].values())
        if not kept or kept + rejected != info["rows"]:
            raise ValueError(f"empty output or row conservation failed for {split}")
        result["splits"][split] = dict(**counts, rows=info["rows"], kept=kept, isolated=rejected,
                                       matched_holdout_samples={k: len(v) for k, v in matched.items()})
        if split != "train":
            # Protect even quarantined validation/test rows, regardless of which was processed first.
            held[split] = _index(paths)
    verify_manifest(source)
    if sha256_file(source / "manifest.json") != fingerprint:
        raise ValueError("input manifest changed")
    result["files"] = {p.relative_to(root).as_posix(): {"sha256": sha256_file(p),
                        "rows": pq.read_metadata(p).num_rows} for p in sorted(root.rglob("*.parquet"))}
    seen.clear()
    _training_manifest(root, result)
    result["seconds"] = time.monotonic() - started
    (root / "catalog.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    return result


def publish(source, output, workers=1):
    source, output = Path(source).resolve(strict=True), Path(output).absolute()
    if output.resolve().is_relative_to(source) or workers < 1:
        raise ValueError("use an independent output directory and positive worker count")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0):
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".dialogues-") as tmp:
            root = Path(tmp) / "view"
            result = _build(source, root, workers)
            root.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    catalog = publish(args.source, args.output, args.workers)
    print(json.dumps(catalog["splits"], ensure_ascii=False, indent=2))
