"""Offline, disk-backed lexical near-duplicate review for Chinese dialogue."""

import gzip
import itertools
import json
import re
import sqlite3
import struct
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from data.sft.dialogue_release import PRIORITY, _batches, _native_rows, _nfc, _write
from nanochat.data_quality.data_catalog import hashed_char_ngrams
from nanochat.fingerprints import canonical_json_sha256, file_snapshot_identity, strict_json_loads
from nanochat.report_artifacts import atomic_write_json, publish_new_directory

SCHEMA = "nanochat.dialogue_lexical_review.v1"
_PROTECTED = re.compile(r"\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*|不|未|无|没|否|勿|禁止|必须|除非|仅")


def _views(messages):
    history = []
    last_user = ""
    for turn, message in enumerate(messages, 1):
        role, content = message["role"], message["content"]
        if role == "user":
            last_user = content
            yield "user", turn, content
        elif role == "assistant":
            yield "answer", turn, content
            yield "context", turn, "\n".join(history)
            yield "turn", turn, last_user + "\n" + content
        history.append(f"{role}\n{content}")
    yield "dialogue", 0, "\n".join(history)


def _windows(text):
    text = _nfc(text).strip()
    if len(text) <= 256:
        yield text
        return
    for offset in range(0, len(text) - 64, 192):
        yield text[offset:offset + 256]


def _shingles(text):
    return hashed_char_ngrams(text, 2), hashed_char_ngrams(text, 3)


def _bands(shingles):
    for n, grams in enumerate(shingles):
        if len(grams) < 3:
            continue
        for band, shift in enumerate((0, 13, 29, 47)):
            ranked = sorted(((value << shift) | (value >> (64 - shift))) & ((1 << 64) - 1)
                            for value in grams)
            yield bytes((n, band)) + struct.pack(">2Q", *ranked[:2])


def _similarity(a, b):
    return max((len(left & right) / len(left | right) for left, right in zip(a, b)
                if left and right), default=0.0)


def _index(db, rows):
    counts = Counter()
    for split, location, messages in rows:
        counts["rows"] += 1
        for view, turn, content in _views(messages):
            for window, text in enumerate(_windows(content)):
                counts[f"{view}_windows"] += 1
                if len(text) < 4:
                    counts["too_short"] += 1
                    continue
                bands = tuple(_bands(_shingles(text)))
                if not bands:
                    counts["insufficient_shingles"] += 1
                    continue
                cursor = db.execute(
                    "INSERT OR IGNORE INTO text(view,split,location,turn,window,content) VALUES (?,?,?,?,?,?)",
                    (view, split, location, turn, window, text),
                )
                if cursor.rowcount:
                    counts["indexed_distinct_windows"] += 1
                    db.executemany("INSERT INTO band VALUES (?,?,?)",
                                   ((view, key, cursor.lastrowid) for key in bands))
                else:
                    counts["duplicate_windows"] += 1
        if counts["rows"] % 8192 == 0:
            db.commit()
    db.commit()
    return counts


def _candidates(db, output, *, threshold, bucket_limit, counts):
    db.execute("CREATE INDEX band_lookup ON band(view,key,id)")
    ordered = db.execute("SELECT view,key,id FROM band ORDER BY view,key,id")
    for (view, _key), rows in itertools.groupby(ordered, key=lambda row: row[:2]):
        ids = [row[2] for row in itertools.islice(rows, bucket_limit + 1)]
        if len(ids) > bucket_limit:
            counts["overflow_buckets"] += 1
            counts["overflow_postings"] += len(ids) + sum(1 for _ in rows)
            continue
        if len(ids) < 2:
            continue
        features = []
        for item in ids:
            row = db.execute(
                "SELECT split,location,turn,window,content FROM text WHERE id=?", (item,)
            ).fetchone()
            features.append((item, row, _shingles(row[-1])))
        for (left_id, left, a), (right_id, right, b) in itertools.combinations(features, 2):
            if left[-1] == right[-1]:
                continue
            score = _similarity(a, b)
            if score < threshold:
                continue
            if not db.execute("INSERT OR IGNORE INTO seen VALUES (?,?)", (left_id, right_id)).rowcount:
                continue
            changed = _PROTECTED.findall(left[-1]) != _PROTECTED.findall(right[-1])
            confidence = "protected_term_difference" if changed else "high" if score >= 0.9 else "medium"
            counts[f"candidate_{confidence}"] += 1
            _write(output, {
                "view": view, "score": score, "review_class": confidence,
                "left": _reference(left), "right": _reference(right),
            })


def _reference(row):
    return dict(split=row[0], location=row[1], assistant_or_user_message_position=row[2],
                window=row[3], text_fingerprint=canonical_json_sha256(row[4]))


def candidate_rows(root):
    for split in PRIORITY:
        file = root / "cleaned" / f"{split}.jsonl"
        with file.open("rb") as handle:
            for line, data in enumerate(handle, 1):
                yield split, f"{file}:{line}", strict_json_loads(data)["messages"]


def raw_rows(sources, *, workers):
    for source in sources:
        for batch in _batches(iter(_native_rows(source.path)), workers):
            for position, _, _, _, _, _, payload, _ in batch:
                if payload is not None:
                    yield source.split, f"{source.path}:{position}", json.loads(payload)["messages"]


def review(rows, output, *, input_paths, scope, threshold=0.8, bucket_limit=64):
    if not 0.8 <= threshold <= 0.9 or not 2 <= bucket_limit <= 128:
        raise ValueError("invalid lexical review bounds")
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    inventory = [file_snapshot_identity(path) for path in input_paths]
    with TemporaryDirectory(dir=output.parent, prefix=".dialogue-near-") as tmp:
        staged = Path(tmp) / "report"
        staged.mkdir()
        with closing(sqlite3.connect(Path(tmp) / "index.sqlite")) as db:
            db.executescript("""
                PRAGMA journal_mode=OFF;
                PRAGMA synchronous=OFF;
                PRAGMA temp_store=FILE;
                CREATE TABLE text(id INTEGER PRIMARY KEY,view TEXT,split TEXT,location TEXT,turn INTEGER,
                                  window INTEGER,content TEXT,UNIQUE(view,split,content));
                CREATE TABLE band(view TEXT,key BLOB,id INTEGER);
                CREATE TABLE seen(left_id INTEGER,right_id INTEGER,PRIMARY KEY(left_id,right_id));
            """)
            counts = _index(db, rows)
            with gzip.open(staged / "near_duplicate_candidates.jsonl.gz", "wt", encoding="utf-8") as handle:
                _candidates(db, handle, threshold=threshold, bucket_limit=bucket_limit, counts=counts)
        if any(file_snapshot_identity(item["path"])["sha256"] != item["sha256"] for item in inventory):
            raise ValueError("near-duplicate input changed while indexing")
        summary = dict(schema=SCHEMA, scope=scope, sources=inventory, counters=dict(counts),
                       algorithm="2/3-char-n-gram Jaccard; capped bottom-signature buckets",
                       threshold=threshold, bucket_limit=bucket_limit,
                       human_review="NOT_RUN", semantic_review="NOT_RUN",
                       near_duplicate_gate="BLOCKED")
        atomic_write_json(staged / "near_report.json", summary, pretty=True)
        publish_new_directory(staged, output)
    return summary
