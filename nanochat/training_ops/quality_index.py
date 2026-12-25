"""Disposable disk index for the offline, single-writer corpus audit."""

import hashlib
import json
import math
import sqlite3
import zlib

from data.parquet.quality import _character_shingles, _shingle_prefix, raw_hash


def _bands(shingles):
    """Eight bands of four deterministic MinHash values. Candidate recall is approximate."""
    minima = [2**64] * 32
    for shingle in shingles:
        data = shingle.encode()
        for i in range(32):
            value = int.from_bytes(hashlib.blake2b(data, digest_size=8, person=bytes([i])).digest(), "big")
            minima[i] = min(minima[i], value)
    return [raw_hash([i, *minima[i:i + 4]]) for i in range(0, 32, 4)]


class QualityIndex:
    def __init__(self, connection: sqlite3.Connection, options):
        self.db = connection
        self.options = options
        self.db.executescript("""
            CREATE TABLE identities (
                kind TEXT, digest TEXT, split TEXT, source INTEGER, pos INTEGER, stage TEXT,
                PRIMARY KEY(kind, digest, split, stage)
            ) WITHOUT ROWID;
            CREATE TABLE held_sessions (
                kind TEXT, digest TEXT, source INTEGER, pos INTEGER,
                PRIMARY KEY(kind, digest, source, pos)
            ) WITHOUT ROWID;
            CREATE TABLE exposed (
                source INTEGER, pos INTEGER,
                PRIMARY KEY(source, pos)
            ) WITHOUT ROWID;
            CREATE TABLE counts (
                bucket TEXT, kind TEXT, digest TEXT,
                PRIMARY KEY(bucket, kind, digest)
            ) WITHOUT ROWID;
            CREATE TABLE answers (prefix TEXT, text TEXT, split TEXT, source INTEGER, pos INTEGER);
            CREATE INDEX answer_prefix ON answers(prefix);
            CREATE TABLE docs (
                id INTEGER PRIMARY KEY, split TEXT, source INTEGER, pos INTEGER,
                text BLOB, size INTEGER, embedding TEXT
            );
            CREATE TABLE postings (key TEXT, doc INTEGER, PRIMARY KEY(key, doc)) WITHOUT ROWID;
            CREATE TABLE candidates (doc INTEGER PRIMARY KEY);
        """)
        self.near = {
            "algorithm": options["near_method"], "version": 1, "n": 5,
            "threshold": options["near_threshold"], "candidates": 0, "confirmed": 0,
            "exhaustive": options["near_method"] == "prefix",
            "manual_review": [], "reviewed_by_human": 0,
        }
        self.semantic = {
            "method": "cosine", "model": options["semantic_model"],
            "status": "NOT EXECUTED", "threshold": options["semantic_threshold"],
            "candidates": 0, "confirmed": 0, "dimensions": None,
        }

    def distinct(self, bucket, kind, digest):
        return self.db.execute("INSERT OR IGNORE INTO counts VALUES (?,?,?)",
                               (bucket, kind, digest)).rowcount

    def register(self, kind, digest, ref, stage=""):
        """Keep one witness per split and, when requested, per stage."""
        matches = self.db.execute(
            "SELECT split,source,pos FROM identities WHERE kind=? AND digest=? ORDER BY split,stage",
            (kind, digest),
        ).fetchall()
        self.db.execute("INSERT OR IGNORE INTO identities VALUES (?,?,?,?,?,?)", (kind, digest, *ref, stage))
        if self.options["session_isolation"] and kind in ("compact", "session", "compact_prompt", "conversation"):
            if ref[0] != "train":
                self.db.execute("INSERT INTO held_sessions VALUES (?,?,?,?)", (kind, digest, *ref[1:]))
            elif any(split != "train" for split, _, _ in matches):
                self.db.execute("INSERT OR IGNORE INTO exposed SELECT source,pos FROM held_sessions "
                                "WHERE kind=? AND digest=?", (kind, digest))
        return matches

    def exposure_counts(self):
        return dict(self.db.execute("SELECT source,count(*) FROM exposed GROUP BY source"))

    def add_answer(self, answer, ref):
        width = self.options["answer_min_chars"]
        if len(answer) >= width:
            self.db.execute("INSERT INTO answers VALUES (?,?,?,?,?)", (answer[:width], answer, *ref))

    def answer_match(self, prompt):
        width = self.options["answer_min_chars"]
        for offset in range(len(prompt) - width + 1):
            prefix = prompt[offset:offset + width]
            for text, split, source, pos in self.db.execute(
                    "SELECT text,split,source,pos FROM answers WHERE prefix=? ORDER BY rowid", (prefix,)):
                if prompt.startswith(text, offset):
                    return split, source, pos

    def _vector(self, row):
        if not self.semantic["model"]:
            return None
        vector = row.get("embedding")
        if (row.get("embedding_model") != self.semantic["model"] or not isinstance(vector, list)
                or not vector or not all(type(x) in (int, float) and math.isfinite(x) for x in vector)):
            raise ValueError("Missing or invalid precomputed local embedding or embedding_model")
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or not norm or self.semantic["dimensions"] not in (None, len(vector)):
            raise ValueError("Inconsistent or zero local embedding")
        self.semantic.update(dimensions=len(vector), status="COMPUTED")
        return [x / norm for x in vector]

    def _count_candidate(self, stats):
        stats["candidates"] += 1
        if stats["candidates"] > self.options["max_candidates"]:
            raise ValueError("quality audit exceeded max_candidates, no complete report")

    def similar(self, text, row, ref):
        method = self.near["algorithm"]
        vector = self._vector(row)
        if method == "off" and vector is None:
            return
        if vector is not None:
            for split, source, pos, prior in self.db.execute(
                    "SELECT split,source,pos,embedding FROM docs ORDER BY id"):
                self._count_candidate(self.semantic)
                score = math.fsum(a * b for a, b in zip(vector, json.loads(prior), strict=True))
                if score >= self.semantic["threshold"]:
                    self.semantic["confirmed"] += 1
                    yield "semantic", (split, source, pos), score
        size, keys = 0, []
        if method != "off":
            threshold = self.near["threshold"]
            shingles = _character_shingles(text)
            size = len(shingles)
            keys = _bands(shingles) if method == "lsh" else _shingle_prefix(shingles, threshold)
            self.db.execute("DELETE FROM candidates")
            self.db.executemany("INSERT OR IGNORE INTO candidates SELECT doc FROM postings WHERE key=?",
                                ((key,) for key in keys))
            for split, source, pos, blob, other_size in self.db.execute(
                    "SELECT split,source,pos,text,size FROM candidates JOIN docs ON id=doc ORDER BY doc"):
                if min(size, other_size) / max(size, other_size) < threshold:
                    continue
                self._count_candidate(self.near)
                other = _character_shingles(zlib.decompress(blob).decode())
                overlap = len(shingles & other)
                score = overlap / (size + other_size - overlap)
                confirmed = score >= threshold
                review = self.near["manual_review"]
                if len(review) < self.options["examples"]:
                    review.append(dict(first=[split, source, pos], second=list(ref),
                                       jaccard=score, confirmed=confirmed))
                if confirmed:
                    self.near["confirmed"] += 1
                    yield "near", (split, source, pos), score
        blob = zlib.compress(text.encode()) if method != "off" else None
        doc = self.db.execute("INSERT INTO docs(split,source,pos,text,size,embedding) VALUES (?,?,?,?,?,?)",
                              (*ref, blob, size, json.dumps(vector))).lastrowid
        self.db.executemany("INSERT INTO postings VALUES (?,?)", ((key, doc) for key in keys))
