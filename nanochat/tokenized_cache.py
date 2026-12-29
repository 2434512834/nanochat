"""Persistent cache for validated document tokens before packing."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from filelock import FileLock


_CACHE_VERSION = 1


class TokenizedCache:
    def __init__(self, resources, directory, *, dataset, tokenizer, preprocessing, write_buffer_bytes=0):
        identity = json.dumps(
            [_CACHE_VERSION, dataset, tokenizer, preprocessing], sort_keys=True, separators=(",", ":"),
        ).encode()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256(identity).hexdigest()
        self.db = resources.enter_context(closing(sqlite3.connect(directory / f"{name}.sqlite3", timeout=60)))
        self.write_buffer_bytes = write_buffer_bytes
        self.pending = {}
        self.pending_bytes = 0
        resources.callback(self.flush)
        with FileLock(directory / f"{name}.lock", timeout=60):
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            with self.db:
                self.db.execute("""
                    CREATE TABLE IF NOT EXISTS documents (
                        key BLOB PRIMARY KEY, payload BLOB NOT NULL, digest BLOB NOT NULL
                    ) WITHOUT ROWID
                """)

    def flush(self):
        if self.pending:
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO documents VALUES (?, ?, ?)",
                                    ((key, *row) for key, row in self.pending.items()))
            self.pending.clear()
            self.pending_bytes = 0

    def encode(self, texts, refs, encode):
        keys = [hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).digest() for text in texts]
        tokens = [None] * len(keys)
        missing = []
        for index, key in enumerate(keys):
            row = self.pending.get(key)
            if row is None:
                row = self.db.execute("SELECT payload, digest FROM documents WHERE key = ?", (key,)).fetchone()
            if row is None or hashlib.sha256(row[0]).digest() != row[1]:
                missing.append(index)
            else:
                tokens[index] = json.loads(row[0])
        if missing:
            encoded = encode([texts[i] for i in missing], [refs[i] for i in missing])
            entries = []
            for index, sequence in zip(missing, encoded, strict=True):
                tokens[index] = sequence
                if sequence is not None:
                    payload = json.dumps([int(token) for token in sequence], separators=(",", ":")).encode()
                    entries.append((keys[index], payload, hashlib.sha256(payload).digest()))
            if self.write_buffer_bytes:
                for key, payload, digest in entries:
                    if key not in self.pending:
                        self.pending[key] = (payload, digest)
                        self.pending_bytes += len(payload) + len(key) + len(digest)
                    if self.pending_bytes >= self.write_buffer_bytes:
                        self.flush()
            elif entries:
                with self.db:
                    self.db.executemany("INSERT OR REPLACE INTO documents VALUES (?, ?, ?)", entries)
        return tokens
