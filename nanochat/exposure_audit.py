"""Optional, resumable audit of documents in successful optimizer updates.

Create one database per training rank. ``record_step`` is called only after a
successful optimizer update; failed FP16 attempts never create exposure rows.
The checkpoint step is the number of updates already committed. On resume,
rows with ``step >= checkpoint_step`` are removed before replay so an update
that finished after the checkpoint cannot be counted twice.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Mapping, Sequence


_SCHEMA_VERSION = "1"


def rank_database_path(directory: str | Path, rank: int) -> Path:
    """Choose a distinct SQLite file for each rank in one audit directory."""
    if type(rank) is not int or rank < 0:
        raise ValueError("rank must be a nonnegative integer")
    return Path(directory) / f"exposures_rank{rank}.sqlite3"


def _nonnegative_int(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _normalize_packed_ref(packed: Mapping) -> tuple[str, str, str, int, int, int]:
    sample_id = packed.get("sample_id")
    if not sample_id:
        ref = packed.get("ref")
        if not isinstance(ref, (list, tuple)) or len(ref) != 4:
            raise ValueError("packed document needs sample_id or a four-part physical ref")
        _, shard, group, row = ref
        for name, value in (("shard", shard), ("group", group), ("row", row)):
            _nonnegative_int(value, name)
        sample_id = f"physical:{shard}:{group}:{row}"
    source_id = packed.get("source_id") or packed.get("file")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a nonempty string")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source_id or file must be a nonempty string")
    domain = packed.get("domain") or "unlabeled"
    if not isinstance(domain, str) or not domain:
        raise ValueError("domain must be a nonempty string")
    input_tokens = _nonnegative_int(packed.get("input_tokens", 0), "input_tokens")
    supervised_tokens = _nonnegative_int(packed.get("supervised_tokens"), "supervised_tokens")
    cropped_tokens = _nonnegative_int(packed.get("cropped_tokens", 0), "cropped_tokens")
    if supervised_tokens > input_tokens:
        raise ValueError("supervised_tokens cannot exceed input_tokens")
    return sample_id, source_id, domain, input_tokens, supervised_tokens, cropped_tokens


class ExposureAudit:
    """Store exact per-sample exposure after successful updates.

    ``run_fingerprint`` must bind the dataset, Tokenizer, training target
    policy, and packing settings. Opening an existing database requires
    ``resume_step``; this avoids mixing two fresh runs by accident.
    """

    def __init__(self, path: str | Path, *, rank: int, run_fingerprint: str,
                 resume_step: int | None = None):
        _nonnegative_int(rank, "rank")
        if not isinstance(run_fingerprint, str) or not run_fingerprint:
            raise ValueError("run_fingerprint must be a nonempty string")
        if resume_step is not None:
            _nonnegative_int(resume_step, "resume_step")
        self.path = Path(path)
        self.rank = rank
        existed = self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, timeout=30)
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA synchronous = FULL")
            self._initialize_schema()
            identity = {
                "schema_version": _SCHEMA_VERSION,
                "rank": str(rank),
                "run_fingerprint": run_fingerprint,
            }
            stored = dict(self._connection.execute("SELECT key, value FROM metadata"))
            if stored:
                if stored != identity:
                    raise ValueError("exposure audit database identity differs from rank or run fingerprint")
                if resume_step is None and existed:
                    raise ValueError("existing exposure audit database requires resume_step")
            else:
                with self._connection:
                    self._connection.executemany(
                        "INSERT INTO metadata(key, value) VALUES (?, ?)", identity.items(),
                    )
            if resume_step is not None:
                self.rewind(resume_step)
        except BaseException:
            self._connection.close()
            raise

    def _initialize_schema(self) -> None:
        with self._connection:
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS committed_steps (
                    step INTEGER PRIMARY KEY,
                    digest TEXT NOT NULL,
                    documents INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exposures (
                    step INTEGER NOT NULL,
                    micro_step INTEGER NOT NULL,
                    document_index INTEGER NOT NULL,
                    sample_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    supervised_tokens INTEGER NOT NULL,
                    cropped_tokens INTEGER NOT NULL,
                    PRIMARY KEY (step, micro_step, document_index),
                    FOREIGN KEY (step) REFERENCES committed_steps(step) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS exposures_by_sample ON exposures(sample_id);
                CREATE INDEX IF NOT EXISTS exposures_by_source ON exposures(source_id);
                CREATE INDEX IF NOT EXISTS exposures_by_domain ON exposures(domain);
            """)

    def rewind(self, checkpoint_step: int) -> None:
        """Discard observations after a checkpoint before replaying that step."""
        _nonnegative_int(checkpoint_step, "checkpoint_step")
        with self._connection:
            self._connection.execute("DELETE FROM committed_steps WHERE step >= ?", (checkpoint_step,))

    def record_step(self, step: int, packed_refs_by_microbatch: Sequence[Sequence[Mapping]]) -> bool:
        """Atomically record one successful update; return False on exact replay.

        ``step`` is zero-based, so checkpoint ``step=S`` has committed updates
        numbered ``0..S-1``. The nested sequence preserves both microbatch and
        packing order. A global update with no local documents is recorded as
        an empty committed step for that rank.
        """
        _nonnegative_int(step, "step")
        rows = []
        for micro_step, packed_refs in enumerate(packed_refs_by_microbatch):
            for document_index, packed in enumerate(packed_refs):
                rows.append((step, micro_step, document_index, *_normalize_packed_ref(packed)))
        digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
        connection = self._connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            existing = connection.execute(
                "SELECT digest, documents FROM committed_steps WHERE step = ?", (step,),
            ).fetchone()
            if existing is not None:
                if existing != (digest, len(rows)):
                    raise ValueError("successful step was already audited with different documents")
                connection.commit()
                return False
            connection.execute(
                "INSERT INTO committed_steps(step, digest, documents) VALUES (?, ?, ?)",
                (step, digest, len(rows)),
            )
            connection.executemany("""
                INSERT INTO exposures(
                    step, micro_step, document_index, sample_id, source_id, domain,
                    input_tokens, supervised_tokens, cropped_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)
            connection.commit()
            return True
        except BaseException:
            connection.rollback()
            raise

    def summary(self) -> dict:
        """Return global totals for this rank's committed exposure records."""
        step_count = self._connection.execute("SELECT COUNT(*) FROM committed_steps").fetchone()[0]
        values = self._connection.execute("""
            SELECT COUNT(*), COUNT(DISTINCT sample_id),
                   COALESCE(SUM(input_tokens), 0),
                   COALESCE(SUM(supervised_tokens), 0),
                   COALESCE(SUM(cropped_tokens), 0)
            FROM exposures
        """).fetchone()
        return dict(zip(("successful_steps", "exposures", "unique_samples", "input_tokens",
                         "supervised_tokens", "cropped_tokens"), (step_count, *values)))

    def grouped_report(self, field: str) -> list[dict]:
        """Aggregate by sample_id, source_id, or domain without loading rows."""
        if field not in {"sample_id", "source_id", "domain"}:
            raise ValueError("field must be sample_id, source_id, or domain")
        query = f"""
            SELECT {field}, COUNT(*), COUNT(DISTINCT step),
                   SUM(input_tokens), SUM(supervised_tokens), SUM(cropped_tokens)
            FROM exposures GROUP BY {field} ORDER BY {field}
        """
        return [
            dict(zip((field, "exposures", "successful_updates", "input_tokens",
                      "supervised_tokens", "cropped_tokens"), row))
            for row in self._connection.execute(query)
        ]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "ExposureAudit":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
