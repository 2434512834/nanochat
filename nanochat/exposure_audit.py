"""Optional, resumable audit of documents in successful optimizer updates.

Create one database per training rank. ``record_step`` is called only after a
successful optimizer update. The call can include all FP16 attempts, so failed
attempts contribute read/packed/backprop counts but no successful exposure.
The checkpoint step is the number of updates already committed. On resume,
only that prefix is visible. Matching replays reveal the existing rows one
step at a time, without deleting evidence needed by later checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Mapping, Sequence


_SCHEMA_VERSION = "2"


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


def _physical_key(ref) -> str:
    if not isinstance(ref, (list, tuple)) or len(ref) != 4:
        raise ValueError("document needs a four-part physical ref")
    _, shard, group, row = ref
    for name, value in (("shard", shard), ("group", group), ("row", row)):
        _nonnegative_int(value, name)
    return f"{shard}:{group}:{row}"


def _packed_physical_key(packed: Mapping) -> str:
    ref = packed.get("ref")
    if ref is not None:
        return _physical_key(ref)
    sample_id = packed.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("packed document needs a physical ref or sample_id")
    return f"sample:{sample_id}"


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
        self._visible_through = 2**63 - 1  # No replay limit on a fresh SQLite ledger.
        existed = self.path.exists()
        if resume_step and not existed:
            raise ValueError("missing exposure audit database for resumed updates")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, timeout=30)
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA synchronous = FULL")
            identity = {
                "schema_version": _SCHEMA_VERSION,
                "rank": str(rank),
                "run_fingerprint": run_fingerprint,
            }
            if existed:
                stored = dict(self._connection.execute("SELECT key, value FROM metadata"))
                if stored != identity:
                    raise ValueError("exposure audit database identity differs from rank or run fingerprint")
                if resume_step is None:
                    raise ValueError("existing exposure audit database requires resume_step")
            self._initialize_schema()
            if not existed:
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
                CREATE TABLE IF NOT EXISTS stage_events (
                    step INTEGER NOT NULL,
                    attempt INTEGER NOT NULL,
                    micro_step INTEGER NOT NULL,
                    stage TEXT NOT NULL CHECK(stage IN ('read', 'packed', 'backprop', 'updated')),
                    event_index INTEGER NOT NULL,
                    physical_ref TEXT NOT NULL,
                    sample_id TEXT,
                    source_id TEXT,
                    domain TEXT,
                    supervised_tokens INTEGER NOT NULL,
                    PRIMARY KEY (step, attempt, micro_step, stage, event_index),
                    FOREIGN KEY (step) REFERENCES committed_steps(step) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS stage_by_physical_ref ON stage_events(physical_ref);
                CREATE TABLE IF NOT EXISTS fragment_counts (
                    step INTEGER PRIMARY KEY REFERENCES committed_steps(step) ON DELETE CASCADE,
                    continuations INTEGER NOT NULL, overlaps INTEGER NOT NULL,
                    overlap_tokens INTEGER NOT NULL, retries INTEGER NOT NULL
                );
            """)

    def rewind(self, checkpoint_step: int) -> None:
        """Select a contiguous prefix locally, leaving the durable ledger intact."""
        _nonnegative_int(checkpoint_step, "checkpoint_step")
        count, first, last = self._connection.execute(
            "SELECT COUNT(*), MIN(step), MAX(step) FROM committed_steps"
        ).fetchone()
        if count < checkpoint_step or (count and (first != 0 or last != count - 1)):
            raise ValueError("exposure audit does not contain contiguous steps from zero through the checkpoint")
        self._visible_through = checkpoint_step - 1

    def record_step(self, step: int, packed_refs_by_microbatch: Sequence[Sequence[Mapping]], *,
                    attempts: Sequence[Mapping] | None = None) -> bool:
        """Record one successful update, returning False if it was already visible.

        ``step`` is zero-based, so checkpoint ``step=S`` has committed updates
        numbered ``0..S-1``. The nested sequence preserves both microbatch and
        packing order. A global update with no local documents is recorded as
        an empty committed step for that rank. ``attempts`` may provide read
        and packed refs for each FP16 attempt, including failed attempts; they
        become durable only when this successful update is recorded.
        """
        _nonnegative_int(step, "step")
        if step > self._visible_through + 1:
            raise ValueError("exposure audit replay cannot skip successful steps")
        rows = []
        fragments = []
        for micro_step, packed_refs in enumerate(packed_refs_by_microbatch):
            for document_index, packed in enumerate(packed_refs):
                rows.append((step, micro_step, document_index, *_normalize_packed_ref(packed)))
                offset = _nonnegative_int(packed.get("document_offset", 1), "document_offset")
                overlap = _nonnegative_int(packed.get("overlap_tokens", 0), "overlap_tokens")
                fragments.append((offset, overlap))
        if attempts is None:
            attempts = [{
                "read_refs_by_microbatch": [[] for _ in packed_refs_by_microbatch],
                "packed_refs_by_microbatch": packed_refs_by_microbatch,
            }]
        if not attempts:
            raise ValueError("a successful step requires at least one attempt")
        stage_rows = []
        final_rows = None
        for attempt_index, attempt in enumerate(attempts):
            try:
                read_batches = attempt["read_refs_by_microbatch"]
                packed_batches = attempt["packed_refs_by_microbatch"]
            except (KeyError, TypeError) as error:
                raise ValueError("each attempt needs read_refs_by_microbatch and packed_refs_by_microbatch") from error
            if len(read_batches) != len(packed_batches):
                raise ValueError("attempt read and packed microbatch counts differ")
            current_rows = []
            for micro_step, (read_refs, packed_refs) in enumerate(zip(read_batches, packed_batches)):
                for event_index, ref in enumerate(read_refs):
                    stage_rows.append((step, attempt_index, micro_step, "read", event_index,
                                       _physical_key(ref), None, None, None, 0))
                for event_index, packed in enumerate(packed_refs):
                    normalized = _normalize_packed_ref(packed)
                    current_rows.append((step, micro_step, event_index, *normalized))
                    physical = _packed_physical_key(packed)
                    for stage in ("packed", "backprop"):
                        stage_rows.append((step, attempt_index, micro_step, stage, event_index,
                                           physical, normalized[0], normalized[1], normalized[2], normalized[4]))
                    if attempt_index == len(attempts) - 1:
                        stage_rows.append((step, attempt_index, micro_step, "updated", event_index,
                                           physical, normalized[0], normalized[1], normalized[2], normalized[4]))
            final_rows = current_rows
        if final_rows != rows:
            raise ValueError("final attempt does not match successful packed documents")
        digest_payload = {"exposures": rows, "stages": stage_rows}
        if any(offset != 1 or overlap for offset, overlap in fragments):
            digest_payload["fragments"] = fragments
        digest = hashlib.sha256(json.dumps(
            digest_payload, ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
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
                if step > self._visible_through:
                    self._visible_through = step
                    return True
                return False
            connection.execute(
                "INSERT INTO committed_steps(step, digest, documents) VALUES (?, ?, ?)",
                (step, digest, len(rows)),
            )
            connection.execute("INSERT INTO fragment_counts VALUES (?, ?, ?, ?, ?)", (
                step, sum(start + overlap > 1 for start, overlap in fragments),
                sum(overlap > 0 for _, overlap in fragments),
                sum(overlap for _, overlap in fragments), len(attempts)-1,
            ))
            connection.executemany("""
                INSERT INTO exposures(
                    step, micro_step, document_index, sample_id, source_id, domain,
                    input_tokens, supervised_tokens, cropped_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)
            connection.executemany("""
                INSERT INTO stage_events(
                    step, attempt, micro_step, stage, event_index, physical_ref,
                    sample_id, source_id, domain, supervised_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, stage_rows)
            connection.commit()
            self._visible_through = max(self._visible_through, step)
            return True
        except BaseException:
            connection.rollback()
            raise

    def summary(self) -> dict:
        """Return global totals for this rank's committed exposure records."""
        step_count, documents = self._connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(documents), 0) FROM committed_steps WHERE step <= ?",
            (self._visible_through,),
        ).fetchone()
        values = self._connection.execute("""
            SELECT COUNT(*), COUNT(DISTINCT sample_id),
                   COALESCE(SUM(input_tokens), 0),
                   COALESCE(SUM(supervised_tokens), 0),
                   COALESCE(SUM(cropped_tokens), 0)
            FROM exposures WHERE step <= ?
        """, (self._visible_through,)).fetchone()
        if documents != values[0]:
            raise ValueError("exposure audit document count differs from committed steps")
        return dict(zip(("successful_steps", "exposures", "unique_samples", "input_tokens",
                         "supervised_tokens", "cropped_tokens"), (step_count, *values)))

    def fragment_summary(self):
        """Only committed windows. Incomplete coverage is explicitly reported."""
        row = self._connection.execute("""
            SELECT COUNT(f.step), COUNT(*), COALESCE(SUM(s.documents-f.continuations),0),
                   COALESCE(SUM(f.continuations),0), COALESCE(SUM(f.overlaps),0),
                   COALESCE(SUM(f.overlap_tokens),0), COALESCE(SUM(f.retries),0)
            FROM committed_steps s LEFT JOIN fragment_counts f ON s.step=f.step
            WHERE s.step <= ?
        """, (self._visible_through,)).fetchone()
        return dict(complete=row[0] == row[1], document_starts=row[2], continuation_chunks=row[3],
                    overlap_chunks=row[4], overlap_tokens=row[5], retries=row[6])

    def grouped_report(self, field: str) -> list[dict]:
        """Aggregate by physical_ref, sample_id, source_id, or domain."""
        if field == "physical_ref":
            return self._physical_rows()
        if field not in {"sample_id", "source_id", "domain"}:
            raise ValueError("field must be physical_ref, sample_id, source_id, or domain")
        query = f"""
            SELECT {field}, COUNT(*), COUNT(DISTINCT step),
                   SUM(input_tokens), SUM(supervised_tokens), SUM(cropped_tokens)
            FROM exposures WHERE step <= ? GROUP BY {field} ORDER BY {field}
        """
        return [
            dict(zip((field, "exposures", "successful_updates", "input_tokens",
                      "supervised_tokens", "cropped_tokens"), row))
            for row in self._connection.execute(query, (self._visible_through,))
        ]

    def _physical_rows(self) -> list[dict]:
        """Count read, packed, backprop, and committed exposure by physical row.

        The physical key excludes the read epoch so repeated reads of the same
        document can be compared. A read-only invalid row has no sample/source
        labels and zero counts in later stages. ``effective_updates`` counts
        only committed exposures with at least one supervised target.
        """
        query = """
            SELECT physical_ref, MAX(sample_id), MAX(source_id), MAX(domain),
                   SUM(CASE WHEN stage = 'read' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN stage = 'packed' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN stage = 'backprop' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN stage = 'updated' THEN 1 ELSE 0 END),
                   COUNT(DISTINCT CASE WHEN stage = 'updated' AND supervised_tokens > 0 THEN step END),
                   SUM(CASE WHEN stage = 'updated' THEN supervised_tokens ELSE 0 END)
            FROM stage_events WHERE step <= ? GROUP BY physical_ref ORDER BY physical_ref
        """
        fields = (
            "physical_ref", "sample_id", "source_id", "domain", "reads", "packed",
            "backprop_attempts", "successful_update_exposures", "effective_updates",
            "successful_supervised_tokens",
        )
        return [dict(zip(fields, row)) for row in self._connection.execute(query, (self._visible_through,))]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "ExposureAudit":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
