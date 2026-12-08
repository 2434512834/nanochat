"""Disk-backed LCCC release candidates and conservative repair policy."""

import gzip
import itertools
import json
import sqlite3
import unicodedata
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from opencc import OpenCC

from data.sft.prepare_dialogue_sft import dialogue_language_rejection, iter_raw
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES, scan_text_safety
from nanochat.fingerprints import canonical_json_sha256, file_snapshot_identity, strict_json_loads
from nanochat.post_training.sft_contexts import supervised_contexts
from nanochat.post_training.sft_records import normalize_record
from nanochat.report_artifacts import atomic_write_json, publish_new_directory

SCHEMA = "nanochat.dialogue_release_candidate.v1"
EXPECTED_LCCC = {"train": 6820506, "val": 20000, "test": 10000}
PRIORITY = {"test": 0, "val": 1, "train": 2}

# Both aliases are target rows belonging to the respective records.
_COVERS_ALL_TARGETS = """
    NOT EXISTS (
        SELECT 1 FROM target required WHERE required.id=t.id AND NOT EXISTS (
            SELECT 1 FROM target covered WHERE covered.id=witness.id
              AND covered.context=required.context AND covered.answer=required.answer
        )
    )
"""
_SAME_TRUNCATION = """
    COALESCE(json_extract(source.payload,'$.sft_options.truncation'),'truncate') =
    COALESCE(json_extract(r.payload,'$.sft_options.truncation'),'truncate')
"""


def _nfc(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


@lru_cache(maxsize=1)
def _simplifier():
    return OpenCC("t2s.json")


def _binary(digest):
    return bytes.fromhex(digest.removeprefix("sha256:"))


def _hex(digest):
    return "sha256:" + digest.hex() if digest is not None else None


def _native_rows(path):
    if path.name.lower().endswith((".gz", ".jsonl")):
        opener = gzip.open if path.name.lower().endswith(".gz") else open
        with opener(path, "rb") as handle:
            for number, line in enumerate(handle, 1):
                yield str(number), line, True
    else:
        for location, raw, reason in iter_raw(path):
            yield location.removeprefix(str(path)).lstrip(":"), raw, False


def _scan_batch(batch):
    # Keep the process pool compatible with the production LCCC and LocalSFT adapters.
    from data.sft.audit_dialogue_corpus import _adapt, _row_identity

    result = []
    for position, value, encoded in batch:
        raw_digest = identity = upstream = payload = None
        status, kind, targets = "eligible", 0, []
        try:
            if encoded:
                if not value.strip():
                    result.append((position, "blank", kind, None, None, None, None, targets))
                    continue
                try:
                    value = strict_json_loads(value)
                except (ValueError, RecursionError):
                    result.append((position, "invalid_json", kind, None, None, None, None, targets))
                    continue
            raw_digest = _binary(canonical_json_sha256(value))
            row = normalize_record(_adapt(value), trim_unanswered_user=False)
            messages = row["messages"]
            kind = sum(message["role"] == "user" for message in messages)
            for message in messages:
                for field in ("content", "reasoning_content"):
                    if field in message:
                        message[field] = _nfc(message[field])
            identity = _binary(_row_identity(row))
            turns = (i for i, message in enumerate(messages, 1) if message["role"] == "assistant")
            targets = [(_binary(prefix), _binary(answer), turn)
                       for turn, (prefix, answer) in zip(
                           turns, supervised_contexts(messages, text_key=_nfc), strict=True)]
            if isinstance(value, dict):
                origin = value.get("dialogue_id", value.get("conversation_id"))
                if type(origin) in (str, int):
                    upstream = str(origin)
            findings = (finding for m in messages for field in ("content", "reasoning_content")
                        for finding in scan_text_safety(m.get(field, "")))
            if any(f.category in BLOCKING_CATEGORIES or f.severity in BLOCKING_SEVERITIES for f in findings):
                status = "content_safety"
            else:
                status = dialogue_language_rejection(messages, _simplifier()) or "eligible"
            if status == "eligible":
                payload = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError):
            status = "invalid_conversation"
        result.append((position, status, kind, raw_digest, identity, upstream, payload, targets))
    return result


def _batches(rows, workers):
    chunks = iter(lambda: list(itertools.islice(rows, 1024)), [])
    if workers == 1:
        yield from map(_scan_batch, chunks)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(_scan_batch, chunk) for chunk in itertools.islice(chunks, 2 * workers))
        while pending:
            yield pending.popleft().result()
            next_chunk = next(chunks, None)
            if next_chunk is not None:
                pending.append(pool.submit(_scan_batch, next_chunk))


def scan(db, sources, *, workers):
    counters = {}
    record_id = 0
    for source_id, source in enumerate(sources):
        counts = counters.setdefault(source.split, Counter())
        for batch in _batches(iter(_native_rows(source.path)), workers):
            records, observations = [], []
            for pos, status, kind, raw, normalized, upstream, payload, targets in batch:
                record_id += 1
                counts["scanned"] += 1
                counts["status_" + status] += 1
                records.append((record_id, source_id, PRIORITY[source.split], pos, status, kind,
                                raw, normalized, upstream, payload))
                observations.extend((prefix, answer, record_id, turn, PRIORITY[source.split], kind)
                                    for prefix, answer, turn in targets)
            db.executemany("INSERT INTO record VALUES (?,?,?,?,?,?,?,?,?,?)", records)
            db.executemany("INSERT INTO target VALUES (?,?,?,?,?,?)", observations)
        db.commit()
        print(f"scanned {source.split} {source.path.name}: {counts['scanned']:,}", flush=True)
    return {split: dict(counts) for split, counts in counters.items()}


def initialize(db):
    db.executescript("""
        PRAGMA temp_store=FILE;
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE record(id INTEGER PRIMARY KEY,source INTEGER,priority INTEGER,position TEXT,
                            status TEXT,kind INTEGER,raw BLOB,identity BLOB,upstream TEXT,payload TEXT);
        CREATE TABLE target(context BLOB,answer BLOB,id INTEGER,turn INTEGER,priority INTEGER,kind INTEGER);
        CREATE TABLE action(id INTEGER PRIMARY KEY,reason TEXT,evidence BLOB,representative INTEGER);
    """)


def diagnose(db):
    db.executescript("""
        CREATE INDEX target_context ON target(context,answer,priority,kind,id,turn);
        CREATE INDEX record_identity ON record(identity,priority,id);
        CREATE TABLE issue AS
        SELECT context, MIN(priority) != MAX(priority) AS crosses,
               MIN(answer) != MAX(answer) AS conflict,
               MIN(CASE WHEN priority<2 THEN answer END) !=
               MAX(CASE WHEN priority<2 THEN answer END) AS eval_conflict,
               MIN(CASE WHEN priority<2 THEN priority END) !=
               MAX(CASE WHEN priority<2 THEN priority END) AS eval_crosses
        FROM target
        GROUP BY context HAVING MIN(priority) != MAX(priority) OR MIN(answer) != MAX(answer);
        CREATE UNIQUE INDEX issue_context ON issue(context);
        CREATE TABLE shared AS
        SELECT context,answer,MIN(priority) AS best, MIN(id) AS representative,
               MIN(priority) != MAX(priority) AS crosses,
               MIN(kind)=1 AND MAX(kind)>1 AS cross_turn
        FROM target WHERE kind > 0 GROUP BY context,answer
        HAVING MIN(priority) != MAX(priority) OR (MIN(kind)=1 AND MAX(kind)>1);
        CREATE INDEX shared_context ON shared(context,answer);
    """)
    cross, conflict, intersect, protected = db.execute("""
        SELECT COUNT(CASE WHEN crosses THEN 1 END),COUNT(CASE WHEN conflict THEN 1 END),
               COUNT(CASE WHEN crosses AND conflict THEN 1 END),
               COUNT(CASE WHEN eval_conflict AND eval_crosses THEN 1 END) FROM issue
    """).fetchone()
    raw_cross, raw_eval_cross = db.execute("""
        SELECT COUNT(*),COUNT(CASE WHEN lo=0 AND has_val THEN 1 END) FROM (
            SELECT MIN(priority) lo,MAX(priority=1) has_val FROM record WHERE raw IS NOT NULL
            GROUP BY raw HAVING MIN(priority)!=MAX(priority)
        )
    """).fetchone()
    exact_cross = db.execute("""
        SELECT COUNT(*) FROM (
            SELECT identity FROM record WHERE identity IS NOT NULL GROUP BY identity
            HAVING MIN(priority)!=MAX(priority)
        )
    """).fetchone()[0]
    supervised, cross_turn = db.execute("""
        SELECT COUNT(CASE WHEN crosses THEN 1 END),
               COUNT(CASE WHEN crosses AND cross_turn THEN 1 END) FROM shared
    """).fetchone()
    return dict(raw_cross_dialogues=raw_cross, raw_valid_test_dialogues=raw_eval_cross,
                normalized_cross_dialogues=exact_cross, cross_supervision_contexts=cross,
                supervision_conflicts=conflict, intersecting_contexts=intersect,
                protected_eval_conflicts=protected, cross_supervision_pairs=supervised,
                cross_turn_split_pairs=cross_turn)


def repair(db):
    # Raw observations remain in issue/shared. Only publishable rows can
    # establish a conflict that changes the candidate.
    db.executescript("""
        CREATE INDEX target_record_context ON target(id,context,answer);
        CREATE TEMP TABLE decision_issue AS
            SELECT t.context, MIN(t.answer)!=MAX(t.answer) AS conflict,
                   MIN(CASE WHEN t.priority<2 THEN t.answer END)!=
                   MAX(CASE WHEN t.priority<2 THEN t.answer END) AS eval_conflict,
                   MIN(CASE WHEN t.priority<2 THEN t.priority END)!=
                   MAX(CASE WHEN t.priority<2 THEN t.priority END) AS eval_crosses
            FROM issue i JOIN target t USING(context) JOIN record r ON r.id=t.id
            WHERE r.payload IS NOT NULL
            GROUP BY t.context HAVING MIN(t.answer)!=MAX(t.answer);
        CREATE UNIQUE INDEX decision_context ON decision_issue(context);
        CREATE TEMP TABLE protected(id INTEGER PRIMARY KEY);
        INSERT OR IGNORE INTO protected
            SELECT t.id FROM decision_issue i JOIN target t USING(context) JOIN record r ON r.id=t.id
            WHERE i.eval_conflict AND i.eval_crosses AND t.priority<2 AND r.payload IS NOT NULL;
        INSERT OR IGNORE INTO action
            SELECT id,'ineligible:'||status,raw,NULL FROM record WHERE payload IS NULL;
        INSERT OR IGNORE INTO action
            SELECT t.id,'supervision_conflict',MIN(t.context),NULL
            FROM decision_issue i JOIN target t USING(context) LEFT JOIN protected p USING(id)
            WHERE p.id IS NULL AND t.priority<2 AND i.eval_conflict AND NOT i.eval_crosses
            GROUP BY t.id;
    """)
    _plan_cross_split(db, PRIORITY["val"])
    # Validation decisions are final enough to determine which answers can
    # participate in training conflict decisions.
    db.execute("""
        WITH conflicts AS (
            SELECT t.context FROM decision_issue i JOIN target t USING(context)
            LEFT JOIN action a USING(id) WHERE a.id IS NULL
            GROUP BY t.context HAVING MIN(t.answer)!=MAX(t.answer)
        )
        INSERT OR IGNORE INTO action
            SELECT t.id,'supervision_conflict',MIN(t.context),NULL
            FROM conflicts JOIN target t USING(context) WHERE t.priority=2 GROUP BY t.id
    """)
    _plan_cross_split(db, PRIORITY["train"])
    db.executescript(f"""
        INSERT OR IGNORE INTO action
            SELECT t.id,'single_turn_covered_by_multiturn',MIN(t.context),NULL
            FROM shared s JOIN target t USING(context,answer)
            LEFT JOIN protected p USING(id)
            WHERE t.priority=2 AND t.kind=1 AND s.cross_turn AND p.id IS NULL
                AND EXISTS(SELECT 1 FROM target witness JOIN record r ON r.id=witness.id
                           JOIN record source ON source.id=t.id
                           LEFT JOIN action a ON a.id=witness.id
                           WHERE witness.context=t.context AND witness.answer=t.answer AND witness.priority=2
                               AND witness.kind>1 AND r.payload IS NOT NULL AND a.id IS NULL
                               AND {_SAME_TRUNCATION} AND {_COVERS_ALL_TARGETS})
            GROUP BY t.id;
        WITH ranked AS (
            SELECT r.id,r.identity,FIRST_VALUE(r.id) OVER by_dialogue AS keep
            FROM record r LEFT JOIN action a USING(id) LEFT JOIN protected p USING(id)
            WHERE a.id IS NULL AND r.payload IS NOT NULL
            WINDOW by_dialogue AS (PARTITION BY r.identity ORDER BY p.id IS NULL,r.priority,r.id)
        )
        INSERT OR IGNORE INTO action
            SELECT ranked.id,'duplicate_dialogue',identity,keep FROM ranked
            LEFT JOIN protected p USING(id) WHERE keep!=ranked.id AND p.id IS NULL;
    """)
    _finalize_representatives(db)


def _plan_cross_split(db, priority):
    db.execute(f"""
        INSERT OR IGNORE INTO action
            SELECT t.id,'cross_split_supervision',MIN(t.context),NULL
            FROM shared s JOIN target t USING(context,answer)
            LEFT JOIN protected p USING(id)
            WHERE s.crosses AND t.priority=? AND p.id IS NULL
                AND NOT EXISTS(SELECT 1 FROM action a WHERE a.id=t.id)
                AND EXISTS(
                    SELECT 1 FROM target witness
                    JOIN record r ON r.id=witness.id JOIN record source ON source.id=t.id
                    LEFT JOIN action a ON a.id=witness.id
                    WHERE witness.context=t.context AND witness.answer=t.answer
                        AND witness.priority<t.priority AND r.payload IS NOT NULL AND a.id IS NULL
                        AND {_SAME_TRUNCATION} AND {_COVERS_ALL_TARGETS}
                )
            GROUP BY t.id
    """, (priority,))


def _finalize_representatives(db):
    # Full-dialogue dedup runs last and can replace an earlier witness.
    # Resolve against final survivors and restore any unsupported removal.
    db.executescript(f"""
        UPDATE action AS a SET representative = (
            SELECT witness.id
            FROM target t JOIN target witness USING(context,answer)
            JOIN record r ON r.id=witness.id LEFT JOIN action dropped ON dropped.id=witness.id
            JOIN record source ON source.id=t.id
            WHERE t.id=a.id AND t.context=a.evidence
              AND {_SAME_TRUNCATION} AND {_COVERS_ALL_TARGETS}
              AND r.payload IS NOT NULL AND dropped.id IS NULL AND (
                  (a.reason='cross_split_supervision' AND witness.priority<t.priority)
                  OR (a.reason='single_turn_covered_by_multiturn'
                      AND witness.priority=t.priority AND witness.kind>1)
              )
            ORDER BY witness.priority,witness.id LIMIT 1
        ) WHERE a.reason IN ('cross_split_supervision','single_turn_covered_by_multiturn');
        DELETE FROM action WHERE representative IS NULL
            AND reason IN ('cross_split_supervision','single_turn_covered_by_multiturn');
    """)


def _validate_representatives(db):
    invalid = db.execute("""
        SELECT a.id FROM action a
        LEFT JOIN record r ON r.id=a.representative
        LEFT JOIN action dropped ON dropped.id=a.representative
        WHERE a.reason IN ('cross_split_supervision','single_turn_covered_by_multiturn','duplicate_dialogue')
          AND (a.representative IS NULL OR r.payload IS NULL OR dropped.id IS NOT NULL)
        LIMIT 1
    """).fetchone()
    if invalid is not None:
        raise RuntimeError(f"deduplication record {invalid[0]} has no retained representative")


def _write(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def export_candidate(db, sources, inventory, root):
    _validate_representatives(db)
    db.execute("""
        CREATE TEMP TABLE overlap_review AS
            SELECT t.id, t.context, t.answer, (
                SELECT witness.id FROM target witness LEFT JOIN action dropped ON dropped.id=witness.id
                WHERE witness.context=t.context AND witness.answer=t.answer
                  AND witness.priority<t.priority AND dropped.id IS NULL
                ORDER BY witness.priority,witness.id LIMIT 1
            ) AS matching_id
            FROM shared s JOIN target t USING(context,answer)
            LEFT JOIN action removed ON removed.id=t.id
            WHERE s.crosses AND t.priority>0 AND removed.id IS NULL
            GROUP BY t.id,t.context,t.answer
    """)
    db.execute("DELETE FROM overlap_review WHERE matching_id IS NULL")
    db.execute("CREATE INDEX overlap_review_record ON overlap_review(id,context,answer)")
    counts = {source.split: Counter() for source in sources}
    with ExitStack() as files:
        audit = root / "audit"
        repair_dir = root / "repair"
        cleaned = root / "cleaned"
        for directory in (audit, repair_dir, cleaned):
            directory.mkdir()
        evidence = files.enter_context(gzip.open(audit / "records.jsonl.gz", "wt", encoding="utf-8"))
        findings = files.enter_context(gzip.open(audit / "findings.jsonl.gz", "wt", encoding="utf-8"))
        manual = files.enter_context((repair_dir / "manual_review.jsonl").open("w", encoding="utf-8"))
        overlaps = files.enter_context((repair_dir / "partial_overlap_review.jsonl").open("w", encoding="utf-8"))
        quarantine = files.enter_context(gzip.open(repair_dir / "quarantine.jsonl.gz", "wt", encoding="utf-8"))
        handles = {split: files.enter_context((cleaned / f"{split}.jsonl").open("w", encoding="utf-8"))
                   for split in PRIORITY}
        for row in db.execute("""
            SELECT r.id,source,position,status,kind,raw,identity,upstream,payload,reason,
                   a.evidence,representative
            FROM record r LEFT JOIN action a USING(id) ORDER BY r.id
        """):
            rid, source, position, status, kind, raw, identity, upstream, payload, reason, key, keep = row
            split = sources[source].split
            item = dict(record_id=rid, split=split, source=sources[source].namespace,
                        position=position, source_sha256=inventory[source]["sha256"],
                        status=status, user_turns=kind, raw_record_sha256=_hex(raw),
                        normalized_record_sha256=_hex(identity))
            if upstream is not None:
                item["upstream_dialogue_id"] = upstream
            counts[split]["scanned"] += 1
            if reason is not None:
                _write(quarantine, {**item, "reason": reason, "evidence": _hex(key),
                                    "retained_record_id": keep})
                counts[split]["quarantined"] += 1
                counts[split][reason] += 1
            else:
                handles[split].write(payload + "\n")
                counts[split]["retained"] += 1
                item["candidate_line"] = counts[split]["retained"]
                matches = db.execute("""
                    SELECT context,answer,matching_id FROM overlap_review WHERE id=? ORDER BY context,answer
                """, (rid,)).fetchall()
                if matches:
                    targets = db.execute("""
                        SELECT context,answer FROM target WHERE id=? GROUP BY context,answer ORDER BY context,answer
                    """, (rid,))
                    _write(overlaps, {**item, "payload": json.loads(payload),
                                      "supervision_targets": [[_hex(c), _hex(a)] for c, a in targets],
                                      "matches": [[_hex(c), _hex(a), w] for c, a, w in matches]})
                    counts[split]["overlap_review"] += 1
            _write(evidence, item)
        for context, conflict, protected, seq, answer, turn, flagged in db.execute("""
            SELECT i.context,i.conflict,
                   COALESCE(d.eval_conflict AND d.eval_crosses,0),t.id,t.answer,t.turn,
                   p.id IS NOT NULL
            FROM issue i JOIN target t USING(context)
            LEFT JOIN decision_issue d USING(context) LEFT JOIN protected p USING(id)
            ORDER BY i.context,t.id,t.turn
        """):
            item = dict(context=_hex(context), target=_hex(answer), record_id=seq,
                        assistant_message_position=turn, conflict=bool(conflict),
                        protected_eval_conflict=bool(protected))
            _write(findings, item)
            if flagged and protected:
                _write(manual, {**item, "decision": None,
                                "allowed_actions": ["retain", "quarantine", "allow_multiple_answers"]})
    return {split: dict(counts[split]) for split in PRIORITY}


def retained_findings(db):
    return db.execute("""
        SELECT COUNT(CASE WHEN crosses THEN 1 END), COUNT(CASE WHEN conflict THEN 1 END) FROM (
          SELECT MIN(t.priority)!=MAX(t.priority) crosses, MIN(t.answer)!=MAX(t.answer) conflict
          FROM target t LEFT JOIN action a ON a.id=t.id WHERE a.id IS NULL
          GROUP BY t.context
          HAVING MIN(t.priority)!=MAX(t.priority) OR MIN(t.answer)!=MAX(t.answer)
        )
    """).fetchone()


def _verify_candidate_files(root, manifest):
    for relative, expected in manifest["artifacts"].items():
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()) or file_snapshot_identity(path)["sha256"] != expected:
            raise ValueError(f"candidate artifact digest mismatch: {relative}")


def verify_candidate(root, *, loader_sample=None, full=False, workers=1):
    manifest = strict_json_loads((root / "manifest.json").read_bytes())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unknown release candidate schema")
    if set(manifest["cleaned_counts"]) != PRIORITY.keys() or any(
        f"cleaned/{split}.jsonl" not in manifest["artifacts"] for split in PRIORITY
    ):
        raise ValueError("candidate manifest must include all three clean splits")
    _verify_candidate_files(root, manifest)
    for split, counts in manifest["cleaned_counts"].items():
        path = root / "cleaned" / f"{split}.jsonl"
        with path.open("rb") as handle:
            if sum(1 for _ in handle) != counts.get("retained", 0):
                raise ValueError(f"candidate record count mismatch: {split}")
    result = dict(manifest_integrity="PASS", gates=dict(manifest["gates"]))
    if loader_sample is not None:
        from tasks.local_sft import LocalSFT

        checked = {}
        with TemporaryDirectory() as tmp:
            for split in PRIORITY:
                sample = Path(tmp) / f"{split}.jsonl"
                with (root / "cleaned" / f"{split}.jsonl").open("rb") as source:
                    with sample.open("wb") as destination:
                        destination.writelines(itertools.islice(source, loader_sample))
                checked[split] = len(LocalSFT(sample)) if sample.stat().st_size else 0
        result["loader_sample_rows"] = checked
        result["loader_sample_compatibility"] = "PASS" if all(checked.values()) else "BLOCKED"
    if full:
        from data.sft.audit_dialogue_corpus import Source

        sources = [Source("candidate", split, root / "cleaned" / f"{split}.jsonl") for split in PRIORITY]
        with TemporaryDirectory(dir=root.parent, prefix=".verify-dialogue-") as tmp:
            with closing(sqlite3.connect(Path(tmp) / "verify.sqlite")) as db:
                initialize(db)
                observed = scan(db, sources, workers=workers)
                result["independent_audit"] = diagnose(db)
        result["independent_counts"] = observed
        if any(row["scanned"] != row.get("status_eligible", 0) for row in observed.values()):
            result["gates"]["data_cleaning_gate"] = "BLOCKED"
        if result["independent_audit"]["cross_supervision_contexts"]:
            result["gates"]["cross_split_leakage_gate"] = "BLOCKED"
        if result["independent_audit"]["supervision_conflicts"]:
            result["gates"]["supervision_conflict_gate"] = "BLOCKED"
        _verify_candidate_files(root, manifest)
    result["overall_release_gate"] = "BLOCKED"
    return result


def rebuild(sources, output, *, workers=1, expected=None, review_only=False):
    sources = sorted(sources, key=lambda s: (PRIORITY[s.split], s.namespace, str(s.path)))
    if {s.split for s in sources} != set(PRIORITY) or len({s.path.resolve() for s in sources}) != len(sources):
        raise ValueError("release candidate requires distinct train, val and test sources")
    if not 1 <= workers <= 32:
        raise ValueError("workers must be between 1 and 32")
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    inventory = [file_snapshot_identity(s.path) | {"split": s.split, "namespace": s.namespace} for s in sources]
    with TemporaryDirectory(dir=output.parent, prefix=".lccc-release-") as tmp:
        root = Path(tmp) / "candidate"
        root.mkdir()
        with closing(sqlite3.connect(Path(tmp) / "release.sqlite")) as db:
            initialize(db)
            scanned = scan(db, sources, workers=workers)
            observed = {split: counters["scanned"] for split, counters in scanned.items()}
            coverage = expected is not None and expected == observed
            findings = diagnose(db)
            repair(db)
            remaining_cross, remaining_conflict = retained_findings(db)
            cleaned = export_candidate(db, sources, inventory, root)
        if any(file_snapshot_identity(item["path"])["sha256"] != item["sha256"] for item in inventory):
            raise ValueError("raw input changed during candidate rebuild")
        for split in PRIORITY:
            counts = cleaned[split]
            if counts["scanned"] != counts.get("retained", 0) + counts.get("quarantined", 0):
                raise RuntimeError(f"candidate record accounting failed for {split}")
        status = {
            "data_audit_gate": "PASS" if coverage else "BLOCKED",
            "data_cleaning_gate": "PASS" if all(cleaned[s].get("retained") for s in PRIORITY) else "BLOCKED",
            "supervision_conflict_gate": "BLOCKED" if remaining_conflict else "PASS",
            "cross_split_leakage_gate": "BLOCKED" if remaining_cross else "PASS",
            "near_duplicate_gate": "NOT_RUN", "sft_compatibility_gate": "NOT_RUN",
            "nccl_gate": "NOT_RUN", "overall_release_gate": "BLOCKED",
        }
        summary = dict(schema=SCHEMA, fingerprint_version="nfc-production-context-v1",
                       raw_inventory=inventory, coverage_expected=expected, raw_counts=scanned,
                       findings=findings, cleaned_counts=cleaned,
                       remaining_cross_supervision_contexts=remaining_cross,
                       remaining_conflicting_supervision_contexts=remaining_conflict,
                       gates=status, report_only=review_only)
        if review_only:
            # Dry runs retain evidence; no cleaned data is published.
            for path in (root / "cleaned").iterdir():
                path.unlink()
            (root / "cleaned").rmdir()
        summary["artifacts"] = {f.relative_to(root).as_posix(): file_snapshot_identity(f)["sha256"]
                                for f in sorted(root.rglob("*")) if f.is_file()}
        atomic_write_json(root / "manifest.json", summary, pretty=True)
        publish_new_directory(root, output)
    return summary
