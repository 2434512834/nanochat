"""Disk-backed record decisions. The input registry and files are never rewritten."""

from collections import Counter
from contextlib import closing
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata

from data.parquet.quality import normalized_hash, raw_hash, sample_identity
from nanochat.training_ops.quality_index import QualityIndex
from nanochat.training_ops.quality_rules import configuration
from nanochat.training_routes.admission import reward_question_key
from nanochat.training_routes.agent_examples import clean_messages
from .documents import document
from .scoring import Scorer


def _compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def _line(stream, value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=stream)


def _identity(source, record, row):
    meta = row.get("agent_metadata", {})
    if not isinstance(meta, dict) or meta.get("split", source["split"]) != source["split"]:
        raise ValueError("Agent metadata split mismatch")
    result = dict(dataset_id=source["dataset_id"], file=source["path"], file_sha256=source["sha256"],
                  position=record.position, record_sha256=raw_hash(record.raw),
                  split=source["split"], stage=source["stage"])
    for field in ("sample_id", "parent_id", "group_id", "environment_sha256", "trajectory_sha256",
                  "semantic_cluster", "counterfactual_group", "source_sample_id", "scene_id"):
        value = row.get(field, meta.get(field))
        if field in meta and value != meta[field]:
            raise ValueError(f"Ambiguous agent {field}")
        if value is not None:
            if type(value) not in (str, int) or not str(value).strip():
                raise ValueError(f"Invalid {field}")
            result[field] = value
    result.setdefault("sample_id", sample_identity(source["sha256"], record.position))
    if "environment" in row and "environment_sha256" not in result:
        result["environment_sha256"] = raw_hash(row["environment"])
    return result


def _keys(row, identity, text, pairs, paragraphs, min_chars):
    """Strict relationships and advisory numeric/fragment similarities are separate."""
    yield "raw", raw_hash(text), True
    yield "normalized", raw_hash(_compact(text)), True
    namespaces = {"sample_id": "sample", "id": "sample", "parent_id": "sample", "source_sample_id": "sample",
                  "document_id": "document", "source_document": "document", "source_document_id": "document",
                  "group_id": "group", "counterfactual_group": "group", "semantic_cluster": "semantic_cluster",
                  "environment_sha256": "environment", "scene_id": "environment",
                  "trajectory_sha256": "trajectory", "problem_id": "problem", "conversation_id": "conversation"}
    meta = row.get("agent_metadata", {})
    for field, namespace in namespaces.items():
        value = identity.get(field, row.get(field, meta.get(field)))
        if value is None:
            continue
        values = value if field == "source_document" and isinstance(value, list) else [value]
        for item in values:
            if type(item) not in (int, str) or not str(item).strip():
                raise ValueError(f"Invalid lineage field {field}")
            yield namespace, raw_hash(str(item)), True
    for prompt, answer in pairs:
        if not prompt.strip():
            continue
        yield "question", reward_question_key(prompt).hex(), True
        yield "qa", raw_hash([_compact(prompt), _compact(answer)]), True
        if re.search(r"\d", prompt):
            yield "numeric_template", raw_hash(re.sub(r"\d+(?:\.\d+)?", "#", _compact(prompt))), False
    for field in ("template_family", "template_id", "operands", "graph_signature", "operations"):
        value = row.get(field, meta.get(field))
        if value is not None:
            yield field, raw_hash(value), False
    for p in paragraphs:
        if len(_compact(p)) >= min_chars:
            yield "fragment", raw_hash(_compact(p)), False


class _Review:
    def __init__(self, db, output, *, near_method="lsh", near_threshold=.85, min_chars=16,
                 retention="quality", max_candidates=10_000_000, semantic_model=None,
                 semantic_threshold=.95, embedding=None, quarantine_near=False):
        if retention not in ("all", "first", "quality") or type(quarantine_near) is not bool:
            raise ValueError("Invalid retention or quarantine_near")
        if type(min_chars) is not int or min_chars < 1:
            raise ValueError("Expected positive min_chars")
        if embedding is not None and (not semantic_model or not callable(embedding)):
            raise ValueError("Local embedding callback requires a model version")
        self.cfg = configuration(dict(near_method=near_method, near_threshold=near_threshold,
                                      max_candidates=max_candidates, semantic_model=semantic_model,
                                      semantic_threshold=semantic_threshold))
        # The shared index's optional exhaustive vector scan is deliberately disabled.
        self.index = QualityIndex(db, self.cfg | {"semantic_model": None})
        self.db, self.output, self.embedding = db, output, embedding
        self.min_chars, self.retention, self.quarantine_near = min_chars, retention, quarantine_near
        self.rows = self.semantic_candidates = self.dimension = 0
        self.holdout_conflicts = 0
        self.counts = Counter()
        db.executescript("""
            CREATE TABLE records (
                n INTEGER PRIMARY KEY, split TEXT, stage TEXT, cluster TEXT, score REAL,
                state TEXT, reason TEXT, answers TEXT
            );
            CREATE TABLE vectors (n INTEGER PRIMARY KEY, vec TEXT);
            CREATE TABLE bands (band TEXT, n INTEGER, PRIMARY KEY(band, n)) WITHOUT ROWID;
        """)

    def _semantic(self, row, text):
        model = self.cfg["semantic_model"]
        if not model:
            return
        if self.embedding:
            vector = self.embedding(text)
        else:
            if row.get("embedding_model") != model:
                raise ValueError("Missing or mismatched local embedding model")
            vector = row.get("embedding")
        if not isinstance(vector, (list, tuple)) or not vector or not all(
                type(v) in (float, int, Decimal) and math.isfinite(v) for v in vector):
            raise ValueError("Invalid local embedding")
        length = math.hypot(*vector)
        if not length or not math.isfinite(length) or self.dimension not in (0, len(vector)):
            raise ValueError("Inconsistent or zero embedding")
        self.dimension = len(vector)
        vec = [float(x) / length for x in vector]
        # Approximate recall on signed dominant coordinates. Compare candidates only.
        order = sorted(range(len(vec)), key=lambda i: -abs(vec[i]))[:16]
        signs = [(i, vec[i] > 0) for i in order]
        bands = [raw_hash(sorted(signs[i:i+2])) for i in range(0, len(signs), 2)]
        marks = ",".join("?" for _ in bands)
        for n, other in self.db.execute(
                f"SELECT n,vec FROM vectors WHERE n IN (SELECT n FROM bands WHERE band IN ({marks}))", bands):
            self.semantic_candidates += 1
            if self.semantic_candidates > self.cfg["max_candidates"]:
                raise ValueError("Semantic candidate budget exhausted")
            score = math.fsum(a * b for a, b in zip(vec, json.loads(other), strict=True))
            if score >= self.cfg["semantic_threshold"]:
                yield "semantic", n, score
        self.db.execute("INSERT INTO vectors VALUES (?,?)", (self.rows, json.dumps(vec)))
        self.db.executemany("INSERT INTO bands VALUES (?,?)", ((b, self.rows) for b in bands))

    def _near(self, text, pairs, paragraphs, split):
        if self.cfg["near_method"] == "off":
            return
        units = [("document", text), *(("question", q) for q, _ in pairs)]
        units.extend(("turn" if pairs else "paragraph", p) for p in paragraphs)
        # Index each distinct segment only once per split. Copy its holdout risk to later rows.
        for kind, unit in units:
            compact = _compact(unit)
            if not compact or (kind in {"paragraph", "turn"} and len(compact) < self.min_chars):
                continue
            digest = raw_hash(compact)
            ref = (split, self.rows, 0)
            seen = self.index.register("unit", digest, ref)
            previous = next((n for s, n, _ in seen if s == split), None)
            if previous is not None:
                if previous != self.rows:
                    yield "reused_unit", previous, 1., digest
                continue
            for _, (_, prior, _), score, _ in self.index.similar(compact, {}, ref):
                if prior != self.rows:
                    yield "near_" + kind, prior, score, digest

    def add(self, row, identity, quality, text, pairs, paragraphs):
        self.rows += 1
        split, stage = identity["split"], identity["stage"]
        ref = (split, self.rows, 0)
        answers = {reward_question_key(q).hex(): raw_hash(_compact(a)) for q, a in pairs if q.strip()}
        bucket = quality["quality_bucket"]
        if split != "train":
            state, reason = "holdout", "protected_split"
        elif stage == "index" or bucket == "E":
            state, reason = "quarantine", "index" if stage == "index" else "quality_E"
        elif bucket == "D":
            state, reason = "review", "quality_D"
        else:
            state, reason = "keep", None
        # Fold line endings and NFC only for election. Spaces may be meaningful in
        # source code, literal copy tasks and structured answers. Keep DPO forks separate.
        cluster = raw_hash([normalized_hash(text), identity.get("environment_sha256"),
                            row.get("rejected"), row.get("agent_metadata", {}).get("fork")])
        decisions = []
        if text.strip():
            for kind, digest, hard in sorted(set(_keys(row, identity, text, pairs, paragraphs, self.min_chars))):
                for _, prior, _ in self.index.register(kind, digest, ref):
                    decisions.append((kind, prior, hard, digest, None))
            for kind, prior, similarity, digest in self._near(text, pairs, paragraphs, split):
                decisions.append((kind, prior, False, digest, similarity))
            for kind, prior, similarity in self._semantic(row, text):
                decisions.append((kind, prior, False, None, similarity))
        for kind, prior, hard, digest, similarity in decisions:
            other_split, other_stage, prior_answers = self.db.execute(
                "SELECT split,stage,answers FROM records WHERE n=?", (prior,)).fetchone()
            if kind == "reused_unit":
                if not self.db.execute("SELECT 1 FROM risks WHERE digest=?", (digest,)).fetchone():
                    continue
                kind, other_split = "near_reused", "protected"
            cross = split != other_split
            if cross and hard and split != "train":
                self.holdout_conflicts += 1
            if kind == "question" and json.loads(prior_answers).get(digest) != answers.get(digest):
                kind = "same_question_different_answer"
            if cross and split == "train":
                if kind.startswith("near_"):
                    self.db.execute("INSERT OR IGNORE INTO risks VALUES (?)", (digest,))
                if hard or self.quarantine_near:
                    state, reason = "quarantine", "cross_split_" + kind
                elif state == "keep":
                    state, reason = "review", "cross_split_" + kind
            self.counts[kind] += 1
            _line(self.output, dict(kind=kind, first=prior, second=self.rows, cross_split=cross,
                                    across_stages=stage != other_stage, similarity=similarity,
                                    group_sha256=digest, strict=hard))
        self.db.execute("INSERT INTO records VALUES (?,?,?,?,?,?,?,?)",
                        (self.rows, split, stage, cluster, quality["quality_score"], state, reason,
                         json.dumps(answers)))

    def decisions(self):
        # Choose after all rows have been scored. Never elect a quarantined representative.
        if self.retention != "all":
            ordering = "score DESC,n" if self.retention == "quality" else "n"
            self.db.execute(f"""
                CREATE TEMP TABLE winners AS
                SELECT n, first_value(n) OVER (PARTITION BY stage,cluster ORDER BY {ordering}) AS winner
                FROM records WHERE state='keep'
            """)
            self.db.execute("CREATE UNIQUE INDEX by_n ON winners(n)")
            return self.db.execute("""
                SELECT cluster,state,reason,winner FROM records LEFT JOIN winners USING(n) ORDER BY records.n
            """)
        return self.db.execute("SELECT cluster,state,reason,NULL FROM records ORDER BY n")


def review(registry, output, config, *, local_scorer=None, embedding=None):
    """Called inside a private publication directory. Only references leave this step."""
    if set(config) - {"scoring", "leakage"}:
        raise ValueError("Expected scoring/leakage options")
    scorer = Scorer(local_scorer=local_scorer, **config.get("scoring", {}))
    totals = Counter()
    with TemporaryDirectory(dir=output) as tmp, closing(sqlite3.connect(Path(tmp) / "index.sqlite")) as db, (
            output / "matches.jsonl").open("x", encoding="utf-8") as matches:
        audit = _Review(db, matches, embedding=embedding, **config.get("leakage", {}))
        db.execute("CREATE TABLE risks(digest TEXT PRIMARY KEY) WITHOUT ROWID")
        quality_path = output / "quality.jsonl"
        with quality_path.open("x", encoding="utf-8") as quality:
            for item in sorted(registry.datasets.values(), key=lambda r: r["split"] == "train"):
                for source, record in registry.records(item["dataset_id"]):
                    row = record.raw if isinstance(record.raw, dict) else {"text": record.raw}
                    identity = _identity(source, record, row)
                    text, error = record.text, record.error
                    if source["stage"] in {"base", "cpt"}:
                        doc = document(source, record)
                        row = {k: v for k, v in row.items() if k not in {"turns", "messages", "question", "prompt"}}
                        row["document_id"] = doc["document_id"]
                        text, error = doc["text"], None
                        identity.update(document_id=doc["document_id"], text_sha256=raw_hash(text))
                    if "agent_metadata" in row and isinstance(row.get("messages"), list):
                        row = dict(row, messages=clean_messages(row["messages"], "review")[0])
                    info, text, pairs, paragraphs = scorer.inspect(row, text, error=error)
                    audit.add(row, identity, info, text, pairs, paragraphs)
                    _line(quality, dict(identity, ordinal=audit.rows, **info))
                    if audit.rows % 10000 == 0:
                        db.commit()
        db.commit()
        with quality_path.open(encoding="utf-8") as rows, (
                output / "decisions.jsonl").open("x", encoding="utf-8") as decisions:
            for ordinal, (line, result) in enumerate(zip(rows, audit.decisions(), strict=True), 1):
                cluster, decision, reason, winner = result
                data = json.loads(line)
                if data["ordinal"] != ordinal:
                    raise ValueError("Quality reference mismatch")
                if winner and winner != ordinal:
                    decision, reason = "quarantine", "duplicate_" + audit.retention
                totals[decision] += 1
                for field in ("dimensions", "penalties", "local_model"):
                    del data[field]
                _line(decisions, dict(data, decision=decision, reason=reason,
                                      cluster=cluster, representative=winner))
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Corpus review index corruption")
        return dict(records=audit.rows, decisions=totals, matches=audit.counts,
                    holdout_conflicts=audit.holdout_conflicts,
                    near=audit.index.near, semantic_candidates=audit.semantic_candidates,
                    dimensions=audit.dimension, semantic_model=audit.cfg["semantic_model"],
                    split_count=len({r["split"] for r in registry.datasets.values()}),
                    recall="approximate" if audit.cfg["near_method"] != "off" or audit.dimension else "exact_keys_only")
