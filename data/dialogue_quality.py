"""Disk-backed diagnostics for manually assigned dialogue splits."""

import json
import re
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from data.base.dialogue_profile_near import signature, shingle_set
from data.raw_records import iter_structured_rows
from nanochat.data_quality.text_cleaning import semantic_text_key
from nanochat.fingerprints import canonical_json_sha256, sha256_file

CHECKS = {"coherence", "relevance", "entity_consistency"}
VERDICTS = {"pass", "flag", "uncertain"}
PROMOTION = re.compile(r"扫码|加微信|关注公众号|私信领取|点击链接|限时优惠|进群领取")
LINK = re.compile(r"https?://|www\.", re.I)
MAX_EXAMPLES = 100
CANDIDATE_LIMIT = 128
MAX_HAMMING = 7
MIN_JACCARD = 0.8


@contextmanager
def open_dialogue_diagnostics():
    with TemporaryDirectory(prefix="nanochat-dialogue-quality-") as workspace:
        with closing(sqlite3.connect(Path(workspace) / "quality.sqlite")) as database:
            yield DialogueDiagnostics(database)


def load_human_verdicts(path):
    """Load explicit human decisions keyed by the preparation dialogue ID."""
    if path is None:
        return {}, None
    path = Path(path).resolve()
    if not path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        raise ValueError("human semantic audit requires JSONL or JSONL.GZ")
    digest = sha256_file(path)
    verdicts = {}
    for source, row in iter_structured_rows(path):
        if not isinstance(row, dict):
            raise ValueError(f"{source}: human semantic verdict must be an object")
        key = row.get("dialogue_id")
        checks = row.get("checks")
        if (
            not isinstance(key, str) or not key or key in verdicts
            or not isinstance(checks, dict) or not checks
            or not checks.keys() <= CHECKS
            or any(not isinstance(value, str) or value not in VERDICTS for value in checks.values())
        ):
            raise ValueError(f"{source}: invalid or repeated human semantic verdict")
        verdicts[key] = checks
    if not verdicts or sha256_file(path) != digest:
        raise ValueError("human semantic audit is empty or changed while reading")
    return verdicts, {"path": str(path), "sha256": digest, "judgments": len(verdicts)}


class DialogueDiagnostics:
    def __init__(self, database):
        self.db = database
        self.db.executescript("""
            CREATE TABLE quality_rows (
                id INTEGER PRIMARY KEY, split TEXT, source TEXT, simhash TEXT, shingles BLOB
            );
            CREATE TABLE quality_bands (
                split TEXT, band INTEGER, value INTEGER, row_id INTEGER,
                PRIMARY KEY (split, band, value, row_id)
            ) WITHOUT ROWID;
            CREATE TABLE quality_replies (
                split TEXT, reply TEXT, context TEXT, source_file TEXT, source TEXT,
                promotion INTEGER, link INTEGER,
                PRIMARY KEY (split, reply, context, source_file)
            ) WITHOUT ROWID;
        """)
        self.examined = self.truncated = self.confirmed = 0
        self.eligible_by_split = Counter()
        self.pairs_by_split = Counter()
        self.examples = []

    def add(self, split, source, messages):
        source_file = source["file"] if isinstance(source, dict) else source.rsplit(":", 1)[0]
        source = json.dumps(source, ensure_ascii=False)
        simhash, shingles = signature(messages)
        if simhash is not None:
            self._check_near(split, source, simhash, shingles)
        context_hash = ""
        seen_user = False
        for message in messages:
            role = message["role"]
            content = message["content"]
            key = semantic_text_key(content)
            if role == "assistant" and seen_user:
                if len(key) >= 4:
                    self.db.execute(
                        "INSERT INTO quality_replies VALUES (?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(split, reply, context, source_file) DO NOTHING",
                        (split, canonical_json_sha256(key), context_hash,
                         source_file, source, bool(PROMOTION.search(content)), bool(LINK.search(content))),
                    )
            context_hash = canonical_json_sha256([context_hash, role, key])
            seen_user |= role == "user"

    def _check_near(self, split, source, simhash, shingles):
        value = int(simhash, 16)
        bands = [(band, (value >> (8 * band)) & 255) for band in range(8)]
        candidates = set()
        for other in sorted(self.eligible_by_split.keys() - {split}):
            for band, byte in bands:
                candidates.update(row[0] for row in self.db.execute(
                    "SELECT row_id FROM quality_bands WHERE split = ? AND band = ? AND value = ? "
                    "ORDER BY row_id LIMIT ?",
                    (other, band, byte, CANDIDATE_LIMIT + 1),
                ))
        self.truncated += len(candidates) > CANDIDATE_LIMIT
        current = None
        for candidate in sorted(candidates)[:CANDIDATE_LIMIT]:
            self.examined += 1
            other_split, other_source, other_hash, other_shingles = self.db.execute(
                "SELECT split, source, simhash, shingles FROM quality_rows WHERE id = ?",
                (candidate,),
            ).fetchone()
            distance = (value ^ int(other_hash, 16)).bit_count()
            if distance > MAX_HAMMING or min(len(shingles), len(other_shingles)) < (
                MIN_JACCARD * max(len(shingles), len(other_shingles))
            ):
                continue
            if current is None:
                current = shingle_set(shingles)
            other = shingle_set(other_shingles)
            similarity = len(current & other) / len(current | other)
            if similarity < MIN_JACCARD:
                continue
            self.confirmed += 1
            self.pairs_by_split[tuple(sorted((split, other_split)))] += 1
            if len(self.examples) < MAX_EXAMPLES:
                self.examples.append({
                    "locations": {split: json.loads(source), other_split: json.loads(other_source)},
                    "hamming": distance, "jaccard": similarity,
                })
        node = self.db.execute(
            "INSERT INTO quality_rows (split, source, simhash, shingles) VALUES (?, ?, ?, ?)",
            (split, source, simhash, shingles),
        ).lastrowid
        self.db.executemany(
            "INSERT INTO quality_bands VALUES (?, ?, ?, ?)",
            ((split, band, byte, node) for band, byte in bands),
        )
        self.eligible_by_split[split] += 1

    def report(self):
        self.db.execute("""
            CREATE TEMP TABLE quality_templates AS
            SELECT split, reply, COUNT(DISTINCT context) AS contexts, MIN(source) AS source,
                   MAX(promotion) AS promotion, MAX(link) AS link
            FROM quality_replies GROUP BY split, reply HAVING COUNT(DISTINCT context) >= 3
        """)
        self.db.execute("CREATE UNIQUE INDEX quality_template_key ON quality_templates (split, reply)")
        templates = self.db.execute("""
            SELECT split, reply, contexts, source, promotion, link FROM quality_templates
            ORDER BY promotion DESC, link DESC, contexts DESC, split, reply
        """)
        template_count = promotion_count = 0
        examples = []
        for split, reply, contexts, source, promotion, link in templates:
            template_count += 1
            promotion_count += bool(promotion)
            if len(examples) < MAX_EXAMPLES:
                examples.append({
                    "split": split, "reply_sha256": reply, "distinct_contexts": contexts,
                    "example_source": json.loads(source),
                    "promotion_phrase": bool(promotion), "link": bool(link),
                })
        sources = [
            {"split": split, "file": file, "candidates": count}
            for split, file, count in self.db.execute("""
                SELECT r.split, r.source_file, COUNT(DISTINCT r.reply)
                FROM quality_replies AS r JOIN quality_templates USING (split, reply)
                GROUP BY r.split, r.source_file ORDER BY r.split, r.source_file
            """)
        ]
        self.db.execute("DROP TABLE quality_templates")
        return {
            "schema": "nanochat.dialogue_quality_diagnostics.v1",
            "cross_split_near_duplicates": {
                "method": "lexical_simhash64_banded_then_character_ngram_jaccard",
                "max_hamming": MAX_HAMMING, "min_jaccard": MIN_JACCARD,
                "candidate_limit": CANDIDATE_LIMIT,
                "eligible_dialogues": sum(self.eligible_by_split.values()),
                "eligible_by_split": dict(sorted(self.eligible_by_split.items())),
                "candidate_pairs_examined": self.examined, "truncated_dialogues": self.truncated,
                "confirmed_pairs": self.confirmed,
                "pairs_by_split": [
                    {"splits": list(pair), "confirmed_pairs": count}
                    for pair, count in sorted(self.pairs_by_split.items())
                ],
                "examples": self.examples,
            },
            "reply_templates": {
                "minimum_distinct_contexts": 3, "candidate_count": template_count,
                "promotion_phrase_candidate_count": promotion_count, "examples": examples,
                "sources": sources,
            },
        }
