"""Disk-indexed, read-only lexical near-duplicate screening."""

from collections import Counter
from itertools import islice
from heapq import merge
from itertools import groupby
from math import ceil, floor
from struct import iter_unpack

from nanochat.data_quality.data_catalog import hashed_char_ngrams, simhash64_from_hashes

NGRAM_WIDTH = 4
MIN_SHINGLES = 12
BANDS = 8
MAX_EXAMPLES = 100


def signature(messages):
    # Keep roles and message boundaries in the comparison.
    text = "\n".join(f'{message["role"]}: {message["content"]}' for message in messages)
    shingles = hashed_char_ngrams(text, NGRAM_WIDTH)
    if len(shingles) < MIN_SHINGLES:
        return None, None
    return simhash64_from_hashes(shingles), b"".join(value.to_bytes(8, "big") for value in sorted(shingles))


def shingle_set(blob):
    return {value for (value,) in iter_unpack(">Q", blob)}


def screen(db, inputs, max_hamming, min_jaccard, candidate_limit):
    db.create_function("near_hamming", 2, lambda a, b: (int(a, 16) ^ int(b, 16)).bit_count(),
                       deterministic=True)
    db.executescript("""
        CREATE TEMP TABLE near_nodes (
            id INTEGER PRIMARY KEY, normalized TEXT UNIQUE, matched INTEGER NOT NULL DEFAULT 0,
            file INTEGER, cursor INTEGER, simhash TEXT, shingles BLOB
        );
        CREATE TEMP TABLE near_bands (
            band INTEGER, value INTEGER, shingle_count INTEGER, node INTEGER,
            PRIMARY KEY (band, value, shingle_count, node)
        ) WITHOUT ROWID;
    """)
    rows = db.execute("""
        SELECT file, cursor, normalized_sha256, near_simhash, near_shingles FROM record_index
        WHERE near_simhash IS NOT NULL ORDER BY file, cursor
    """)
    counts = Counter()
    pairs_by_source = Counter()
    pairs_by_split = Counter()
    examples = []

    def location(file, cursor):
        line, record, fingerprint = db.execute(
            "SELECT line, record, raw_sha256 FROM record_index WHERE file = ? AND cursor = ?", (file, cursor),
        ).fetchone()
        return {"source": inputs[file]["source"], "file": inputs[file]["path"], "line": line,
                "record": record, "raw_sha256": fingerprint}

    for file, cursor, normalized, simhash, blob in rows:
        counts["eligible_records"] += 1
        insert = db.execute("""
            INSERT OR IGNORE INTO near_nodes (normalized, file, cursor, simhash, shingles)
            VALUES (?, ?, ?, ?, ?)
        """, (normalized, file, cursor, simhash, blob))
        if not insert.rowcount:
            continue
        node = insert.lastrowid
        counts["unique_screened_dialogues"] += 1
        value = int(simhash, 16)
        bands = [(band, (value >> (band * 8)) & 255) for band in range(BANDS)]
        shingle_count = len(blob) // 8
        # Both checks are necessary for a match. Apply them before the cap
        # so early band collisions cannot crowd out viable candidates.
        minimum = floor(shingle_count * min_jaccard)
        maximum = min(ceil(min(shingle_count / min_jaccard, 2**63 - 1)), 2**63 - 1)
        lists = [
            [row[0] for row in db.execute(
                """SELECT b.node FROM near_bands AS b JOIN near_nodes AS n ON n.id = b.node
                   WHERE b.band = ? AND b.value = ? AND b.shingle_count BETWEEN ? AND ?
                     AND 1.0 * min(b.shingle_count, ?) / max(b.shingle_count, ?) >= ?
                     AND near_hamming(n.simhash, ?) <= ?
                   ORDER BY b.node LIMIT ?""",
                (band, byte, minimum, maximum, shingle_count, shingle_count, min_jaccard,
                 simhash, max_hamming, candidate_limit + 1),
            )] for band, byte in bands
        ]
        candidates = list(islice((item for item, _ in groupby(merge(*lists))), candidate_limit + 1))
        if len(candidates) > candidate_limit:
            counts["candidate_lists_truncated"] += 1
        current = None
        for prior in candidates[:candidate_limit]:
            counts["candidate_pairs_examined"] += 1
            other_file, other_cursor, other_hash, other_blob = db.execute(
                "SELECT file, cursor, simhash, shingles FROM near_nodes WHERE id = ?", (prior,),
            ).fetchone()
            distance = (value ^ int(other_hash, 16)).bit_count()
            if current is None:
                current = shingle_set(blob)
            previous = shingle_set(other_blob)
            shared = len(current & previous)
            similarity = shared / (len(current) + len(previous) - shared)
            if similarity < min_jaccard:
                continue
            counts["confirmed_pairs"] += 1
            db.execute("UPDATE near_nodes SET matched = 1 WHERE id IN (?, ?)", (node, prior))
            source_pair = tuple(sorted((inputs[file]["source"], inputs[other_file]["source"])))
            pairs_by_source[source_pair] += 1
            left, right = inputs[file].get("split"), inputs[other_file].get("split")
            if left and right and left != right:
                pairs_by_split[tuple(sorted((left, right)))] += 1
            if len(examples) < MAX_EXAMPLES:
                examples.append({"a": location(other_file, other_cursor), "b": location(file, cursor),
                                 "hamming": distance, "jaccard": similarity})
        db.executemany("INSERT INTO near_bands VALUES (?, ?, ?, ?)",
                       ((band, byte, shingle_count, node) for band, byte in bands))
    screened = counts["unique_screened_dialogues"]
    matched = db.execute("SELECT COUNT(*) FROM near_nodes WHERE matched = 1").fetchone()[0]
    return {
        "status": "candidate_limit_reached" if counts["candidate_lists_truncated"] else "screened",
        "method": "lexical_simhash64_banded_then_hashed_character_ngram_jaccard",
        "ngram_width": NGRAM_WIDTH, "minimum_distinct_shingles": MIN_SHINGLES, "bands": BANDS,
        "max_hamming": max_hamming, "min_jaccard": min_jaccard, "candidate_limit_per_dialogue": candidate_limit,
        "candidate_prefilters": ["shingle_count_ratio", "simhash_hamming_distance"],
        "eligible_records": counts["eligible_records"], "unique_screened_dialogues": screened,
        "candidate_pairs_examined": counts["candidate_pairs_examined"],
        "candidate_lists_truncated": counts["candidate_lists_truncated"],
        "confirmed_pairs": counts["confirmed_pairs"], "matched_dialogues": matched,
        "matched_dialogue_ratio": matched / screened if screened else None,
        "pair_counts_by_representative_source": [
            {"source_a": a, "source_b": b, "confirmed_pairs": n} for (a, b), n in sorted(pairs_by_source.items())
        ],
        "cross_split_pairs_by_representative": [
            {"split_a": a, "split_b": b, "confirmed_pairs": n} for (a, b), n in sorted(pairs_by_split.items())
        ],
        "examples": examples,
    }
