"""Optional corpus inputs and cross-split overlap reporting."""

from pathlib import Path

from nanochat.data_quality.data_catalog import (
    BenchmarkSource, CatalogPolicy, _benchmark_index, _contamination_matches, _sha256_bytes,
)
from nanochat.fingerprints import strict_json_loads
from nanochat.data_quality.text_cleaning import normalize_pretrain_text


def benchmark_screen(paths):
    policy = CatalogPolicy()
    index = _benchmark_index(
        [BenchmarkSource(f"benchmark-{i + 1}", Path(path).resolve(), Path(path).name)
         for i, path in enumerate(paths)], text_field="text", ngram_size=policy.contamination_ngram_size,
    )
    if index["rejected"] or not index["records"]:
        raise ValueError(f"benchmark requires valid nonempty text records: {index['rejected'][:3]}")

    def match(text):
        try:
            normalized = normalize_pretrain_text(text)
        except ValueError:
            return set()
        results = _contamination_matches(
            content_hash=_sha256_bytes(text.encode("utf-8")),
            normalized_hash=_sha256_bytes(normalized.encode("utf-8")),
            normalized_text=normalized, index=index, policy=policy,
        )
        return {item["match_type"] for item in results}

    return match, {"snapshots": index["snapshots"], "reference_records": len(index["records"]),
                   "ngram_size": policy.contamination_ngram_size,
                   "containment_threshold": policy.contamination_threshold,
                   "minimum_overlap": policy.contamination_min_overlap}


def source_metadata(path):
    if path is None:
        return {}
    payload = strict_json_loads(path.read_bytes(), source=path)
    if not isinstance(payload, dict):
        raise ValueError("source metadata must be an object keyed by source name")
    for name, values in payload.items():
        if not isinstance(values, dict) or set(values) - {
            "license", "url", "revision", "split_records", "usage_terms", "published_at", "collected_at",
        }:
            raise ValueError(f"invalid source metadata for {name}")
        expected = values.get("split_records", {})
        if not isinstance(expected, dict) or any(type(n) is not int or n < 0 for n in expected.values()):
            raise ValueError(f"split_records for {name} requires nonnegative integer counts")
        if any(not isinstance(value, str) or not value.strip()
               for key, value in values.items() if key != "split_records"):
            raise ValueError(f"invalid provenance label for {name}")
    return payload


def split_overlap(db, inputs):
    db.execute("CREATE TEMP TABLE profile_splits (file INTEGER PRIMARY KEY, split TEXT)")
    db.executemany("INSERT INTO profile_splits VALUES (?, ?)",
                   ((i, entry["split"]) for i, entry in enumerate(inputs) if entry.get("split")))
    rows = db.execute("""
        WITH keys AS (
            SELECT level, key, split, SUM(count) AS occurrences
            FROM fingerprints JOIN profile_splits USING (file)
            WHERE level IN ('exact', 'normalized', 'message', 'paragraph', 'question_answer')
            GROUP BY level, key, split
        )
        SELECT a.split, b.split, a.level, COUNT(*), SUM(a.occurrences), SUM(b.occurrences)
        FROM keys a JOIN keys b ON a.level = b.level AND a.key = b.key AND a.split < b.split
        GROUP BY a.split, b.split, a.level ORDER BY a.split, b.split, a.level
    """)
    return [
        {"split_a": a, "split_b": b, "level": "question" if level == "question_answer" else level,
         "shared_keys": keys, "occurrences_a": count_a, "occurrences_b": count_b}
        for a, b, level, keys, count_a, count_b in rows
    ]


def han_coverage_growth(db, reference):
    seen = set()
    samples = []
    count = 0
    checkpoints = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000}
    rows = db.execute("SELECT han_growth_chars FROM record_index WHERE han_growth_chars IS NOT NULL ORDER BY file, cursor")
    for count, (chars,) in enumerate(rows, 1):
        seen.update(chars)
        if count in checkpoints:
            samples.append({"dialogues": count, "distinct_han": len(seen),
                            "reference_han_seen": len(reference & seen) if reference is not None else None})
    if count and count not in checkpoints:
        samples.append({"dialogues": count, "distinct_han": len(seen),
                        "reference_han_seen": len(reference & seen) if reference is not None else None})
    return samples
