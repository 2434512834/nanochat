"""Reproducible sampling and offline semantic review for raw BASE dialogue."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from nanochat.fingerprints import (
    canonical_json_sha256, canonical_report_fingerprint, strict_json_loads, validate_report_fingerprint,
)
from nanochat.report_artifacts import atomic_write_json

SAMPLE_SCHEMA = "nanochat.base_dialogue_semantic_sample.v1"
SCORE_SCHEMA = "nanochat.base_dialogue_semantic_score.v1"
SAMPLE_FILENAME = "semantic_sample.json"
CHECKS = ("coherence", "relevance", "entity_consistency")
VERDICTS = ("pass", "flag", "uncertain")
RUBRIC = {
    "coherence": "Do successive turns make sense in context, including legitimate topic changes?",
    "relevance": "Does the assistant address the user requests and their stated constraints?",
    "entity_consistency": "Do people, places, quantities and other referenced facts stay consistent "
                          "unless the conversation explains a change?",
}
STRATUM_FIELDS = ("source", "split", "script", "turn_bucket", "length_bucket")
AVAILABLE_STRATUM_FIELDS = (*STRATUM_FIELDS, "language")


def build_sample(db, inputs, snapshot, per_stratum, seed, status, source_format, *, max_samples=None,
                 strata_fields=STRATUM_FIELDS):
    if (not strata_fields or len(set(strata_fields)) != len(strata_fields)
            or any(field not in AVAILABLE_STRATUM_FIELDS for field in strata_fields)):
        raise ValueError("invalid sampling stratum fields")
    fields = ", ".join(strata_fields)
    language = "'unknown'"  # v8 databases remain usable for non-language sampling.
    if "language" in strata_fields:
        if not any(row[1] == "semantic_language" for row in db.execute("PRAGMA table_info(record_index)")):
            raise ValueError("language sampling requires a v9 dialogue profile")
        language = "COALESCE(semantic_language, 'unknown')"
    def source_at(index):
        return inputs[index]["source"]

    def split_at(index):
        return inputs[index].get("split", "")

    def sample_id(file, cursor, raw):
        return canonical_json_sha256([snapshot, file, cursor, raw])

    db.create_function("semantic_source", 1, source_at, deterministic=True)
    db.create_function("semantic_split", 1, split_at, deterministic=True)
    db.create_function("semantic_id", 3, sample_id, deterministic=True)
    db.create_function("semantic_rank", 1, lambda key: canonical_json_sha256([seed, key]), deterministic=True)
    rows = db.execute(f"""
        WITH eligible AS (
            SELECT file, cursor, line, record, raw_sha256, semantic_script AS script,
                   semantic_source(file) AS source, semantic_split(file) AS split, {language} AS language,
                   CASE WHEN semantic_turns = 0 THEN '0'
                        WHEN semantic_turns = 1 THEN '1'
                        WHEN semantic_turns <= 3 THEN '2-3' ELSE '4+' END AS turn_bucket,
                   CASE WHEN semantic_characters < 128 THEN '<128'
                        WHEN semantic_characters < 512 THEN '128-511'
                        WHEN semantic_characters < 2048 THEN '512-2047' ELSE '2048+' END AS length_bucket,
                   semantic_id(file, cursor, raw_sha256) AS sample_id
            FROM record_index WHERE semantic_script IS NOT NULL
        ), ranked AS (
            SELECT *, COUNT(*) OVER strata AS population,
                   ROW_NUMBER() OVER (
                       PARTITION BY {fields}
                       ORDER BY semantic_rank(sample_id), file, cursor
                   ) AS rank
            FROM eligible
            WINDOW strata AS (PARTITION BY {fields})
        )
        SELECT file, line, record, raw_sha256, {fields},
               sample_id, population FROM ranked WHERE rank <= ?
        ORDER BY {fields}, rank
    """, (per_stratum,))
    samples = []
    strata = {}
    for file, line, record, fingerprint, *rest in rows:
        if max_samples is not None and len(samples) >= max_samples:
            raise ValueError("sampling budget cannot cover the configured per-stratum selections")
        key = tuple(rest[:-2])
        identifier, population = rest[-2:]
        if key not in strata:
            strata[key] = {"population": population, "selected": 0}
        strata[key]["selected"] += 1
        samples.append({
            "sample_id": identifier, "stratum": dict(zip(strata_fields, key, strict=True)),
            "source": inputs[file]["source"],
            "file": inputs[file]["path"], "file_sha256": inputs[file]["sha256"], "raw_sha256": fingerprint,
            "line": line, "record": record,
        })
    report = {
        "schema": SAMPLE_SCHEMA, "profile_snapshot": snapshot, "seed": seed, "per_stratum": per_stratum,
        "profile_status": status, "source_format": source_format,
        "method": "lowest seeded hashes within source, split, script, turn and character buckets",
        "rubric": RUBRIC, "allowed_verdicts": list(VERDICTS),
        "strata": [{**dict(zip(strata_fields, key, strict=True)), **counts} for key, counts in strata.items()],
        "samples": samples,
    }
    report["report_fingerprint"] = canonical_report_fingerprint(report)
    return report


def load_scores(path, sample_hash, known_ids, numeric=None):
    result = {}
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            location = f"{path}:{line_number}"
            item = strict_json_loads(line, source=location)
            if not isinstance(item, dict) or item.get("sample_fingerprint") != sample_hash:
                raise ValueError(f"{location}: verdict belongs to a different sample")
            identifier = item.get("sample_id")
            if not isinstance(identifier, str) or identifier not in known_ids or identifier in result:
                raise ValueError(f"{location}: unknown or duplicate sample_id")
            checks = item.get("checks")
            if (not isinstance(checks, dict) or not checks or set(checks) - set(CHECKS)
                    or any(value not in VERDICTS for value in checks.values())):
                raise ValueError(f"{location}: invalid semantic checks")
            result[identifier] = checks
            if "scores" in item:
                ratings = item["scores"]
                if (not isinstance(ratings, dict) or set(ratings) - set(checks)
                        or any(type(value) not in (int, float) or not 1 <= value <= 5
                               for value in ratings.values())):
                    raise ValueError(f"{location}: optional scores must be in [1, 5] and have corresponding checks")
                if numeric is not None:
                    numeric[identifier] = ratings
    return result


def coverage(scored, expected):
    return scored / expected if expected else None


def review_summary(sample_ids, reviewers, min_reviews):
    report = {}
    for check in CHECKS:
        counts = Counter()
        disagreements = 0
        eligible = 0
        for identifier in sample_ids:
            scores = [verdicts[identifier][check] for verdicts in reviewers.values()
                      if identifier in verdicts and check in verdicts[identifier]]
            if len(scores) < min_reviews:
                continue
            eligible += 1
            if len(set(scores)) == 1:
                counts[scores[0]] += 1
            else:
                disagreements += 1
        report[check] = {
            "expected": len(sample_ids), "adequately_reviewed": eligible,
            "coverage": coverage(eligible, len(sample_ids)), "missing_minimum_reviews": len(sample_ids) - eligible,
            **{verdict: counts[verdict] for verdict in VERDICTS}, "disagreement": disagreements,
            "pass_ratio_among_adequately_reviewed": coverage(counts["pass"], eligible),
        }
    return report


def agreement(reviewers, dimensions=CHECKS):
    pairs = []
    for (first, a), (second, b) in combinations(reviewers.items(), 2):
        checks = {}
        for name in dimensions:
            paired = [(a[key][name], b[key][name]) for key in a.keys() & b.keys()
                      if name in a[key] and name in b[key]]
            n = len(paired)
            observed = coverage(sum(x == y for x, y in paired), n)
            marginal_a = Counter(x for x, _ in paired)
            marginal_b = Counter(y for _, y in paired)
            expected = sum(marginal_a[label] * marginal_b[label] for label in VERDICTS) / (n * n) if n else None
            kappa = ((observed - expected) / (1 - expected) if expected is not None and expected < 1 else None)
            checks[name] = {"paired": n, "raw_agreement": observed, "cohen_kappa": kappa}
        pairs.append({"reviewer_a": first, "reviewer_b": second, "checks": checks})
    return pairs


def review_backlog(ids, reviewers, min_reviews):
    backlog = []
    for identifier in ids:
        checks = {}
        for check in CHECKS:
            scores = [review[identifier][check] for review in reviewers.values()
                      if identifier in review and check in review[identifier]]
            if len(scores) < min_reviews:
                checks[check] = "missing_reviews"
            elif len(set(scores)) > 1:
                checks[check] = "disagreement"
            elif scores[0] != "pass":
                checks[check] = scores[0]
        if checks:
            backlog.append({"sample_id": identifier, "checks": checks})
    return backlog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--verdicts", action="append", required=True, metavar="REVIEWER=JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gold", type=Path, help="human gold verdict JSONL for the same sample")
    parser.add_argument("--reviewer-metadata", type=Path, help="JSON mapping reviewer names to model and prompt versions")
    parser.add_argument("--min-reviews", type=int, default=1)
    parser.add_argument("--min-coverage", type=float, default=1.0,
                        help="minimum per-check coverage in every nonempty stratum")
    parser.add_argument("--min-agreement", type=float,
                        help="optional minimum raw agreement for every reviewer pair and check")
    args = parser.parse_args(argv)
    if args.min_reviews < 1 or not 0 < args.min_coverage <= 1:
        parser.error("minimum reviews must be positive and coverage must be in (0, 1]")
    if args.min_agreement is not None and not 0 <= args.min_agreement <= 1:
        parser.error("minimum agreement must be in [0, 1]")
    bundle = strict_json_loads(args.sample.read_bytes(), source=args.sample)
    fingerprint = validate_report_fingerprint(bundle)
    if bundle.get("schema") != SAMPLE_SCHEMA or bundle.get("rubric") != RUBRIC:
        raise ValueError("unsupported semantic sample schema or rubric")
    by_stratum = defaultdict(list)
    ids = {}
    for row in bundle["samples"]:
        key = tuple(row["stratum"][field] for field in STRATUM_FIELDS)
        identifier = row["sample_id"]
        if identifier in ids:
            raise ValueError("duplicate sample_id in sampling bundle")
        ids[identifier] = row
        by_stratum[key].append(identifier)
    reviewers = {}
    seen_paths = set()
    identities = {}
    for spec in args.verdicts:
        name, separator, raw_path = spec.partition("=")
        if not name.strip() or not separator or not raw_path or name in reviewers:
            parser.error("--verdicts expects a unique REVIEWER=JSONL")
        path = Path(raw_path).resolve()
        if path in seen_paths:
            parser.error("each reviewer must supply a distinct verdict file")
        seen_paths.add(path)
        numeric = {}
        reviewers[name] = load_scores(path, fingerprint, ids, numeric)
        identities[name] = {
            "path": str(path), "parsed_verdict_fingerprint": canonical_json_sha256(reviewers[name]),
            "reviewed_samples": len(reviewers[name]),
        }
        if numeric:
            identities[name]["numeric_score_fingerprint"] = canonical_json_sha256(numeric)
            identities[name]["numeric_score_summary"] = {}
            for check in CHECKS:
                values = [ratings[check] for ratings in numeric.values() if check in ratings]
                if values:
                    identities[name]["numeric_score_summary"][check] = {
                        "count": len(values), "mean": sum(values) / len(values),
                        "min": min(values), "max": max(values),
                    }
    if args.reviewer_metadata:
        metadata = strict_json_loads(args.reviewer_metadata.read_bytes(), source=args.reviewer_metadata)
        if not isinstance(metadata, dict) or set(metadata) - set(reviewers):
            raise ValueError("reviewer metadata must be keyed by supplied reviewer names")
        for name, entry in metadata.items():
            if (not isinstance(entry, dict) or set(entry) - {"model", "prompt_version"}
                    or any(not isinstance(value, str) or not value.strip() for value in entry.values())):
                raise ValueError("reviewer metadata accepts model and prompt_version strings")
            identities[name]["metadata"] = entry
    strata = [
        {"stratum": dict(zip(STRATUM_FIELDS, key, strict=True)),
         "checks": review_summary(sample_ids, reviewers, args.min_reviews)}
        for key, sample_ids in by_stratum.items()
    ]
    coverage_met = bool(ids) and all(row["coverage"] >= args.min_coverage
                                    for stratum in strata for row in stratum["checks"].values())
    reviewer_agreement = agreement(reviewers)
    agreement_met = None
    if args.min_agreement is not None:
        agreement_met = bool(reviewer_agreement) and all(
            row["raw_agreement"] is not None and row["raw_agreement"] >= args.min_agreement
            for pair in reviewer_agreement for row in pair["checks"].values()
        )
    status = ("insufficient_coverage" if not coverage_met else
              "insufficient_agreement" if agreement_met is False else "accepted")
    report = {
        "schema": SCORE_SCHEMA, "sample_fingerprint": fingerprint, "sampled_dialogues": len(ids),
        "profile_status": bundle["profile_status"],
        "status": status,
        "scope": "reviewed sample; stratified selection is not a corpus prevalence estimate",
        "min_reviews": args.min_reviews, "min_coverage_per_stratum_and_check": args.min_coverage,
        "min_reviewer_agreement": args.min_agreement,
        "coverage_met": coverage_met, "agreement_met": agreement_met,
        "reviewers": identities, "checks": review_summary(ids, reviewers, args.min_reviews),
        "strata": strata, "reviewer_agreement": reviewer_agreement,
        "review_backlog": review_backlog(ids, reviewers, args.min_reviews),
    }
    if args.gold:
        from data.base.dialogue_language_evaluation import classification_metrics

        gold = load_scores(args.gold, fingerprint, ids)
        if not gold:
            raise ValueError("human gold verdict file is empty")
        report["human_gold"] = {
            "fingerprint": canonical_json_sha256(gold),
            "reviews": {
                name: {check: {
                    **classification_metrics((gold[key][check], predicted[key][check])
                                             for key in gold.keys() & predicted.keys()
                                             if check in gold[key] and check in predicted[key]),
                    "gold_examples": sum(check in row for row in gold.values()),
                } for check in CHECKS}
                for name, predicted in reviewers.items()
            },
        }
    report["report_fingerprint"] = canonical_report_fingerprint(report)
    atomic_write_json(args.output, report, pretty=True)
    print(args.output)
    if status != "accepted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
