"""Export blinded Base/SFT pairs and summarize offline human reviews."""

import argparse
import random
import secrets
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from nanochat.fingerprints import canonical_json_sha256, strict_json_loads
from nanochat.report_artifacts import atomic_write_json, publish_new_directory
from scripts.evaluation.review_statistics import correlations, grouped_interval, kappa, ordinal_alpha

DIMENSIONS = {
    "correctness": "Whether claims and answers are correct.",
    "fluency": "Whether the Chinese wording is natural and grammatically clear.",
    "relevance": "Whether the response addresses the current question.",
    "coherence": "Whether the response follows logically from the preceding turns.",
    "entity_consistency": "Whether names, places and numbers stay consistent with the context.",
    "instruction_following": "Whether all explicit instructions and constraints are satisfied.",
    "conciseness": "Whether the response avoids unnecessary length and repetition.",
    "emotional_appropriateness": "Whether tone and empathy suit the situation; use N/A if not applicable.",
}
SCALE = {
    "1": "Fails the criterion or contains a critical error.",
    "2": "Major problems require substantial correction.",
    "3": "Partly meets the criterion with material shortcomings.",
    "4": "Meets the criterion with minor shortcomings.",
    "5": "Fully meets the criterion with no meaningful shortcomings.",
}
PREFERENCES = ("A", "B", "tie", "both_fail")
REPORT_SCHEMA = "nanochat.sft_human_review.v1"


def _read(path):
    return strict_json_loads(path.read_bytes(), source=path)


def export_pairs(report_path, output, seed):
    report = _read(report_path)
    if report.get("schema") != "nanochat.sft_final_comparison.v1":
        raise ValueError("expected a Base/SFT paired comparison report")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    fingerprint = canonical_json_sha256(report)
    test_fingerprint = report["test_plan_fingerprint"]
    if seed is None:
        seed = secrets.randbits(64)
    rng = random.Random(seed)
    samples, mapping = [], {}
    for turn in report["turns"]:
        if any(turn[model]["status"] != "generated" for model in ("base", "sft")):
            continue
        if any("context" not in turn[model] for model in ("base", "sft")):
            raise ValueError("comparison report predates captured generation context; regenerate it")
        case, history, index = (turn[key] for key in ("case", "history", "message_index"))
        sample_id = canonical_json_sha256([test_fingerprint, case, history, index])
        if sample_id in mapping:
            raise ValueError(f"duplicate paired turn: {sample_id}")
        models = ["base", "sft"]
        rng.shuffle(models)
        order = dict(zip(("A", "B"), models))
        samples.append({
            "sample_id": sample_id,
            "responses": {
                label: {"context": turn[model]["context"], "answer": turn[model]["generation"]}
                for label, model in order.items()
            },
        })
        mapping[sample_id] = {
            "conversation": case,
            "order": order,
            "automatic": {
                model: next((float(turn[model][key]) for key in ("exact_match", "verifier_correct") if key in turn[model]), None)
                for model in models
            },
        }
    if not samples:
        raise ValueError("no turns have two generated responses")
    bundle = {
        "schema": REPORT_SCHEMA,
        "rubric": {"version": "v1", "scale": SCALE, "dimensions": DIMENSIONS, "preference": PREFERENCES},
        "samples": samples,
    }
    bundle["fingerprint"] = canonical_json_sha256(bundle)
    private = {
        "schema": REPORT_SCHEMA, "bundle_fingerprint": bundle["fingerprint"], "seed": seed,
        "comparison_fingerprint": fingerprint, "samples": mapping,
        "comparison_identity": {
            key: report[key] for key in (
                "base_checkpoint", "sft_checkpoint", "tokenizer_fingerprint", "test_fingerprint",
                "test_plan_fingerprint", "generation", "summary",
            ) if key in report
        },
    }
    private["fingerprint"] = canonical_json_sha256(private)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".human-review-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        atomic_write_json(stage / "review.json", bundle)
        atomic_write_json(stage / "private-key.json", private)
        publish_new_directory(stage, output)


def _load_reviews(files, private):
    reviewers = {}
    for path in files:
        for number, line in enumerate(path.read_bytes().splitlines(), 1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            row = strict_json_loads(line, source=location)
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected an object")
            name, sample = row.get("reviewer"), row.get("sample_id")
            if not isinstance(name, str) or not name.strip() or not isinstance(sample, str):
                raise ValueError(f"{location}: reviewer and sample_id must be strings")
            name = name.strip()
            if row.get("bundle_fingerprint") != private["bundle_fingerprint"] or sample not in private["samples"]:
                raise ValueError(f"{location}: review does not belong to this bundle")
            reviews = reviewers.setdefault(name, {})
            if sample in reviews:
                raise ValueError(f"{location}: duplicate review for {name}, sample {sample}")
            scores = row.get("scores", {})
            if not isinstance(scores, dict) or set(scores) - {"A", "B"}:
                raise ValueError(f"{location}: scores must be keyed by A and B")
            for dimensions in scores.values():
                if not isinstance(dimensions, dict) or set(dimensions) - DIMENSIONS.keys():
                    raise ValueError(f"{location}: unknown scoring dimension")
                for dimension, value in dimensions.items():
                    if value is None or (dimension == "emotional_appropriateness" and value == "N/A"):
                        continue
                    if type(value) is not int or not 1 <= value <= 5:
                        raise ValueError(f"{location}: {dimension} must be an integer 1–5")
            if row.get("preference") not in (*PREFERENCES, None):
                raise ValueError(f"{location}: invalid pairwise preference")
            if any(key in row and not isinstance(row[key], str) for key in ("reason", "notes")):
                raise ValueError(f"{location}: reason and notes must be strings")
            reviews[sample] = row
    if not reviewers:
        raise ValueError("no reviewer records")
    return reviewers


def summarize(bundle_path, key_path, files, output):
    bundle, private = _read(bundle_path), _read(key_path)
    if canonical_json_sha256({k: v for k, v in private.items() if k != "fingerprint"}) != private.get("fingerprint"):
        raise ValueError("private review key fingerprint mismatch")
    actual = canonical_json_sha256({key: value for key, value in bundle.items() if key != "fingerprint"})
    if actual != bundle.get("fingerprint") or actual != private.get("bundle_fingerprint"):
        raise ValueError("review bundle fingerprint mismatch")
    if {item["sample_id"] for item in bundle["samples"]} != set(private["samples"]):
        raise ValueError("review key does not cover the bundle")
    reviewers = _load_reviews(files, private)
    preferences, pairwise_votes, counts = Counter(), defaultdict(dict), {}
    for reviewer, rows in reviewers.items():
        for sample, row in rows.items():
            raw_preference = row.get("preference")
            preference = private["samples"][sample]["order"].get(raw_preference, raw_preference)
            if preference is not None:
                preferences[preference] += 1
                pairwise_votes[sample][reviewer] = preference
    rng = random.Random(private["seed"])
    for dimension in DIMENSIONS:
        units, deltas, auto = defaultdict(dict), defaultdict(list), defaultdict(list)
        distribution = {"base": Counter(), "sft": Counter()}
        missing = not_applicable = 0
        for sample, identity in private["samples"].items():
            for reviewer, rows in reviewers.items():
                for label, model in identity["order"].items():
                    value = rows.get(sample, {}).get("scores", {}).get(label, {}).get(dimension)
                    if type(value) is int:
                        units[sample, model][reviewer] = value
                        distribution[model][value] += 1
                    elif value == "N/A":
                        not_applicable += 1
                    else:
                        missing += 1
            base, sft = units[sample, "base"], units[sample, "sft"]
            paired = [sft[name] - base[name] for name in base.keys() & sft.keys()]
            if paired:
                deltas[identity["conversation"]].append(mean(paired))
            if dimension == "correctness":
                for model, ratings in (("base", base), ("sft", sft)):
                    automatic = identity["automatic"][model]
                    if automatic is not None and ratings:
                        auto[identity["conversation"]].append((mean(ratings.values()), automatic))
        agreement = []
        for a, b in combinations(sorted(reviewers), 2):
            pairs = [(scores[a], scores[b]) for scores in units.values() if a in scores and b in scores]
            agreement.append({
                "reviewers": [a, b], "paired_ratings": len(pairs),
                "raw_agreement": mean(x == y for x, y in pairs) if pairs else None,
                "cohen_kappa": kappa(pairs), "weighted_cohen_kappa": kappa(pairs, weighted=True),
            })
        counts[dimension] = {
            "valid": sum(sum(values.values()) for values in distribution.values()), "missing": missing,
            "not_applicable": not_applicable, "distribution": distribution, "reviewer_agreement": agreement,
            "disputed_responses": sum(len(set(scores.values())) > 1 for scores in units.values()),
            "krippendorff_ordinal_alpha": ordinal_alpha([list(scores.values()) for scores in units.values()]),
            "paired_conversations": len(deltas),
            "sft_minus_base": mean(mean(values) for values in deltas.values()) if deltas else None,
            "conversation_bootstrap_ci95": grouped_interval(deltas, rng),
        }
        if dimension == "correctness":
            counts[dimension]["auto_correctness_correlation"] = correlations(auto, rng)
    atomic_write_json(output, {
        "schema": REPORT_SCHEMA, "bundle_fingerprint": actual, "rubric": bundle["rubric"],
        "comparison_fingerprint": private["comparison_fingerprint"], "seed": private["seed"],
        "comparison_identity": private["comparison_identity"],
        "samples": len(private["samples"]), "reviews_per_reviewer": {k: len(v) for k, v in reviewers.items()},
        "review_fingerprint": canonical_json_sha256(reviewers),
        "pairwise_preference": preferences,
        "disputed_preferences": sum(len(set(votes.values())) > 1 for votes in pairwise_votes.values()),
        "dimensions": counts,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--comparison", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--seed", type=int, help="private seed for reproducing an existing review order")
    summary = commands.add_parser("summarize")
    summary.add_argument("--bundle", type=Path, required=True)
    summary.add_argument("--private-key", type=Path, required=True)
    summary.add_argument("--reviews", type=Path, action="append", required=True)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        export_pairs(args.comparison, args.output_dir, args.seed)
    else:
        summarize(args.bundle, args.private_key, args.reviews, args.output)


if __name__ == "__main__":
    main()
